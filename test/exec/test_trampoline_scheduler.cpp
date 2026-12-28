/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 * Copyright (c) 2023 NVIDIA Corporation
 *
 * Licensed under the Apache License Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "../../include/exec/trampoline_scheduler.hpp"

#include "../test_common/retry.hpp"

#include <memory>
#include <optional>
#include <test_common/catch2.hpp>

namespace ex = STDEXEC;

namespace
{
  struct try_again
  {};

  struct fails_alot
  {
    using sender_concept = ex::sender_tag;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(), ex::set_error_t(try_again)>;

    template <class Receiver>
    struct operation
    {
      Receiver rcvr_;
      int      counter_;

      void start() & noexcept
      {
        if (counter_ == 0)
        {
          ex::set_value(static_cast<Receiver&&>(rcvr_));
        }
        else
        {
          ex::set_error(static_cast<Receiver&&>(rcvr_), try_again{});
        }
      }
    };

    template <ex::receiver_of<completion_signatures> Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const -> operation<Receiver>
    {
      return {static_cast<Receiver&&>(rcvr), --*counter_};
    }

    std::shared_ptr<int> counter_ = std::make_shared<int>(1'000'000);
  };

  // #if defined(REQUIRE_TERMINATE)
  // // For some reason, when compiling with nvc++, the forked process dies with
  // // SIGSEGV but the error code returned from ::wait reports success, so this
  // // test fails.
  // TEST_CASE("running deeply recursing algo blows the stack",
  //           "[schedulers][trampoline_scheduler]")
  // {
  //   auto recurse_deeply = retry(fails_alot{});
  //   REQUIRE_TERMINATE([&] { sync_wait(std::move(recurse_deeply)); });
  // }
  // #endif

  TEST_CASE("running deeply recursing algo on trampoline_scheduler doesn't blow the stack",
            "[schedulers][trampoline_scheduler]")
  {
    exec::trampoline_scheduler sched;
    auto                       recurse_deeply = retry(ex::on(sched, fails_alot{}));
    ex::sync_wait(std::move(recurse_deeply));
  }

  template <class Fn>
  struct inline_fn_receiver
  {
    using receiver_concept = ex::receiver_tag;
    Fn fn_;

    void set_value() && noexcept
    {
      fn_();
    }

    void set_error(auto&&) && noexcept {}
    void set_stopped() && noexcept {}
  };

  TEST_CASE("trampoline_scheduler initializes origin frame and enforces recursion limits",
            "[schedulers][trampoline_scheduler]")
  {
    // First recursive schedule from the origin frame should run inline when within limits.
    {
      exec::trampoline_scheduler sched{16, 65536};
      bool                       active      = false;
      bool                       seen_active = false;
      int                        ran         = 0;

      auto inner_fn = [&]() noexcept
      {
        seen_active = active;
        ++ran;
      };
      using inner_op_t = ex::connect_result_t<ex::schedule_result_t<exec::trampoline_scheduler>,
                                              inline_fn_receiver<decltype(inner_fn)>>;
      std::optional<inner_op_t> inner_op;

      auto outer_fn = [&]() noexcept
      {
        active = true;
        inner_op.emplace(
          ex::connect(ex::schedule(sched), inline_fn_receiver<decltype(inner_fn)>{inner_fn}));
        ex::start(*inner_op);
        active = false;
      };
      auto outer_op = ex::connect(ex::schedule(sched),
                                  inline_fn_receiver<decltype(outer_fn)>{outer_fn});
      ex::start(outer_op);

      CHECK(ran == 1);
      CHECK(seen_active);
    }

    // max_recursion_depth = 2 inlines step 2 and defers step 3 to __drain().
    {
      exec::trampoline_scheduler sched{2, 65536};
      bool                       active1 = false;
      bool                       active2 = false;
      bool                       seen2   = false;
      bool                       seen3   = true;
      int                        ran2    = 0;
      int                        ran3    = 0;

      auto fn3 = [&]() noexcept
      {
        seen3 = active2;
        ++ran3;
      };
      using op3_t = ex::connect_result_t<ex::schedule_result_t<exec::trampoline_scheduler>,
                                         inline_fn_receiver<decltype(fn3)>>;
      std::optional<op3_t> op3;

      auto fn2 = [&]() noexcept
      {
        seen2 = active1;
        ++ran2;
        active2 = true;
        op3.emplace(ex::connect(ex::schedule(sched), inline_fn_receiver<decltype(fn3)>{fn3}));
        ex::start(*op3);
        active2 = false;
      };
      using op2_t = ex::connect_result_t<ex::schedule_result_t<exec::trampoline_scheduler>,
                                         inline_fn_receiver<decltype(fn2)>>;
      std::optional<op2_t> op2;

      auto fn1 = [&]() noexcept
      {
        active1 = true;
        op2.emplace(ex::connect(ex::schedule(sched), inline_fn_receiver<decltype(fn2)>{fn2}));
        ex::start(*op2);
        active1 = false;
      };
      auto op1 = ex::connect(ex::schedule(sched), inline_fn_receiver<decltype(fn1)>{fn1});
      ex::start(op1);

      CHECK(ran2 == 1);
      CHECK(seen2);
      CHECK(ran3 == 1);
      CHECK_FALSE(seen3);
    }

    // max_recursion_size = 0 forces deferral even when depth allows recursion.
    {
      exec::trampoline_scheduler sched{16, 0};
      bool                       active      = false;
      bool                       seen_active = true;
      int                        ran         = 0;

      auto inner_fn = [&]() noexcept
      {
        seen_active = active;
        ++ran;
      };
      using inner_op_t = ex::connect_result_t<ex::schedule_result_t<exec::trampoline_scheduler>,
                                              inline_fn_receiver<decltype(inner_fn)>>;
      std::optional<inner_op_t> inner_op;

      auto outer_fn = [&]() noexcept
      {
        active = true;
        inner_op.emplace(
          ex::connect(ex::schedule(sched), inline_fn_receiver<decltype(inner_fn)>{inner_fn}));
        ex::start(*inner_op);
        active = false;
      };
      auto outer_op = ex::connect(ex::schedule(sched),
                                  inline_fn_receiver<decltype(outer_fn)>{outer_fn});
      ex::start(outer_op);

      CHECK(ran == 1);
      CHECK_FALSE(seen_active);
    }
  }

}  // namespace
