#pragma once
#include <utility>

#include "qhh/env/env.h"


#include "qhh/algo/deadline.h"                 // calculate_global_deadline_from_heft
#include "qhh/algo/distribution_of_deadline.h" // distribute_sub_deadlines_IEE_pure

namespace qhh {


    struct DeadlinePrepResult {
        DeadlineInfo global;     // base_makespan/deadline/R_req
        SubDeadlineStats sub;    // D/Tmin/base_makespan/Sr/num_tasks
    };

    // 只做“准备 deadline”：
    // 1) 全局 DDL：D = HEFT.makespan * relax
    inline DeadlinePrepResult prepare_deadlines(
        Env& env,
        double deadline_relax,
        bool return_details = false,
        SubDeadlineDetails* details_out = nullptr
    ) {
        DeadlinePrepResult out;

        // 1) 先算全局 deadline，并拿到 nap（=HEFT 解）
        auto [info, nap] = calculate_global_deadline_from_heft(env, deadline_relax);
        out.global = info;

        // 2) 分子 deadline：默认不返回大数组，省内存
        SubDeadlineStats st;
        if (return_details) {
            SubDeadlineDetails details =
                distribute_sub_deadlines_IEE_pure(env, nap, &st, /*return_details=*/true);
            if (details_out) *details_out = std::move(details);
        } else {
            distribute_sub_deadlines_IEE_pure(env, nap, &st, /*return_details=*/false);
        }
        out.sub = st;

        return out;
    }

} // namespace qhh
