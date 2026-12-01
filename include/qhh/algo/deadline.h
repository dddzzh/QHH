#pragma once
#include <utility>   // std::pair
#include <algorithm>

#include "qhh/env/env.h"
#include "qhh/algo/heft_r.h"

namespace qhh
{
    struct DeadlineInfo
    {
        double base_makespan = 0.0; // = HEFT.makespan
        double deadline = 0.0;      // = base_makespan * slat
    };


    inline std::pair<DeadlineInfo, ScheduleSolution>
    calculate_global_deadline_from_heft(Env &env,double slat)
    {
        DeadlineInfo info;

        if (!(slat > 0.0)) {
            env.wf.deadline = 0.0;
            return {info, ScheduleSolution{}};
        }
        //  upward_rank 已有（HEFT_R 需要）在创建环境的时候就已经算过了

        ScheduleSolution heft = HEFT_R(env);

        // 2) 全局 ddl
        info.base_makespan = heft.makespan;
        info.deadline = info.base_makespan * slat;

        env.wf.deadline = info.deadline;

        return {info, std::move(heft)};
    }
}
