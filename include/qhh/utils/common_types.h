#pragma once
#include <limits>
#include <random>
#include "../model/solution.h"
#include "../model/workflow.h"
#include "../model/resource.h"

namespace qhh {

    struct SolScore
    {
        bool feasible_deadline = false;
        bool feasible_reliability = false;
        bool feasible = false;

        double energy = std::numeric_limits<double>::infinity();
        double makespan = std::numeric_limits<double>::infinity();
        double R_G = 0.0;

        double ddl_gap = 0.0;      // max(0, makespan - D) / D
        double rel_gap = 0.0;      // max(0, R_con - R_G)/R_con  or  max(0, R_G - R_max)/R_max
        double penalty_score = 1e9;
    };

    struct Individual
    {
        ScheduleSolution sol;
        SolScore score;
    };

    // LLH 签名
    using LLHFunc = void(*)(ScheduleSolution& sol,
                            const Workflow& wf,
                            const ResourcePool& res,
                            std::mt19937_64& rng);
    static inline size_t default_no_improve_k(int N, int M) {
        const double kf = 20.0 * std::sqrt(std::max(1.0, (double)N * (double)M));
        size_t k = (size_t)std::ceil(kf);
        if (k < 10) k = 10;
        return k;
    }
} // namespace qhh
