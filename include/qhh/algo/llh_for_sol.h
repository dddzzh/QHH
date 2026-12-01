#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <iostream>
#include "../model/solution.h"
#include "../model/workflow.h"
#include "../model/resource.h"
#include "topo_repair.h"

namespace qhh
{
    inline int rand_int(std::mt19937_64& rng, int lo, int hi)
    {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    }

    inline double eps_d() { return 1e-12; }

    // ==== LLH1:mirror reverse =====
    inline void llh_mirror_reverse(ScheduleSolution& sol,
                                   const Workflow& wf,
                                   const ResourcePool& res,
                                   std::mt19937_64& rng)
    {
        auto& order = sol.task_order;
        const int n = static_cast<int>(order.size());

        if (n < 2) return;

        const int i = rand_int(rng, 0, n - 2);
        const int j = rand_int(rng, i + 1, n - 1);

        std::reverse(order.begin() + i, order.begin() + j + 1);
        repair_topo_by_priority_inplace(wf, order);
    }

    // ===== LLH 2: three-insert（随机把一个任务插入到新位置：全局/前半/后半）=====
    inline void llh_three_insert(ScheduleSolution& sol,
                                const Workflow& wf,
                                const ResourcePool&,
                                std::mt19937_64& rng)
    {
        auto& order = sol.task_order;
        const int n = static_cast<int>(order.size());
        if (n < 2) return;

        // 随机选择策略：0=全局，1=前半，2=后半

        const int strategy = rand_int(rng, 0, 2);

        bool moved = false;
        for (int tries = 0; tries < n; ++tries)
        {
            int i = rand_int(rng, 0, n - 1);
            int j = 0;

            // 计算目标位置 j
            if (strategy == 0)
            {
                j = rand_int(rng, 0, n - 1);
            }
            else if (strategy == 1)
            {
                j = rand_int(rng, 0, std::max(0, n / 2));
            }
            else
            {
                j = rand_int(rng, std::min(n - 1, n / 2), n - 1);
            }

            // 如果随机到了原位置，跳过
            if (j == i) continue;

            const JobId t = order[static_cast<size_t>(i)];

            order.erase(order.begin() + i);

            // 删除任务后，其右侧的位置索引均减一。
            if (j > i) {
                j--;
            }

            j = std::max(0, std::min(j, static_cast<int>(order.size())));

            order.insert(order.begin() + j, t);

            moved = true;
            break;
        }

        if (moved) repair_topo_by_priority_inplace(wf, order);
    }
    // ===== LLH 3: drift shift（把某个任务挪到一个“直接父/子”不违约的位置，再 topo repair 兜底）=====
    inline void llh_drift_shift(ScheduleSolution& sol,
                                const Workflow& wf,
                                const ResourcePool&,
                                std::mt19937_64& rng)
    {
        auto& order = sol.task_order;
        const int n = static_cast<int>(order.size());
        if (n < 2) return;
        //位置映射
        const size_t N = wf.num_jobs();
        std::vector<int> pos(N, -1);

        for (int i = 0; i < N; ++i)
        {
            JobId jid = order[static_cast<size_t>(i)];
            if (jid >= 0 && static_cast<size_t>(jid) < N) pos[static_cast<size_t>(jid)] = i;
        }
        const int i0 = rand_int(rng, 0, n - 1);
        const JobId t = order[static_cast<size_t>(i0)];
        if (t < 0 || static_cast<size_t>(t) >= N) return;

        std::vector<int> valid;
        valid.reserve(n);
        for (int k = 0; k < n; ++k)
        {
            if (k == i0) continue;

            // 直接检查：父在前，子在后（只检查 direct edges，最后 topo repair 再兜底）
            bool ok = true;

            // 假设把 t 挪到 k 后的新位置

            // 仍然简单做一次 new_order + pos_new（n<=1000 可接受，且只是单个 LLH）
            std::vector<JobId> new_order = order;
            JobId val = new_order[static_cast<size_t>(i0)];
            new_order.erase(new_order.begin() + i0);
            new_order.insert(new_order.begin() + k, val);

            std::vector<int> pos_new(N, -1);
            for (int i = 0; i < n; ++i)
            {
                JobId jid = new_order[static_cast<size_t>(i)];
                if (jid >= 0 && static_cast<size_t>(jid) < N) pos_new[static_cast<size_t>(jid)] = i;
            }

            const int pt = pos_new[static_cast<size_t>(t)];

            for (JobId p : wf.job(t).parents)
            {
                if (p < 0 || static_cast<size_t>(p) >= N) continue;
                if (pos_new[static_cast<size_t>(p)] > pt)
                {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            for (JobId c : wf.job(t).children)
            {
                if (c < 0 || static_cast<size_t>(c) >= N) continue;
                if (pos_new[static_cast<size_t>(c)] < pt)
                {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            valid.push_back(k);
        }

        if (valid.empty()) return;

        const int pick = valid[static_cast<size_t>(rand_int(rng, 0, static_cast<int>(valid.size()) - 1))];

        JobId val = order[static_cast<size_t>(i0)];
        order.erase(order.begin() + i0);
        order.insert(order.begin() + pick, val);

        repair_topo_by_priority_inplace(wf, order);
    }

    // ===== LLH 4: same-level swap（同 level 随机交换两个任务，再 topo repair 兜底）=====
    inline void llh_same_level_swap(ScheduleSolution& sol,
                                    const Workflow& wf,
                                    const ResourcePool&,
                                    const std::vector<int>& level_by_job,
                                    std::mt19937_64& rng)
    {
        auto& order = sol.task_order;
        const int n = static_cast<int>(order.size());
        if (n < 2) return;

        const size_t N = wf.num_jobs();
        int maxlvl = 0;
        for (size_t i = 0; i < N; ++i) maxlvl = std::max(maxlvl, level_by_job[i]);

        // level -> tasks in order
        std::vector<std::vector<JobId>> buckets(static_cast<size_t>(maxlvl + 1));
        for (JobId jid : order)
        {
            if (jid < 0 || static_cast<size_t>(jid) >= N) continue;
            buckets[static_cast<size_t>(level_by_job[static_cast<size_t>(jid)])].push_back(jid);
        }

        // 找一个至少有 2 个任务的 level
        std::vector<int> good;
        good.reserve(maxlvl + 1);
        for (int l = 0; l <= maxlvl; ++l)
        {
            if (buckets[static_cast<size_t>(l)].size() >= 2) good.push_back(l);
        }
        if (good.empty()) return;

        const int lvl = good[static_cast<size_t>(rand_int(rng, 0, static_cast<int>(good.size()) - 1))];
        auto& vec = buckets[static_cast<size_t>(lvl)];

        const int a = rand_int(rng, 0, static_cast<int>(vec.size()) - 1);
        int b = rand_int(rng, 0, static_cast<int>(vec.size()) - 1);
        if (b == a) b = (b + 1) % static_cast<int>(vec.size());

        const JobId t1 = vec[static_cast<size_t>(a)];
        const JobId t2 = vec[static_cast<size_t>(b)];
        if (t1 == t2) return;

        // 找位置并交换
        int i = -1, j = -1;
        for (int idx = 0; idx < n; ++idx)
        {
            if (order[static_cast<size_t>(idx)] == t1) i = idx;
            else if (order[static_cast<size_t>(idx)] == t2) j = idx;
            if (i >= 0 && j >= 0) break;
        }
        if (i < 0 || j < 0 || i == j) return;

        std::swap(order[static_cast<size_t>(i)], order[static_cast<size_t>(j)]);
        repair_topo_by_priority_inplace(wf, order);
    }

}
