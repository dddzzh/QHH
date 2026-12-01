#pragma once
#include <stdexcept>
#include <algorithm>
#include <vector>

#include "../model/workflow.h"
#include "../model/resource.h"
#include "../model/solution.h"
#include "../sim/idle_insertion.h"
#include "../sim/time_model.h"
#include "../sim/energy_model.h"
#include "../sim/reliability_model.h"

namespace qhh {

class SimulatorCTM_v1 {
public:
    std::vector<ServerTimeline> timelines;

    void reset(size_t num_servers) {
        timelines.assign(num_servers, ServerTimeline{});
        for (auto& tl : timelines) tl.reset();
    }

    // use_idle_insertion=true: 锟?ServerTimeline 鎻掔┖
    // use_idle_insertion=false: 璁烘枃锟?avail[pk] 椤哄簭鍗犵敤锛堜笉鎻掔┖锟?
    void simulate(
        ScheduleSolution& sol,
        const Workflow& wf,
        const ResourcePool& res,
        bool use_idle_insertion = true
    ) {
        if (wf.num_jobs() == 0) return;
        if (res.num_servers() == 0) throw std::runtime_error("SimulatorCTM_v1: no servers");

        if (sol.timing.size() != wf.num_jobs()) sol.resize(wf.num_jobs());
        sol.clear_runtime();

        if (sol.task_order.empty()) sol.set_identity_order();
        reset(res.num_servers());

        std::vector<Time> avail(res.num_servers(), 0.0);

        for (size_t step = 0; step < sol.task_order.size(); ++step) {
            const JobId job_id = sol.task_order[step];
            if (job_id < 0 || static_cast<size_t>(job_id) >= wf.num_jobs())
                throw std::runtime_error("task_order contains invalid job_id");

            const ServerId vid = sol.task_to_server.at(static_cast<size_t>(job_id));
            if (vid < 0 || static_cast<size_t>(vid) >= res.num_servers())
                throw std::runtime_error("task_to_server has invalid server id");

            double f = 1.0;
            if (!sol.frequencies.empty()) {
                f = sol.frequencies.at(static_cast<size_t>(job_id));
            }

            // 1) TimeModel锛氳緭锟?EST(start_time) + proc_time(total_duration)
            TaskTiming t;
            TimeModelCTM_v1::compute_task_duration(wf, res, job_id, vid, f, sol.timing, t);

            const Time est = t.start_time;

            // 2) 鍐冲畾瀹為檯寮€濮嬫椂闂达細鎻掔┖ or avail
            Time start = 0.0;
            if (use_idle_insertion) {
                start = timelines[static_cast<size_t>(vid)].find_idle_slot(t.total_duration, est);
            } else {
                start = std::max(avail[static_cast<size_t>(vid)], est);
            }
            const Time finish = start + t.total_duration;

            if (!use_idle_insertion) {
                avail[static_cast<size_t>(vid)] = finish;
            }

            timelines[static_cast<size_t>(vid)].update_idle_slot(start, finish);
            timelines[static_cast<size_t>(vid)].record.push_back({job_id, start, finish});

            // 3) 鑳斤拷?鍙潬锟?
            EnergyModelDVFS::fill_task_energy(t, res.server(vid));
            ReliabilityModelDVFS::fill_task_reliability(t, res.server(vid));
            sol.R_G *= t.rel;

            // 4) 鍐欏洖锛氳鐩栨垚鈥滃疄闄呮彃绌哄悗锟?start/finish锟?
            t.start_time = start;
            t.finish_time = finish;
            t.start_of_compute_real = start;
            t.end_processing_time = finish;
            t.scheduled = true;

            sol.energy_total += t.energy;
            sol.timing[static_cast<size_t>(job_id)] = t;
            sol.makespan = std::max(sol.makespan, finish);
        }

    }
};

} // namespace qhh
