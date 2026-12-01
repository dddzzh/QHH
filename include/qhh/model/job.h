#pragma once
#include <vector>
#include <stdexcept>
#include <unordered_map>
#include "types.h"

namespace qhh
{
    struct Job
    {
        JobId id = 0;
        std::vector<JobId> parents;
        std::vector<JobId> children;


        double workload = 0.0;


        double data_up = 0.0;
        double data_down = 0.0;

        // exec_time_fmax_by_server[k] = w_{i,k}, the execution time of task i on
        // server k at the server's maximum frequency f_max. Actual DVFS runtime
        // is computed later as w_{i,k} * f_max / f.
        std::vector<Time> exec_time_fmax_by_server;


        std::unordered_map<JobId, double> in_from_parent;

        // 论文/算法字段
        double sub_deadline = 0.0;
        double upward_rank = 0.0;


        Reliability R_max = 1.0;
        Reliability R_min = 0.0;
        Reliability R_sub = 1.0;

        bool has_exec_time_at_fmax(ServerId server_id) const
        {
            return server_id >= 0 &&
                   static_cast<size_t>(server_id) < exec_time_fmax_by_server.size() &&
                   exec_time_fmax_by_server[static_cast<size_t>(server_id)] > 0.0;
        }

        Time exec_time_at_fmax(ServerId server_id) const
        {
            if (!has_exec_time_at_fmax(server_id))
            {
                throw std::out_of_range("Job::exec_time_at_fmax: server id");
            }
            return exec_time_fmax_by_server[static_cast<size_t>(server_id)];
        }
    };
} // namespace qhh
