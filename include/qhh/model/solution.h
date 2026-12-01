#pragma once
#include <vector>
#include <string>
#include <limits>
#include "types.h"
#include <cmath>
#include <stdexcept>
namespace qhh
{

    struct TaskTiming
    {
        ServerId server = kInvalidServer;
        double f = 1.0; // frequency ratio in (0,1], default 1.0


        Time start_time = 0.0;    
        Time finish_time = 0.0;   

        Time start_of_compute_real = 0.0;  
        Time end_processing_time = 0.0;    

        // 口径1：CPU/VM 时间轴只占用 proc_time
        Time proc_time = 0.0;
        Time total_duration = 0.0; // = proc_time


        Time upload_time = 0.0;
        Time download_time = 0.0;
        Time transfer_time_sum = 0.0;

        Energy energy = 0.0;
        Reliability rel = 1.0;

        bool scheduled = false;

        void clear_runtime()
        {
            server = kInvalidServer;
            f = 1.0;
            start_time = finish_time = 0.0;
            start_of_compute_real = end_processing_time = 0.0;
            proc_time = total_duration = 0.0;
            upload_time = download_time = transfer_time_sum = 0.0;
            energy = 0.0;
            rel = 1.0;
            scheduled = false;
        }
    };


    class ScheduleSolution
    {
    public:
        // ===== 编码（基因）=====

        std::vector<JobId> task_order;


        std::vector<ServerId> task_to_server;


        std::vector<double> frequencies;

        // ===== 仿真/评估结果（按 job_id 存）=====
        std::vector<TaskTiming> timing;

        // ===== 全局指标 =====
        Energy energy_total = 0.0;
        Time makespan = 0.0;
        Reliability R_G = 1.0;


        bool feasible_deadline = true;
        bool feasible_reliability = true;
        bool feasible = true;
        double penalty = 0.0;


        double cpu_used_sec = 0.0;
        std::string tag;  

    public:
        ScheduleSolution() = default;

        explicit ScheduleSolution(size_t num_jobs) { resize(num_jobs); }

        size_t num_jobs() const { return timing.size(); }


        void resize(size_t num_jobs)
        {
            task_to_server.assign(num_jobs, kInvalidServer);
            frequencies.assign(num_jobs, 1.0);
            timing.assign(num_jobs, TaskTiming{});
        }

        // 清空本次仿真结果（不改编码）
        void clear_runtime()
        {
            energy_total = 0.0;
            makespan = 0.0;
            R_G = 1.0;
            feasible_deadline = false;
            feasible_reliability = false;
            penalty = 0.0;

            for (auto& t : timing) t.clear_runtime();
        }

        // 清空编码 + 仿真结果
        void clear_all()
        {
            task_order.clear();
            task_to_server.clear();
            frequencies.clear();
            timing.clear();
            clear_runtime();
        }

        // 快速检查：是否每个任务都有分配 VM
        bool has_full_mapping() const
        {
            if (task_to_server.empty()) return false;
            for (auto server : task_to_server)
            {
                if (server == kInvalidServer) return false;
            }
            return true;
        }


        void set_identity_order()
        {
            task_order.resize(num_jobs());
            for (size_t i = 0; i < task_order.size(); ++i) task_order[i] = static_cast<JobId>(i);
        }
    };

    // 参数自适应

    constexpr int DIM_PER_JOB = 3;


    class ScoreChromosome
    {
    public:

        std::vector<double> genes;

        double fitness = 0.0;

        ScoreChromosome() = default;


        explicit ScoreChromosome(size_t num_jobs, bool init_default = true)
        {
            genes.resize(num_jobs * (size_t)DIM_PER_JOB, 0.0);
            if (init_default) init_default_weights();
        }

        size_t num_jobs() const
        {
            return genes.size() / (size_t)DIM_PER_JOB;
        }

        struct JobParams
        {
            double w_energy;
            double w_time;
            double w_rel;
            double k_crit;  
        };


        void init_default_weights(double w_energy = 0.25, double w_time = 0.5, double w_rel = 0.25)
        {
            const double eps = 1e-300;
            const double x0 = std::log(std::max(w_energy, eps));
            const double x1 = std::log(std::max(w_time, eps));
            const double x2 = std::log(std::max(w_rel, eps));

            for (size_t jid = 0; jid < num_jobs(); ++jid)
            {
                const size_t base = jid * (size_t)DIM_PER_JOB;
                genes[base + 0] = x0;
                genes[base + 1] = x1;
                genes[base + 2] = x2;
            }
        }

        JobParams get_decoded_params(JobId job_id, double /*k_min*/  = 0.2, double /*k_max*/  = 3.0) const
        {
            const size_t jid = (size_t)job_id;
            const size_t base = jid * (size_t)DIM_PER_JOB;
            if (base + 2 >= genes.size())
            {
                throw std::out_of_range("ScoreChromosome::get_decoded_params: job_id out of range");
            }

            const double x0 = genes[base + 0];
            const double x1 = genes[base + 1];
            const double x2 = genes[base + 2];

            // stable softmax
            const double m = std::max(x0, std::max(x1, x2));
            const double e0 = std::exp(x0 - m);
            const double e1 = std::exp(x1 - m);
            const double e2 = std::exp(x2 - m);

            const double sum = e0 + e1 + e2;
            const double inv = (sum > 0.0) ? (1.0 / sum) : (1.0 / 3.0);

            JobParams p;
            p.w_energy = e0 * inv;
            p.w_time = e1 * inv;
            p.w_rel = e2 * inv;
            p.k_crit = 1.0;  
            return p;
        }
    };
} // namespace qhh
