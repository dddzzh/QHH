#pragma once
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "../env/env.h"
#include "../model/workflow.h"
#include "../model/resource.h"
#include "../model/solution.h"
#include "../sim/time_model.h"
#include "../sim/energy_model.h"
#include "../sim/reliability_model.h"

namespace qhh
{
    inline ScheduleSolution HEFT_R(const Env& env)
    {
        const Workflow& wf = env.wf;
        const ResourcePool& res = env.res;

        const size_t N = wf.num_jobs();
        const size_t M = res.num_servers();
        const Reliability Rmax = wf.R_max;

        if (N == 0 || M == 0) throw std::runtime_error("No servers");
        const double R_con = env.R_con;

        if (!(R_con > 0.0 && R_con <= 1.0))
        {
            throw std::runtime_error("HEFT_R: env.R_con invalid (must be in (0,1])");
        }
        // 鎵€缁欑殑鍏ㄥ眬Rcon涓嶅緱 姣斿叏灞€鏈€澶у彲闈犳€ч兘澶э紝涓嶅悎锟?
        if (Rmax < R_con)
        {
            throw std::invalid_argument("Rmax is lower than Rcon");
        }

        // ---- 1) 锟?upward_rank 闄嶅簭鎺掑簭 ----
        std::vector<JobId> order;
        order.reserve(N);
        for (size_t i = 0; i < N; ++i) order.push_back(static_cast<JobId>(i));

        std::stable_sort(order.begin(), order.end(),
                         [&](JobId a, JobId b)
                         {
                             return wf.job(a).upward_rank > wf.job(b).upward_rank;
                         });

        // =====================================================================
        // 2) 鏀规垚 MSL 闇€瑕佺殑锛氭寜浠诲姟鑷韩 R_max 璁＄畻 remaining 涔樼Н锛坰uffix_Rmax锟?
        // =====================================================================
        constexpr double EPS_TASK = 1e-15;
        constexpr double EPS_G = 1e-300;

        // Rmax_list[pos] = 褰撳墠椤哄簭涓嬭浠诲姟鐨勪换鍔＄骇鏈€澶у彲闈狅拷?鎸変綘鍘熷彛锟?job.R_max)
        std::vector<double> Rmax_list(N, 1.0);
        for (size_t pos = 0; pos < N; ++pos)
        {
            const Job& job = wf.job(order[pos]);
            double r = job.R_max;
            r = std::max(EPS_TASK, std::min(1.0, r));
            Rmax_list[pos] = r;
        }

        // suffix_Rmax[pos] = 螤_{k=pos}^{N-1} Rmax_list[k]锛宻uffix_Rmax[N]=1
        std::vector<double> suffix_Rmax(N + 1, 1.0);
        suffix_Rmax[N] = 1.0;
        for (int i = (int)N - 1; i >= 0; --i)
        {
            suffix_Rmax[(size_t)i] = suffix_Rmax[(size_t)i + 1] * Rmax_list[(size_t)i];
            suffix_Rmax[(size_t)i] = std::max(EPS_G, std::min(1.0, suffix_Rmax[(size_t)i]));
        }

        // =====================================================================
        // 3) 涓诲惊鐜細鏀规垚 MSL (Algorithm 1)
        //    Ri_req = R_con / (R_ass * 螤 remaining R_max)
        //    鍦ㄦ弧锟?Ri>=Ri_req 锟?VM 涓€夋渶鏃╁畬鎴愶紱鑻ユ病鏈夊垯 fallback 閫夋渶锟?Ri
        // =====================================================================
        ScheduleSolution sol(N);
        sol.task_order = order;
        sol.frequencies.assign(N, 1.0);

        std::vector<TaskTiming> timing(N);
        for (auto& t : timing) t.clear_runtime();

        std::vector<Time> server_available(M, 0.0);

        double RassG = 1.0;
        sol.R_G = 1.0;

        // 浣犲凡纭 fmax 鎭掔瓑锟?1.0
        constexpr double FMAX = 1.0;

        for (size_t pos = 0; pos < N; ++pos)
        {
            const JobId jid = order[pos];
            const Job& job = wf.job(jid);

            // ----- MSL 鍔ㄦ€佸彲闈犳€ч槇锟?Ri_req -----
            const double RmaxDot = std::max(EPS_G, suffix_Rmax[pos + 1]); // remaining 锟?R_max 涔樼Н
            const double denom = std::max(EPS_G, RassG * RmaxDot);

            double Ri_req = R_con / denom;
            if (Ri_req > 1.0) Ri_req = 1.0;

            // ----- 閬嶅巻 VM锛氬厛鍙潬鎬х瓫閫夛紝鍐嶉€夋渶鏃╁畬锟?EFT) -----
            bool found = false;
            ServerId best_vid = kInvalidServer;
            Time best_finish = std::numeric_limits<Time>::infinity();
            Time best_start = 0.0;
            TaskTiming best_dur;
            double best_Ri = 0.0;

            for (ServerId vid = 0; vid < (ServerId)M; ++vid)
            {
                const Server& server = res.server(vid);

                // 鍙潬鎬э紙f=1.0锟?
                const double Ri = ReliabilityModelDVFS::task_reliability_from_workload(job, server, FMAX);
                if (Ri + 1e-12 < Ri_req) continue;

                // CTM-v1 duration锛堜笉锟?start/finish锟?
                TaskTiming dur;
                TimeModelCTM_v1::compute_task_duration(wf, res, jid, vid, FMAX, timing, dur);

                // 闈炴彃绌猴細start=max(server_available, ready)
                const Time start = std::max(server_available[(size_t)vid], dur.start_time);
                const Time finish = start + dur.total_duration;

                if (finish < best_finish - 1e-12)
                {
                    found = true;
                    best_vid = vid;
                    best_finish = finish;
                    best_start = start;
                    best_dur = dur;
                    best_Ri = Ri;
                }
            }

            // ----- fallback锛氭病鏈変换锟?VM 婊¤冻 Ri_req -> 閫夋渶澶у彲闈犳€х殑 VM -----
            if (!found)
            {
                ServerId fb_vid = kInvalidServer;
                double fb_Ri = -1.0;

                for (ServerId vid = 0; vid < (ServerId)M; ++vid)
                {
                    const Server& server = res.server(vid);
                    const double Ri = ReliabilityModelDVFS::task_reliability_from_workload(job, server, FMAX);
                    if (Ri > fb_Ri)
                    {
                        fb_Ri = Ri;
                        fb_vid = vid;
                    }
                }

                if (fb_vid == kInvalidServer)
                {
                    throw std::runtime_error("HEFT_R(MSL): fallback failed (no server?)");
                }

                TaskTiming dur;
                TimeModelCTM_v1::compute_task_duration(wf, res, jid, fb_vid, FMAX, timing, dur);

                const Time start = std::max(server_available[(size_t)fb_vid], dur.start_time);
                const Time finish = start + dur.total_duration;

                found = true;
                best_vid = fb_vid;
                best_finish = finish;
                best_start = start;
                best_dur = dur;
                best_Ri = fb_Ri;
            }

            // ----- 鍐欏洖 timing -----
            TaskTiming t = best_dur;
            t.server = best_vid;
            t.f = FMAX;
            t.start_time = best_start;
            t.finish_time = best_finish;
            t.start_of_compute_real = best_start + t.upload_time;
            t.end_processing_time = t.start_of_compute_real + t.proc_time;
            t.rel = std::max(EPS_TASK, std::min(1.0, best_Ri));
            t.scheduled = true;

            EnergyModelDVFS::fill_task_energy(t, res.server(best_vid));

            sol.task_to_server[(size_t)jid] = best_vid;
            sol.timing[(size_t)jid] = t;

            timing[(size_t)jid] = t; // 缁欏悗缁换鍔″綋鐖朵换锟?timing 锟?
            server_available[(size_t)best_vid] = best_finish;

            sol.energy_total += t.energy;
            sol.makespan = std::max(sol.makespan, best_finish);

            RassG *= t.rel;
            RassG = std::max(EPS_G, std::min(1.0, RassG));
            sol.R_G = RassG;
        }

        return sol;
    }
}
