#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "../model/workflow.h"
#include "../model/resource.h"
#include "../model/solution.h"

namespace qhh {

struct TimeModelCTM_v1 {
  // ===================== Paper-style Time Model (通信不占CPU) =====================

  // 1) CPU/server timeline only accounts for compute time proc_time


  //


  static void compute_task_duration(
      const Workflow& wf,
      const ResourcePool& res,
      JobId job_id,
      ServerId vid,
      double f,  
      const std::vector<TaskTiming>& timing,  
      TaskTiming& out                         
  ) {
    const Job& job = wf.job(job_id);
    const Server& server = res.server(vid);

    // 1) EST = max_{p in parents}( AFT(p) + e_{p->job} )
    //    e = 0 (same server) else bytes / min(bw_src, bw_dst)
    Time est = 0.0;
    const double bw_dst = res.bandwidth_of_server(vid);

    for (JobId p : job.parents) {
      const auto& tp = timing.at(static_cast<size_t>(p));
      if (!tp.scheduled) throw std::runtime_error("Parent not scheduled yet");
      if (tp.server == kInvalidServer) throw std::runtime_error("Parent server invalid");

      Time comm = 0.0;
      if (tp.server != vid) {
        const double bw_src = res.bandwidth_of_server(tp.server);
        const double bw_eff = std::max(1e-9, std::min(bw_src, bw_dst));

        auto it = job.in_from_parent.find(p);
        if (it == job.in_from_parent.end()) {
          throw std::runtime_error("in_from_parent missing for an edge");
        }
        const double bytes = std::max(0.0, it->second);
        comm = static_cast<Time>(bytes / bw_eff);
      }
      est = std::max(est, tp.finish_time + comm);
    }

    // 2) proc_time is the only occupied CPU/server duration
    const double fmax = std::max(1e-12, server.f_max_ratio());
    const double freal = std::max(1e-12, f);
    // w_{i,k}: execution time of task i on server k at f_max.
    // Runtime under DVFS scales as w_{i,k} * f_max / f.
    if (!job.has_exec_time_at_fmax(vid)) {
      throw std::runtime_error("TimeModelCTM_v1: exec_time_fmax_by_server missing");
    }
    const Time w_ik_at_fmax = job.exec_time_at_fmax(vid);
    const Time proc = static_cast<Time>(w_ik_at_fmax * (fmax / freal));

    out.server = vid;
    out.f = freal;


    out.start_time = est;
    out.proc_time = proc;
    out.finish_time = est + proc;
    out.total_duration = proc;


    out.upload_time = 0.0;
    out.download_time = 0.0;
    out.transfer_time_sum = 0.0;

    out.start_of_compute_real = out.start_time; // upload=0
    out.end_processing_time = out.finish_time;
  }
};

} // namespace qhh
