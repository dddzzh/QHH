#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../model/workflow.h"
#include "../model/resource.h"
#include "../model/solution.h"

namespace qhh {

struct ReliabilityModelDVFS {

  static constexpr double kEps = 1e-12;

  static double ln10() {
    static const double v = std::log(10.0);
    return v;
  }

  static double f_min_ratio(const Server& server) {
    if (server.freq_levels.empty()) return 1.0;
    return *std::min_element(server.freq_levels.begin(), server.freq_levels.end());
  }

  static double f_max_ratio(const Server& server) {
    return std::max(kEps, server.f_max_ratio());
  }

  static double clamp_f(const Server& server, double f) {
    const double fmax = f_max_ratio(server);
    const double fmin = std::min(fmax, std::max(kEps, f_min_ratio(server)));
    double x = std::max(kEps, f);
    if (x > fmax) x = fmax;
    if (x < fmin) x = fmin;
    return x;
  }

  static double pow10(double x) {
    // 10^x = exp(ln(10)*x)
    return std::exp(ln10() * x);
  }

  // λ(f) = λ_max * 10^{(f_max - f)/(f_max - f_min)}
  static double failure_rate(const Server& server, double f) {
    const double lam_max = std::max(0.0, server.rel.lambda_max);
    if (lam_max <= 0.0) return 0.0;

    const double fmax = f_max_ratio(server);
    const double fmin = f_min_ratio(server);
    const double den  = std::max(kEps, fmax - fmin);

    const double ff = clamp_f(server, f);
    const double x  = (fmax - ff) / den;

    return lam_max * pow10(x);
  }


  static Reliability task_reliability_from_timing(const Server& server, const TaskTiming& t) {
    const double lam = failure_rate(server, t.f);
    const double exec_t = std::max<Time>(0.0, t.proc_time);
    const double r = std::exp(-lam * exec_t);
    if (r < 0.0) return 0.0;
    if (r > 1.0) return 1.0;
    return r;
  }


  // Base execution time comes from job.exec_time_fmax_by_server[server.id].
  static Reliability task_reliability_from_workload(const Job& job, const Server& server, double f) {
    const double ff = clamp_f(server, f);
    const double fmax = f_max_ratio(server);
    if (!job.has_exec_time_at_fmax(server.id)) {
      throw std::runtime_error("ReliabilityModelDVFS: exec_time_fmax_by_server missing");
    }
    const double exec_t = job.exec_time_at_fmax(server.id) * (fmax / ff);
    const double lam = failure_rate(server, ff);
    const double r = std::exp(-lam * exec_t);
    if (r < 0.0) return 0.0;
    if (r > 1.0) return 1.0;
    return r;
  }

  static void fill_task_reliability(TaskTiming& t, const Server& server) {
    t.rel = task_reliability_from_timing(server, t);
  }


  // task.R_max = max_server R(task, server, f_max(server))
  // task.R_min = min_server R(task, server, f_min(server))
  static void fill_workflow_Rmin_Rmax(Workflow& wf, const ResourcePool& res) {
    if (wf.jobs.empty() || res.servers.empty()) {
      wf.R_max = 1.0;
      wf.R_min = 0.0;
      return;
    }


    for (auto& job : wf.jobs) {
      double best_max = 0.0;
      double worst_min = 1.0;

      for (const auto& server : res.servers) {
        const double fmax = f_max_ratio(server);
        const double fmin = f_min_ratio(server);

        const double rmax = task_reliability_from_workload(job, server, fmax);
        const double rmin = task_reliability_from_workload(job, server, fmin);

        if (rmax > best_max) best_max = rmax;
        if (rmin < worst_min) worst_min = rmin;
      }

      job.R_max = best_max;
      job.R_min = worst_min;
    }

    // workflow.R_max = Π job.R_max ; workflow.R_min = Π job.R_min

    double logRmax = 0.0;
    double logRmin = 0.0;

    for (const auto& job : wf.jobs) {
      const double a = std::max(1e-300, std::min(1.0, job.R_max));
      const double b = std::max(1e-300, std::min(1.0, job.R_min));
      logRmax += std::log(a);
      logRmin += std::log(b);
    }

    wf.R_max = std::exp(logRmax);
    wf.R_min = std::exp(logRmin);
  }
};

} // namespace qhh
