#pragma once

#include <vector>
#include <stdexcept>
#include <queue>
#include <algorithm>

#include "job.h"
#include "types.h"

namespace qhh {

class Workflow {
public:
  std::vector<Job> jobs;

  Time deadline = 0.0;
  Reliability R_max = 1.0;
  Reliability R_min = 0.0;

  Workflow() = default;

  Workflow(Time deadline_, Reliability Rmax_, Reliability Rmin_)
      : deadline(deadline_), R_max(Rmax_), R_min(Rmin_) {}

  void resize(size_t n) {
    jobs.resize(n);
    for (size_t i = 0; i < n; ++i) jobs[i].id = static_cast<JobId>(i);
  }

  size_t num_jobs() const { return jobs.size(); }

  Job& job(JobId id) {
    if (id < 0 || static_cast<size_t>(id) >= jobs.size())
      throw std::out_of_range("job id");
    return jobs[static_cast<size_t>(id)];
  }

  const Job& job(JobId id) const {
    if (id < 0 || static_cast<size_t>(id) >= jobs.size())
      throw std::out_of_range("job id");
    return jobs[static_cast<size_t>(id)];
  }

  void build_children_from_parents() {
    for (auto& j : jobs) j.children.clear();
    for (const auto& j : jobs) {
      for (auto p : j.parents) {
        job(p).children.push_back(j.id);
      }
    }
  }


  std::vector<JobId> topological_order() const {
    const size_t n = jobs.size();
    std::vector<int> indeg(n, 0);
    for (size_t i = 0; i < n; ++i) indeg[i] = (int)jobs[i].parents.size();

    std::queue<JobId> q;
    for (size_t i = 0; i < n; ++i) {
      if (indeg[i] == 0) q.push((JobId)i);
    }

    std::vector<JobId> topo;
    topo.reserve(n);

    while (!q.empty()) {
      JobId u = q.front();
      q.pop();
      topo.push_back(u);

      const auto& ch = jobs[(size_t)u].children;
      for (JobId v : ch) {
        const size_t vv = (size_t)v;
        indeg[vv] -= 1;
        if (indeg[vv] == 0) q.push(v);
      }
    }

    if (topo.size() != n) {
      throw std::runtime_error("Workflow.topological_order: graph is not DAG");
    }
    return topo;
  }


  // node_cost = data_up/bw + avg_exec_time_at_fmax + data_down/bw
  // rank_u(i) = node_cost + max_succ( edge_bytes(i->succ)/bw + rank_u(succ) )

  void calculate_upward_ranks(double avg_processing_speed, double avg_transmission_speed) {
    const double bw = (avg_transmission_speed > 0.0) ? avg_transmission_speed : 0.0;
    if (bw <= 0.0) throw std::invalid_argument("calculate_upward_ranks: avg_transmission_speed must > 0");

    // 确保 children 可用

    build_children_from_parents();

    // init
    for (auto& j : jobs) j.upward_rank = 0.0;

    // topo
    const auto topo = topological_order();

    // reversed topo
    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
      const JobId jid = *it;
      Job& j = jobs[(size_t)jid];

      // 节点代价：external upload + compute + final download
      const double ext_in = (j.data_up > 0.0) ? j.data_up : 0.0;
      const double final_out = (j.data_down > 0.0) ? j.data_down : 0.0;
      double exec_at_fmax_avg = 0.0;
      if (!j.exec_time_fmax_by_server.empty()) {
        double sum_exec = 0.0;
        size_t cnt_exec = 0;
        for (double t : j.exec_time_fmax_by_server) {
          if (t > 0.0) {
            sum_exec += t;
            ++cnt_exec;
          }
        }
        if (cnt_exec > 0) {
          exec_at_fmax_avg = sum_exec / static_cast<double>(cnt_exec);
        }
      } else {
        throw std::runtime_error("Workflow::calculate_upward_ranks: exec_time_fmax_by_server missing");
      }

      const double node_cost = (ext_in / bw) + exec_at_fmax_avg + (final_out / bw);

      // max_{succ}( comm + rank_u(succ) )
      double best = 0.0;
      for (JobId succ_id : j.children) {
        const Job& succ = jobs[(size_t)succ_id];

        double edge_bytes = 0.0;
        auto itw = succ.in_from_parent.find(jid);
        if (itw != succ.in_from_parent.end()) {
          edge_bytes = (itw->second > 0.0) ? itw->second : 0.0;
        }

        const double cand = (edge_bytes / bw) + succ.upward_rank;
        if (cand > best) best = cand;
      }

      j.upward_rank = node_cost + best;
    }
  }
};

} // namespace qhh
