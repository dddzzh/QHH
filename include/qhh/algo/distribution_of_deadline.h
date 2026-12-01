#pragma once
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <string>

#include "qhh/env/env.h"
#include "qhh/model/solution.h"
#include "qhh/model/workflow.h"

namespace qhh {

struct SubDeadlineStats {
  Time D = 0.0;
  Time Tmin = 0.0;
  Time base_makespan = 0.0;
  double Sr = 1.0;
  size_t num_tasks = 0;
};


struct SubDeadlineDetails {
  std::vector<Time> EFT;
  std::vector<Time> LFT;
  std::vector<Time> Di;
};

inline static std::vector<JobId> _pick_order_ids(const Env& env, const ScheduleSolution& nap) {
  const size_t N = env.wf.num_jobs();
  if (nap.task_order.size() == N) return nap.task_order;

  // 兜底：按 upward_rank 排序
  std::vector<JobId> order;
  order.reserve(N);
  for (size_t i = 0; i < N; ++i) order.push_back((JobId)i);

  std::stable_sort(order.begin(), order.end(),
                   [&](JobId a, JobId b) {
                     return env.wf.job(a).upward_rank > env.wf.job(b).upward_rank;
                   });
  return order;
}

// 论文式通信：e_{i,j} = bytes(i->j) / min(bw_i, bw_j)，同 server 则为 0
// 边上的传输字节数存于 child.in_from_parent[parent]。
inline static Time _edge_comm_time(const Env& env,
                                  JobId parent,
                                  JobId child,
                                  ServerId server_parent,
                                  ServerId server_child)
{
  if (server_parent == server_child) return (Time)0.0;

  const double bw_src = env.res.bandwidth_of_server(server_parent);
  const double bw_dst = env.res.bandwidth_of_server(server_child);
  const double bw_eff = std::max(1e-9, std::min(bw_src, bw_dst));

  const Job& cj = env.wf.job(child);
  auto it = cj.in_from_parent.find(parent);
  if (it == cj.in_from_parent.end()) {
    throw std::runtime_error("distribute_sub_deadlines_IEE_pure: in_from_parent missing for an edge");
  }
  const double bytes = std::max(0.0, it->second);
  return (Time)(bytes / bw_eff);
}

// - 全局 D 必须已设置（D>0）
// - nap 必须是完整调度结果（nap.timing[*].scheduled=true, nap.task_to_server[*]!=-1）
//
// 通信不占用服务器的计算时间。
// 1) EFT 取 nap.finish_time（只包含计算结束）
// 2) 后继约束在回溯/分配时采用：child_slot_start - e_{i,child}
// 3) 伸缩阶段：对 e 也做 Sr 伸缩，使其与 ext_slot_start 在同一时间尺度
inline SubDeadlineDetails distribute_sub_deadlines_IEE_pure(
    Env& env,
    const ScheduleSolution& nap,
    SubDeadlineStats* stats_out = nullptr,
    bool return_details = true
) {
  const size_t N = env.wf.num_jobs();
  if (N == 0) return SubDeadlineDetails{};

  const Time D = env.wf.deadline;
  if (!(D > 0.0)) {
    throw std::runtime_error("distribute_sub_deadlines_IEE_pure: workflow.deadline not set (D<=0)");
  }

  if (nap.task_to_server.size() != N || nap.timing.size() != N) {
    throw std::runtime_error("distribute_sub_deadlines_IEE_pure: nap size mismatch");
  }

  // 确保 children 可用
  env.wf.build_children_from_parents();

  // ===== 0) 读取 nap 的 EFT / assign_server / slot_start / total_duration =====
  std::vector<ServerId> assign_server(N, kInvalidServer);
  std::vector<Time> EFT(N, 0.0);
  std::vector<Time> slot_start_base(N, 0.0);   // 槽开始（会在回溯中被改写）
  std::vector<Time> total_dur(N, 0.0);

  Time Tmin = 0.0;
  for (size_t jid = 0; jid < N; ++jid) {
    const ServerId vid = nap.task_to_server[jid];
    if (vid == kInvalidServer) {
      throw std::runtime_error("distribute_sub_deadlines_IEE_pure: nap.task_to_server has -1");
    }
    assign_server[jid] = vid;

    const TaskTiming& t = nap.timing[jid];
    if (!t.scheduled) {
      throw std::runtime_error("distribute_sub_deadlines_IEE_pure: nap.timing has unscheduled task");
    }

    EFT[jid] = t.finish_time;
    Tmin = std::max(Tmin, EFT[jid]);

    // 槽开始：实际 start_time
    slot_start_base[jid] = t.start_time;


    total_dur[jid] = (t.total_duration > 0.0) ? t.total_duration : t.proc_time;
    if (total_dur[jid] < 0.0) total_dur[jid] = 0.0;
  }

  // base_makespan：优先 nap.makespan（否则用 Tmin）
  Time base_makespan = (nap.makespan > 0.0) ? nap.makespan : Tmin;

  // ===== 1) order_ids / pos =====
  const std::vector<JobId> order_ids = _pick_order_ids(env, nap);

  std::vector<int> pos(N, -1);
  for (size_t i = 0; i < order_ids.size(); ++i) {
    const JobId jid = order_ids[i];
    if (jid < 0 || (size_t)jid >= N) {
      throw std::runtime_error("distribute_sub_deadlines_IEE_pure: invalid job id in order_ids");
    }
    pos[(size_t)jid] = (int)i;
  }

  // ===== 2) 回溯 LFT^base（论文式：child_slot_start - e_{i,child} / 同VM后续槽开始）=====
  std::vector<Time> LFT_base(N, base_makespan);

  for (int idx = (int)order_ids.size() - 1; idx >= 0; --idx) {
    const JobId jid = order_ids[(size_t)idx];
    const ServerId vmi = assign_server[(size_t)jid];

    Time best_bound = base_makespan;

    // 2.1 后继约束：min(slot_start(child) - e)
    const Job& job = env.wf.job(jid);
    for (JobId cid : job.children) {
      if (cid < 0 || (size_t)cid >= N) continue;
      const ServerId vmc = assign_server[(size_t)cid];
      const Time e = _edge_comm_time(env, jid, cid, vmi, vmc);
      const Time bound = std::max<Time>(0.0, slot_start_base[(size_t)cid] - e);
      best_bound = std::min(best_bound, bound);
    }

    // 2.2 同VM后续任务占位：min(slot_start(tj))
    for (int jdx = idx + 1; jdx < (int)order_ids.size(); ++jdx) {
      const JobId tj = order_ids[(size_t)jdx];
      if (assign_server[(size_t)tj] == vmi) {
        best_bound = std::min(best_bound, slot_start_base[(size_t)tj]);
      }
    }

    const Time ET = total_dur[(size_t)jid];
    const Time LFT = best_bound;
    const Time ST_slot = LFT - ET;

    slot_start_base[(size_t)jid] = ST_slot;
    LFT_base[(size_t)jid] = LFT;
  }

  // ===== 3) 伸缩 Sr = D / base_makespan =====
  double Sr = 1.0;
  if (D > 0.0 && base_makespan > 0.0) Sr = (double)(D / base_makespan);

  std::vector<Time> ext_slot_start(N, 0.0);
  std::vector<Time> ext_finish(N, 0.0);
  for (JobId jid : order_ids) {
    const Time st_slot = slot_start_base[(size_t)jid];
    const Time et = total_dur[(size_t)jid];

    const Time st_ext = (Time)(Sr * st_slot);
    const Time ft_ext = st_ext + (Time)(Sr * et);

    ext_slot_start[(size_t)jid] = st_ext;
    ext_finish[(size_t)jid] = ft_ext;
  }

  // ===== 4) nap 映射上算 LFT_i(ap(i))：min(D, succ_start - Sr*e, sameVM_next_start) =====
  auto LFT_assigned = [&](JobId jid) -> Time {
    const ServerId vid_cur = assign_server[(size_t)jid];
    Time best = D;

    const Job& job = env.wf.job(jid);
    for (JobId cid : job.children) {
      if (cid < 0 || (size_t)cid >= N) continue;
      const ServerId vmc = assign_server[(size_t)cid];
      const Time e = _edge_comm_time(env, jid, cid, vid_cur, vmc);
      const Time bound = std::max<Time>(0.0, ext_slot_start[(size_t)cid] - (Time)(Sr * e));
      best = std::min(best, bound);
    }

    const int p = pos[(size_t)jid];
    if (p >= 0) {
      for (int jdx = p + 1; jdx < (int)order_ids.size(); ++jdx) {
        const JobId tj = order_ids[(size_t)jdx];
        if (assign_server[(size_t)tj] == vid_cur) {
          best = std::min(best, ext_slot_start[(size_t)tj]);
        }
      }
    }

    return best;
  };

  // ===== 5) 写回子deadline：D_i = max(EFT_i, LFT_i(ap(i))) =====
  std::vector<Time> Di(N, 0.0);
  std::vector<Time> LFTi(N, 0.0);

  for (size_t jid = 0; jid < N; ++jid) {
    const Time eft = EFT[jid];
    const Time lft = LFT_assigned((JobId)jid);
    const Time di = std::max(eft, lft);

    env.wf.job((JobId)jid).sub_deadline = di;
    Di[jid] = di;
    LFTi[jid] = lft;
  }

  // ===== 6) stats =====
  if (stats_out) {
    stats_out->D = D;
    stats_out->Tmin = Tmin;
    stats_out->base_makespan = base_makespan;
    stats_out->Sr = Sr;
    stats_out->num_tasks = N;
  }

  if (!return_details) return SubDeadlineDetails{};

  SubDeadlineDetails details;
  details.EFT = std::move(EFT);
  details.LFT = std::move(LFTi);
  details.Di  = std::move(Di);
  return details;
}

} // namespace qhh
