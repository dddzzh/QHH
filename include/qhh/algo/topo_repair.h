#pragma once
#include <vector>
#include <queue>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include "../model/workflow.h"

namespace qhh {

// 用 proposed 的“位置优先级”来修复成合法 topo：
// - ready 集合里总是优先弹出在 proposed 中更靠前的任务
// - O((N+E) log N)，不会改 env，不会产生脏状态
inline void repair_topo_by_priority_inplace(const Workflow& wf, std::vector<JobId>& order) {
  const size_t N = wf.num_jobs();
  if (N == 0) { order.clear(); return; }

  if (order.size() != N) {
    order = wf.topological_order();
    return;
  }
  // 先模拟调度看看符合拓扑排序吗
  for (auto jid:order)
  {
    auto job = wf.job(jid);

  }
  // pos[jid] = jid 在 proposed 里的位置；缺失/重复会被处理
  std::vector<int> pos(N, std::numeric_limits<int>::max());
  std::vector<uint8_t> seen(N, 0);
  for (size_t i = 0; i < order.size(); ++i) {
    const JobId jid = order[i];
    if (jid < 0 || static_cast<size_t>(jid) >= N) continue;
    if (seen[static_cast<size_t>(jid)]) continue;
    seen[static_cast<size_t>(jid)] = 1;
    pos[static_cast<size_t>(jid)] = static_cast<int>(i);
  }
  // 把缺失的 job 填上（放到最后）
  {
    int tail = static_cast<int>(N);
    for (size_t jid = 0; jid < N; ++jid) {
      if (!seen[jid]) pos[jid] = tail++;
    }
  }

  // indegree
  std::vector<int> indeg(N, 0);
  for (size_t j = 0; j < N; ++j) {
    indeg[j] = static_cast<int>(wf.job(static_cast<JobId>(j)).parents.size());
  }

  struct Node {
    int p;
    JobId jid;
    bool operator>(const Node& o) const {
      if (p != o.p) return p > o.p;
      return jid > o.jid;
    }
  };

  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  for (size_t j = 0; j < N; ++j) {
    if (indeg[j] == 0) pq.push(Node{pos[j], static_cast<JobId>(j)});
  }

  std::vector<JobId> out;
  out.reserve(N);

  while (!pq.empty()) {
    const Node cur = pq.top(); pq.pop();
    out.push_back(cur.jid);

    const auto& ch = wf.job(cur.jid).children;
    for (JobId c : ch) {
      if (c < 0 || static_cast<size_t>(c) >= N) continue;
      int& d = indeg[static_cast<size_t>(c)];
      d -= 1;
      if (d == 0) pq.push(Node{pos[static_cast<size_t>(c)], c});
    }
  }

  if (out.size() != N) {
    // 图如果有环/数据异常，直接退回 wf 的 topo_order
    order = wf.topological_order();
    return;
  }
  order.swap(out);
}

// 计算 level（最长路层级），给 same_level_swap 用
inline std::vector<int> compute_levels(const Workflow& wf) {
  const size_t N = wf.num_jobs();
  std::vector<int> lvl(N, 0);
  auto topo = wf.topological_order();
  for (JobId jid : topo) {
    int best = 0;
    for (JobId p : wf.job(jid).parents) {
      if (p < 0 || static_cast<size_t>(p) >= N) continue;
      best = std::max(best, lvl[static_cast<size_t>(p)] + 1);
    }
    lvl[static_cast<size_t>(jid)] = best;
  }
  return lvl;
}

} // namespace qhh
