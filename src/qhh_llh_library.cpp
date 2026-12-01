#include "qhh/algo/qhh_llh_library.h"

#include "qhh/algo/llh_for_sol.h"
#include "qhh/algo/topo_repair.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace qhh {
    namespace {

        static std::vector<int> g_level_by_job;
        static bool g_level_ready = false;

        static void bind_levels_once_(const Workflow& wf) {
            g_level_by_job = ::qhh::compute_levels(wf);
            g_level_ready = true;
        }

        static void llh_same_level_swap_bound(ScheduleSolution& sol,
                                              const Workflow& wf,
                                              const ResourcePool& res,
                                              std::mt19937_64& rng)
        {
            if (!g_level_ready) {
                bind_levels_once_(wf);
            }
            llh_same_level_swap(sol, wf, res, g_level_by_job, rng);
        }

        struct InsertRange {
            int left = 0;
            int right = -1;
            bool valid = false;
        };

        struct ApplyOrderResult {
            bool applied = false;
            bool repaired = false;
        };

        static int rand_int_local_(std::mt19937_64& rng, int lo, int hi) {
            std::uniform_int_distribution<int> dist(lo, hi);
            return dist(rng);
        }

        static int clamp_int_(int v, int lo, int hi) {
            return std::max(lo, std::min(v, hi));
        }

        static bool validate_order_permutation(const std::vector<JobId>& order,
                                               const Workflow& wf)
        {
            const size_t n = wf.num_jobs();
            if (order.size() != n) return false;

            std::vector<unsigned char> seen(n, 0);
            for (JobId jid : order) {
                if (jid < 0 || static_cast<size_t>(jid) >= n) return false;
                const size_t idx = static_cast<size_t>(jid);
                if (seen[idx]) return false;
                seen[idx] = 1;
            }
            return true;
        }

        static bool is_topological_order(const std::vector<JobId>& order,
                                         const Workflow& wf)
        {
            const size_t n = wf.num_jobs();
            if (!validate_order_permutation(order, wf)) return false;

            std::vector<int> pos(n, -1);
            for (size_t i = 0; i < order.size(); ++i) {
                pos[static_cast<size_t>(order[i])] = static_cast<int>(i);
            }

            for (size_t j = 0; j < n; ++j) {
                const JobId child = static_cast<JobId>(j);
                for (JobId parent : wf.job(child).parents) {
                    if (parent < 0 || static_cast<size_t>(parent) >= n) continue;
                    if (pos[static_cast<size_t>(parent)] >= pos[j]) return false;
                }

                const JobId parent = static_cast<JobId>(j);
                for (JobId child2 : wf.job(parent).children) {
                    if (child2 < 0 || static_cast<size_t>(child2) >= n) continue;
                    if (pos[j] >= pos[static_cast<size_t>(child2)]) return false;
                }
            }
            return true;
        }

        static InsertRange get_legal_insert_range_after_remove(
            const std::vector<JobId>& reduced_order,
            JobId task,
            const Workflow& wf)
        {
            const size_t n = wf.num_jobs();
            if (task < 0 || static_cast<size_t>(task) >= n) return InsertRange{};

            std::vector<int> pos(n, -1);
            for (size_t i = 0; i < reduced_order.size(); ++i) {
                const JobId jid = reduced_order[i];
                if (jid >= 0 && static_cast<size_t>(jid) < n) {
                    pos[static_cast<size_t>(jid)] = static_cast<int>(i);
                }
            }

            int left = 0;
            int right = static_cast<int>(reduced_order.size());
            const auto& job = wf.job(task);

            for (JobId parent : job.parents) {
                if (parent < 0 || static_cast<size_t>(parent) >= n) continue;
                const int p = pos[static_cast<size_t>(parent)];
                if (p >= 0) left = std::max(left, p + 1);
            }

            for (JobId child : job.children) {
                if (child < 0 || static_cast<size_t>(child) >= n) continue;
                const int p = pos[static_cast<size_t>(child)];
                if (p >= 0) right = std::min(right, p);
            }

            InsertRange range;
            range.left = left;
            range.right = right;
            range.valid = (left <= right);
            return range;
        }

        static std::vector<JobId> repair_topological_order(
            const std::vector<JobId>& candidate_order,
            const Workflow& wf,
            std::mt19937_64& /*rng*/)
        {
            const size_t n = wf.num_jobs();
            if (!validate_order_permutation(candidate_order, wf)) return {};

            std::vector<int> priority_pos(n, std::numeric_limits<int>::max());
            for (size_t i = 0; i < candidate_order.size(); ++i) {
                priority_pos[static_cast<size_t>(candidate_order[i])] = static_cast<int>(i);
            }

            std::vector<int> indeg(n, 0);
            for (size_t j = 0; j < n; ++j) {
                for (JobId parent : wf.job(static_cast<JobId>(j)).parents) {
                    if (parent >= 0 && static_cast<size_t>(parent) < n) {
                        ++indeg[j];
                    }
                }
            }

            struct Node {
                int priority;
                JobId jid;
                bool operator>(const Node& other) const {
                    if (priority != other.priority) return priority > other.priority;
                    return jid > other.jid;
                }
            };

            std::priority_queue<Node, std::vector<Node>, std::greater<Node>> available;
            for (size_t j = 0; j < n; ++j) {
                if (indeg[j] == 0) {
                    available.push(Node{priority_pos[j], static_cast<JobId>(j)});
                }
            }

            std::vector<JobId> repaired;
            repaired.reserve(n);

            while (!available.empty()) {
                const Node cur = available.top();
                available.pop();
                repaired.push_back(cur.jid);

                for (JobId child : wf.job(cur.jid).children) {
                    if (child < 0 || static_cast<size_t>(child) >= n) continue;
                    int& d = indeg[static_cast<size_t>(child)];
                    --d;
                    if (d == 0) {
                        available.push(Node{priority_pos[static_cast<size_t>(child)], child});
                    }
                }
            }

            if (repaired.size() != n) return {};
            return repaired;
        }

        static ApplyOrderResult safe_apply_order_with_repair(
            ScheduleSolution& sol,
            const std::vector<JobId>& candidate,
            const Workflow& wf,
            std::mt19937_64& rng)
        {
            ApplyOrderResult result;
            if (candidate.size() != sol.task_order.size()) return result;
            if (!validate_order_permutation(candidate, wf)) return result;

            if (is_topological_order(candidate, wf)) {
                sol.task_order = candidate;
                result.applied = true;
                return result;
            }

            std::vector<JobId> repaired = repair_topological_order(candidate, wf, rng);
            if (!repaired.empty() && is_topological_order(repaired, wf)) {
                sol.task_order = std::move(repaired);
                result.applied = true;
                result.repaired = true;
            }
            return result;
        }

        static std::uint64_t hash_order(const std::vector<JobId>& order) {
            std::uint64_t h = 1469598103934665603ull;
            for (JobId jid : order) {
                h ^= static_cast<std::uint64_t>(static_cast<std::int64_t>(jid)) + 0x9e3779b97f4a7c15ull;
                h *= 1099511628211ull;
            }
            return h;
        }

        static std::vector<JobId> remove_one_at_(const std::vector<JobId>& order, int pos) {
            std::vector<JobId> out = order;
            out.erase(out.begin() + pos);
            return out;
        }

        static int find_pos_(const std::vector<JobId>& order, JobId task) {
            const auto it = std::find(order.begin(), order.end(), task);
            if (it == order.end()) return -1;
            return static_cast<int>(std::distance(order.begin(), it));
        }

        static double total_task_data_(JobId jid, const Workflow& wf) {
            const size_t n = wf.num_jobs();
            if (jid < 0 || static_cast<size_t>(jid) >= n) return 0.0;

            const auto& job = wf.job(jid);
            double total = std::max(0.0, job.data_up) + std::max(0.0, job.data_down);

            for (const auto& kv : job.in_from_parent) {
                if (kv.second > 0.0) total += kv.second;
            }

            for (JobId child : job.children) {
                if (child < 0 || static_cast<size_t>(child) >= n) continue;
                const auto& child_job = wf.job(child);
                const auto it = child_job.in_from_parent.find(jid);
                if (it != child_job.in_from_parent.end() && it->second > 0.0) {
                    total += it->second;
                }
            }
            return total;
        }

        static double compute_task_importance(JobId task,
                                              const ScheduleSolution& sol,
                                              const Workflow& wf)
        {
            const size_t n = wf.num_jobs();
            if (task < 0 || static_cast<size_t>(task) >= n) return 0.0;

            const auto& job = wf.job(task);
            double importance = 0.0;

            if (static_cast<size_t>(task) < sol.timing.size()) {
                const auto& timing = sol.timing[static_cast<size_t>(task)];
                if (timing.energy > 0.0) {
                    importance += timing.energy;
                }
                if (timing.finish_time > 0.0 && job.sub_deadline > 0.0) {
                    const double slack = job.sub_deadline - timing.finish_time;
                    importance += 100.0 / (1.0 + std::max(0.0, slack));
                    if (slack < 0.0) importance += 100.0;
                }
            }

            importance += 0.01 * std::max(0.0, job.workload);
            importance += 0.001 * total_task_data_(task, wf);
            importance += 0.01 * std::max(0.0, job.upward_rank);
            importance += 0.1 * static_cast<double>(job.parents.size() + job.children.size());
            return importance;
        }

    } // anonymous

    void llh_local_legal_insert_or_swap(ScheduleSolution& sol,
                                        const Workflow& wf,
                                        const ResourcePool&,
                                        std::mt19937_64& rng)
    {
        const std::vector<JobId> original = sol.task_order;
        const int n = static_cast<int>(original.size());
        if (n <= 2) return;

        (void)hash_order(original);

        for (int tries = 0; tries < 20; ++tries) {
            const int old_pos = rand_int_local_(rng, 0, n - 1);
            const JobId task = original[static_cast<size_t>(old_pos)];
            std::vector<JobId> reduced = remove_one_at_(original, old_pos);

            const InsertRange range = get_legal_insert_range_after_remove(reduced, task, wf);
            if (!range.valid) continue;

            const int local_left = std::max(range.left, old_pos - 3);
            const int local_right = std::min(range.right, old_pos + 3);
            if (local_left > local_right) continue;

            const int new_pos = rand_int_local_(rng, local_left, local_right);
            if (new_pos == old_pos) continue;

            std::vector<JobId> candidate = reduced;
            candidate.insert(candidate.begin() + new_pos, task);
            if (candidate == original) continue;

            if (safe_apply_order_with_repair(sol, candidate, wf, rng).applied) return;
        }
    }

    void llh_critical_or_energy_task_reinsert(ScheduleSolution& sol,
                                              const Workflow& wf,
                                              const ResourcePool&,
                                              std::mt19937_64& rng)
    {
        const std::vector<JobId> original = sol.task_order;
        const int n = static_cast<int>(original.size());
        if (n <= 2) return;

        std::vector<std::pair<double, JobId>> scored;
        scored.reserve(original.size());
        double best_importance = 0.0;
        for (JobId jid : original) {
            const double importance = compute_task_importance(jid, sol, wf);
            best_importance = std::max(best_importance, importance);
            scored.emplace_back(importance, jid);
        }

        JobId task = original[static_cast<size_t>(rand_int_local_(rng, 0, n - 1))];
        if (best_importance > 1e-12) {
            std::sort(scored.begin(), scored.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
            const int top_count = std::max(1, (n + 4) / 5);
            task = scored[static_cast<size_t>(rand_int_local_(rng, 0, top_count - 1))].second;
        }

        const int old_pos = find_pos_(original, task);
        if (old_pos < 0) return;

        std::vector<JobId> reduced = remove_one_at_(original, old_pos);
        const InsertRange range = get_legal_insert_range_after_remove(reduced, task, wf);
        if (!range.valid) return;

        std::vector<int> positions;
        positions.reserve(10);
        positions.push_back(range.left);
        positions.push_back(range.right);
        positions.push_back((range.left + range.right) / 2);
        positions.push_back(clamp_int_(old_pos - 3, range.left, range.right));
        positions.push_back(clamp_int_(old_pos + 3, range.left, range.right));
        for (int i = 0; i < 5; ++i) {
            positions.push_back(rand_int_local_(rng, range.left, range.right));
        }
        std::sort(positions.begin(), positions.end());
        positions.erase(std::unique(positions.begin(), positions.end()), positions.end());
        std::shuffle(positions.begin(), positions.end(), rng);

        for (int pos : positions) {
            if (pos == old_pos) continue;
            std::vector<JobId> candidate = reduced;
            candidate.insert(candidate.begin() + pos, task);
            if (candidate == original) continue;

            if (safe_apply_order_with_repair(sol, candidate, wf, rng).applied) return;
        }
    }

    void llh_medium_block_relocate(ScheduleSolution& sol,
                                   const Workflow& wf,
                                   const ResourcePool&,
                                   std::mt19937_64& rng)
    {
        const std::vector<JobId> original = sol.task_order;
        const int n = static_cast<int>(original.size());
        if (n <= 5) return;

        const int block_size = clamp_int_(n / 20, 3, 8);
        if (block_size >= n) return;

        const int start = rand_int_local_(rng, 0, n - block_size);
        std::vector<JobId> block(original.begin() + start, original.begin() + start + block_size);

        std::vector<JobId> reduced;
        reduced.reserve(static_cast<size_t>(n - block_size));
        reduced.insert(reduced.end(), original.begin(), original.begin() + start);
        reduced.insert(reduced.end(), original.begin() + start + block_size, original.end());

        for (int tries = 0; tries < 20; ++tries) {
            const int insert_pos = rand_int_local_(rng, 0, static_cast<int>(reduced.size()));
            if (insert_pos == start) continue;

            std::vector<JobId> candidate;
            candidate.reserve(original.size());
            const auto split = reduced.begin() + insert_pos;
            candidate.insert(candidate.end(), reduced.begin(), split);
            candidate.insert(candidate.end(), block.begin(), block.end());
            candidate.insert(candidate.end(), split, reduced.end());
            if (candidate == original) continue;

            if (safe_apply_order_with_repair(sol, candidate, wf, rng).applied) return;
        }

        std::shuffle(block.begin(), block.end(), rng);
        std::vector<JobId> candidate = reduced;
        for (JobId task : block) {
            const InsertRange range = get_legal_insert_range_after_remove(candidate, task, wf);
            if (!range.valid) return;
            const int insert_pos = rand_int_local_(rng, range.left, range.right);
            candidate.insert(candidate.begin() + insert_pos, task);
        }

        if (candidate.size() == original.size() && candidate != original) {
            (void)safe_apply_order_with_repair(sol, candidate, wf, rng);
        }
    }

    void llh_random_block_reinsert(ScheduleSolution& sol,
                                   const Workflow& wf,
                                   const ResourcePool&,
                                   std::mt19937_64& rng)
    {
        const std::vector<JobId> original = sol.task_order;
        const int n = static_cast<int>(original.size());
        if (n <= 5) return;

        int min_k = std::max(2, n / 20);
        int max_k = std::max(min_k, n / 10);
        max_k = std::min(max_k, 15);
        min_k = std::min(min_k, max_k);
        const int k = rand_int_local_(rng, min_k, max_k);

        std::vector<JobId> pool;
        pool.reserve(original.size());
        const size_t wf_n = wf.num_jobs();
        for (JobId jid : original) {
            if (jid < 0 || static_cast<size_t>(jid) >= wf_n) continue;
            const auto& job = wf.job(jid);
            if (!job.parents.empty() && !job.children.empty()) {
                pool.push_back(jid);
            }
        }
        if (static_cast<int>(pool.size()) < k) {
            pool = original;
        }
        if (static_cast<int>(pool.size()) < k) return;

        std::shuffle(pool.begin(), pool.end(), rng);
        std::vector<JobId> selected(pool.begin(), pool.begin() + k);
        std::unordered_set<JobId> selected_set(selected.begin(), selected.end());

        std::vector<JobId> reduced;
        reduced.reserve(static_cast<size_t>(n - k));
        for (JobId jid : original) {
            if (selected_set.find(jid) == selected_set.end()) {
                reduced.push_back(jid);
            }
        }

        std::shuffle(selected.begin(), selected.end(), rng);
        std::vector<JobId> candidate = reduced;
        for (JobId task : selected) {
            const InsertRange range = get_legal_insert_range_after_remove(candidate, task, wf);
            if (!range.valid) return;
            const int insert_pos = rand_int_local_(rng, range.left, range.right);
            candidate.insert(candidate.begin() + insert_pos, task);
        }

        if (candidate.size() == original.size() && candidate != original) {
            (void)safe_apply_order_with_repair(sol, candidate, wf, rng);
        }
    }

    void llh_random_pair_swap_repair(ScheduleSolution& sol,
                                     const Workflow& wf,
                                     const ResourcePool&,
                                     std::mt19937_64& rng)
    {
        const std::vector<JobId> original = sol.task_order;
        const int n = static_cast<int>(original.size());
        if (n <= 2) return;

        for (int tries = 0; tries < 30; ++tries) {
            int i = rand_int_local_(rng, 0, n - 1);
            int j = rand_int_local_(rng, 0, n - 1);
            if (i == j) continue;
            if (i > j) std::swap(i, j);

            std::vector<JobId> candidate = original;
            std::swap(candidate[static_cast<size_t>(i)], candidate[static_cast<size_t>(j)]);
            if (candidate == original) continue;

            const ApplyOrderResult applied = safe_apply_order_with_repair(sol, candidate, wf, rng);
            if (applied.applied && sol.task_order != original) return;
        }
    }

    std::vector<LLHFunc> build_default_qhh_llhs(const Workflow& wf)
    {
        bind_levels_once_(wf);

        std::vector<LLHFunc> llhs;
        llhs.reserve(4);
        llhs.push_back(&llh_mirror_reverse);
        llhs.push_back(&llh_three_insert);
        llhs.push_back(&llh_drift_shift);
        llhs.push_back(&llh_same_level_swap_bound);
        return llhs;
    }

    std::vector<LLHFunc> build_extended_qhh_llhs(const Workflow& wf)
    {
        bind_levels_once_(wf);

        std::vector<LLHFunc> llhs;
        llhs.reserve(8);
        llhs.push_back(&llh_mirror_reverse);
        llhs.push_back(&llh_three_insert);
        llhs.push_back(&llh_drift_shift);
        llhs.push_back(&llh_same_level_swap_bound);
        llhs.push_back(&llh_local_legal_insert_or_swap);
        llhs.push_back(&llh_critical_or_energy_task_reinsert);
        llhs.push_back(&llh_medium_block_relocate);
        llhs.push_back(&llh_random_block_reinsert);
        return llhs;
    }

    std::vector<LLHFunc> build_new4_qhh_llhs(const Workflow& wf)
    {
        (void)wf;

        std::vector<LLHFunc> llhs;
        llhs.reserve(4);
        llhs.push_back(&llh_local_legal_insert_or_swap);
        llhs.push_back(&llh_critical_or_energy_task_reinsert);
        llhs.push_back(&llh_medium_block_relocate);
        llhs.push_back(&llh_random_block_reinsert);
        return llhs;
    }

    std::vector<LLHFunc> build_random_swap_qhh_llhs(const Workflow& wf)
    {
        (void)wf;

        std::vector<LLHFunc> llhs;
        llhs.reserve(1);
        llhs.push_back(&llh_random_pair_swap_repair);
        return llhs;
    }

    std::vector<LLHFunc> build_useful4_qhh_llhs(const Workflow& wf)
    {
        bind_levels_once_(wf);

        std::vector<LLHFunc> llhs;
        llhs.reserve(4);
        llhs.push_back(&llh_mirror_reverse);
        llhs.push_back(&llh_drift_shift);
        llhs.push_back(&llh_local_legal_insert_or_swap);
        llhs.push_back(&llh_critical_or_energy_task_reinsert);
        return llhs;
    }

} // namespace qhh
