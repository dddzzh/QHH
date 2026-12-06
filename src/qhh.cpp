#include "qhh/algo/qhh.h"
#include "qhh/algo/paper_state.h"
#include "qhh/algo/qhh_llh_library.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "qhh/algo/mg_dvfs.h"
#include "qhh/algo/heft_r.h"

namespace qhh {
namespace {

struct ScoreKey {
    int c;
    double v;
};

static inline ScoreKey score_key(const SolScore& s) {
    if (s.feasible) return ScoreKey{0, s.energy};
    return ScoreKey{1, s.penalty_score};
}

static inline bool score_precedes(const SolScore& a, const SolScore& b) {
    const ScoreKey ka = score_key(a);
    const ScoreKey kb = score_key(b);
    if (ka.c != kb.c) return ka.c < kb.c;
    return ka.v < kb.v;
}

} // namespace

QHH::QHH(Env& env, std::uint64_t seed)
    : env_(env), llhs_(build_qhh_llhs()), num_actions_(static_cast<int>(llhs_.size())) {

    std::seed_seq seq{
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        0x9e3779b9u, 0x243f6a88u, 0xb7e15162u
    };
    std::vector<uint32_t> s(10);
    seq.generate(s.begin(), s.end());
    rng_init_.seed((uint64_t(s[0]) << 32) ^ s[1]);
    rng_llh_.seed((uint64_t(s[2]) << 32) ^ s[3]);
    rng_mut_.seed((uint64_t(s[4]) << 32) ^ s[5]);
    rng_misc_.seed((uint64_t(s[6]) << 32) ^ s[7]);

    Q_llh_.assign(num_states_, std::vector<double>(num_actions_, 0.0));
}

ScheduleSolution QHH::run_for_cpu(double cpu_budget_seconds) {
    if (!(cpu_budget_seconds > 0.0)) throw std::invalid_argument("CPU budget must be positive");
    const double t0 = cpu_now_sec_();
    recent_improvements_.clear();
    llh_action_visit_count_.assign(num_states_, std::vector<int>(num_actions_, 0));
    init_population_();
    evaluate_and_sort_population_();
    best_ = population_.front();

    ScheduleSolution child_sol;

    while ((cpu_now_sec_() - t0) < cpu_budget_seconds) {
        const SolScore population_before = population_.front().score;
        const SolScore best_before_score = best_.score;
        const int llh_state = state_for_(population_before);
        const int llh_action = get_llh_action_(llh_state);
        ++llh_action_visit_count_[llh_state][llh_action];
        for (size_t i = 0; i < population_.size(); ++i) {
            if (cpu_now_sec_() - t0 >= cpu_budget_seconds) break;
            child_sol = population_[i].sol;
            llhs_[static_cast<size_t>(llh_action)](child_sol, env_.wf, env_.res, rng_mut_);

            selector_.run(child_sol, env_.wf, env_.res, env_.R_con);
            if (cpu_now_sec_() - t0 < cpu_budget_seconds) {
                mg_dvfs(child_sol, env_);
            }
            const SolScore child_score = evaluate_(child_sol);
            if (accept_replace_(population_[i].score, child_score)) {
                using std::swap;
                swap(population_[i].sol, child_sol);
                population_[i].score = child_score;
            }
        }

        std::sort(population_.begin(), population_.end(),
                  [](const Individual& a, const Individual& b) { return score_precedes(a.score, b.score); });

        const SolScore& cur_best_score = population_.front().score;
        const double reward = reward_with_constraints_(best_before_score, cur_best_score);
        if (score_precedes(cur_best_score, best_.score)) best_ = population_.front();
        push_recent_improvement_(compute_improvement_(population_before, cur_best_score));
        const int next_llh_state = state_for_(cur_best_score);
        learn_llh_(llh_state, llh_action, reward, next_llh_state);
        epsilon_ = std::max(PaperSettings::minimum_epsilon, epsilon_ * PaperSettings::epsilon_decay);
    }
    std::sort(population_.begin(), population_.end(),
              [](const Individual& a, const Individual& b) { return score_precedes(a.score, b.score); });
    if (score_precedes(population_.front().score, best_.score)) {
        best_ = population_.front();
    }

    const SolScore s = evaluate_(best_.sol);
    best_.score = s;
    best_.sol.feasible_deadline = s.feasible_deadline;
    best_.sol.feasible_reliability = s.feasible_reliability;
    best_.sol.feasible = s.feasible;
    best_.sol.penalty = s.penalty_score;
    return best_.sol;
}

double QHH::cpu_now_sec_() {
    return double(std::clock()) / double(CLOCKS_PER_SEC);
}

std::vector<JobId> QHH::random_topo_order_() {
    const size_t n = env_.wf.num_jobs();
    std::vector<int> indeg(n, 0);
    for (JobId j = 0; j < static_cast<JobId>(n); ++j) {
        indeg[static_cast<size_t>(j)] = static_cast<int>(env_.wf.job(j).parents.size());
    }

    std::vector<JobId> ready;
    ready.reserve(n);
    for (JobId j = 0; j < static_cast<JobId>(n); ++j) {
        if (indeg[static_cast<size_t>(j)] == 0) ready.push_back(j);
    }

    std::vector<JobId> order;
    order.reserve(n);
    while (!ready.empty()) {
        std::uniform_int_distribution<size_t> pick(0, ready.size() - 1);
        const size_t k = pick(rng_init_);
        const JobId u = ready[k];
        ready[k] = ready.back();
        ready.pop_back();
        order.push_back(u);

        for (JobId v : env_.wf.job(u).children) {
            const size_t vi = static_cast<size_t>(v);
            indeg[vi] -= 1;
            if (indeg[vi] == 0) ready.push_back(v);
        }
    }

    if (order.size() != n) throw std::runtime_error("random_topo_order_: not a DAG or bad ids");
    return order;
}

void QHH::init_population_() {
    population_.clear();
    population_.reserve(PaperSettings::population_size + 1);

    const size_t n = env_.wf.num_jobs();

    for (size_t k = 0; k < PaperSettings::population_size; ++k) {
        ScheduleSolution sol;
        sol.resize(n);
        sol.task_order = random_topo_order_();
        selector_.run(sol, env_.wf, env_.res, env_.R_con);

        Individual ind;
        ind.sol = std::move(sol);
        ind.score = evaluate_(ind.sol);
        population_.push_back(std::move(ind));
    }

    {
        ScheduleSolution sol = HEFT_R(env_);
        Individual ind;
        ind.sol = std::move(sol);
        ind.score = evaluate_(ind.sol);
        population_.push_back(std::move(ind));
    }

    if (population_.empty()) throw std::runtime_error("QHH: population init failed");
}

void QHH::evaluate_and_sort_population_() {
    for (auto& ind : population_) {
        ind.score = evaluate_(ind.sol);
    }
    std::sort(population_.begin(), population_.end(),
              [](const Individual& a, const Individual& b) { return score_precedes(a.score, b.score); });
}

SolScore QHH::evaluate_(const ScheduleSolution& sol) const {
    SolScore s;
    const double D_g = double(env_.wf.deadline);
    const double R_req = double(env_.R_con);
    const double R_max = double(env_.wf.R_max);

    s.energy = double(sol.energy_total);
    s.makespan = double(sol.makespan);
    s.R_G = double(sol.R_G);

    const double eps = 1e-8;
    const double tol = 1e-12;

    s.feasible_deadline = (s.makespan <= D_g + tol);
    s.feasible_reliability = (s.R_G >= R_req - tol) && (s.R_G <= R_max + tol);
    s.feasible = (s.feasible_deadline && s.feasible_reliability);
    s.ddl_gap = std::max(0.0, s.makespan - D_g) / std::max(D_g, eps);
    s.rel_gap = 0.0;
    if (s.R_G < R_req - tol) {
        s.rel_gap = std::max(0.0, R_req - s.R_G) / std::max(R_req, eps);
    }

    if (s.feasible) {
        s.penalty_score = 0.0;
    } else {
        const double p = 1.0
            + std::min(1.0, std::max(0.0, s.rel_gap))
            + std::min(1.0, std::max(0.0, s.ddl_gap));
        s.penalty_score = p;
    }
    return s;
}

bool QHH::softmax_accept_(double v_child, double v_parent, double tau) {
    tau = std::max(tau, 1e-12);
    const double x = (v_child - v_parent) / tau;
    if (x > 50.0) return false;
    if (x < -50.0) return true;

    const double p = 1.0 / (1.0 + std::exp(x));
    std::uniform_real_distribution<double> U(0.0, 1.0);
    return U(rng_misc_) < p;
}

bool QHH::accept_replace_(const SolScore& parent,
                                             const SolScore& child,
                                             double tauE_ratio,
                                             double tauV_ratio,
                                             double max_worse_ratio) {
    if (score_precedes(child, parent)) return true;

    const bool fp = parent.feasible;
    const bool fc = child.feasible;
    if (fc && !fp) return true;
    if (fp && !fc) return false;

    if (fp && fc) {
        const double Ep = parent.energy;
        const double Ec = child.energy;
        if (std::isfinite(Ep) && std::isfinite(Ec) && Ec > Ep * (1.0 + max_worse_ratio)) {
            return false;
        }
        const double tauE = tauE_ratio * std::max(Ep, 1e-12);
        return softmax_accept_(Ec, Ep, tauE);
    }

    const double Vp = parent.penalty_score;
    const double Vc = child.penalty_score;
    const double tauV = tauV_ratio * std::max(Vp, 1e-12);
    return softmax_accept_(Vc, Vp, tauV);
}

double QHH::reward_with_constraints_(const SolScore& before,
                                                        const SolScore& after) const {
    const double eps = 1e-12;
    constexpr double kRewardFeasibleTransition = 3.0;
    constexpr double kRewardInfeasibleTransition = -3.0;
    constexpr double kRewardScaleFeasible = 20.0;
    constexpr double kRewardScaleInfeasible = 15.0;
    constexpr double kRewardClip = 2.0;
    constexpr double kRewardDeadZone = 1e-6;

    if (!before.feasible && after.feasible) return kRewardFeasibleTransition;
    if (before.feasible && !after.feasible) return kRewardInfeasibleTransition;

    double r = 0.0;
    if (before.feasible && after.feasible) {
        const double prev = std::max(before.energy, eps);
        const double dE = (prev - after.energy) / prev;
        r = kRewardScaleFeasible * dE;
    } else {
        const double prev = std::max(before.penalty_score, eps);
        const double dP = (prev - after.penalty_score) / prev;
        r = kRewardScaleInfeasible * dP;
    }

    if (r > kRewardClip) r = kRewardClip;
    if (r < -kRewardClip) r = -kRewardClip;
    if (std::abs(r) < kRewardDeadZone) r = 0.0;
    return r;
}

double QHH::compute_improvement_(const SolScore& best_before,
                                                   const SolScore& cur_best) const {
    const bool b = best_before.feasible;
    const bool n = cur_best.feasible;
    if (n && !b) return 1.0;
    if (b && !n) return -1.0;

    const double eps = 1e-8;
    if (b && n) {
        const double be = std::max(best_before.energy, eps);
        return (be - cur_best.energy) / be;
    }

    const double bp = std::max(best_before.penalty_score, eps);
    return (bp - cur_best.penalty_score) / bp;
}

int QHH::state_for_(const SolScore& score) const {
    const double deadline = std::max(env_.wf.deadline, 1e-12);
    const double slack = (deadline - score.makespan) / deadline;
    double sum = 0.0;
    for (double value : recent_improvements_) sum += value;
    const auto n = recent_improvements_.size();
    return paper_state(score.feasible, slack, n, n ? sum / n : 0.0, 0.020, 0.080, 3, 1e-6);
}
void QHH::push_recent_improvement_(double improvement) {
    recent_improvements_.push_back(improvement);
    constexpr std::size_t max_window = 5;
    while (recent_improvements_.size() > max_window) {
        recent_improvements_.pop_front();
    }
}

int QHH::get_llh_action_(int state) {
    state = std::min(std::max(state, 0), num_states_ - 1);

    constexpr int kMinVisitsPerStateAction = 1;
    int min_visits = std::numeric_limits<int>::max();
    for (int a = 0; a < num_actions_; ++a) {
        min_visits = std::min(min_visits, llh_action_visit_count_[static_cast<size_t>(state)][static_cast<size_t>(a)]);
    }
    if (min_visits < kMinVisitsPerStateAction) {
        std::vector<int> under_sampled;
        for (int a = 0; a < num_actions_; ++a) {
            if (llh_action_visit_count_[static_cast<size_t>(state)][static_cast<size_t>(a)] == min_visits) {
                under_sampled.push_back(a);
            }
        }
        std::uniform_int_distribution<int> pick(0, static_cast<int>(under_sampled.size()) - 1);
        return under_sampled[static_cast<size_t>(pick(rng_llh_))];
    }

    std::uniform_real_distribution<double> U(0.0, 1.0);
    if (U(rng_llh_) < epsilon_) {
        std::uniform_int_distribution<int> A(0, num_actions_ - 1);
        return A(rng_llh_);
    }

    std::vector<int> best_actions;
    best_actions.push_back(0);
    double best_q = Q_llh_[static_cast<size_t>(state)][0];
    constexpr double kTieTol = 1e-12;
    for (int a = 1; a < num_actions_; ++a) {
        const double q = Q_llh_[state][a];
        if (q > best_q + kTieTol) {
            best_q = q;
            best_actions.clear();
            best_actions.push_back(a);
        } else if (std::abs(q - best_q) <= kTieTol) {
            best_actions.push_back(a);
        }
    }

    std::uniform_int_distribution<int> pick(0, static_cast<int>(best_actions.size()) - 1);
    return best_actions[static_cast<size_t>(pick(rng_llh_))];
}

void QHH::learn_llh_(int state, int action, double reward, int next_state) {
    if (state < 0 || state >= num_states_ ||
        action < 0 || action >= num_actions_ ||
        next_state < 0 || next_state >= num_states_) {
        return;
    }

    double max_next = Q_llh_[next_state][0];
    for (int a = 1; a < num_actions_; ++a) {
        max_next = std::max(max_next, Q_llh_[next_state][a]);
    }
    const double target = reward + PaperSettings::discount * max_next;
    if (!std::isfinite(reward) || !std::isfinite(target)) {
        std::cerr << "[WARN] skip LLH Q update because reward/target is not finite: reward="
                  << reward << " target=" << target << "\n";
        return;
    }
    Q_llh_[state][action] = Q_llh_[state][action] + PaperSettings::learning_rate * (target - Q_llh_[state][action]);
    if (!std::isfinite(Q_llh_[state][action])) {
        std::cerr << "[WARN] reset non-finite LLH Q value at state=" << state
                  << " action=" << action << "\n";
        Q_llh_[state][action] = 0.0;
    }
}

} // namespace qhh
