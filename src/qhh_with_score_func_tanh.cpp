#include "qhh/algo/qhh_with_score_func_tanh.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

#include "qhh/algo/dvfs_refine_local_search.h"
#include "qhh/algo/heft_r.h"

namespace qhh {
namespace {

struct LexKeyFuncQ {
    int c;
    double v;
};

static inline LexKeyFuncQ lex_key_funcq(const SolScore& s) {
    if (s.feasible) return LexKeyFuncQ{0, s.energy};
    return LexKeyFuncQ{1, s.penalty_score};
}

static inline bool lex_less_funcq(const SolScore& a, const SolScore& b) {
    const LexKeyFuncQ ka = lex_key_funcq(a);
    const LexKeyFuncQ kb = lex_key_funcq(b);
    if (ka.c != kb.c) return ka.c < kb.c;
    return ka.v < kb.v;
}

static void print_score_detail_funcq(const char* prefix, const SolScore& s) {
    std::clog << prefix
              << (s.feasible ? " [FEASIBLE] " : " [INFEASIBLE]")
              << " Energy: " << std::fixed << std::setprecision(4) << s.energy
              << " | Penalty: " << std::setprecision(6) << s.penalty_score
              << " | MS: " << std::setprecision(2) << s.makespan
              << " | Rel: " << std::setprecision(5) << s.R_G
              << std::endl;
}

} // namespace

QHHWithScoreFuncQTable::QHHWithScoreFuncQTable(Env& env,
                                               std::vector<LLHFunc> llhs,
                                               size_t population_size,
                                               uint64_t seed,
                                               double alpha,
                                               double gamma,
                                               double epsilon,
                                               double eps_decay,
                                               double eps_min,
                                               int num_states,
                                               bool use_local_search,
                                               double alpha_scale,
                                               bool enable_dvfs_refine,
                                               double func_alpha,
                                               double func_gamma,
                                               double func_epsilon,
                                               double func_eps_decay,
                                               double func_eps_min,
                                               int func_num_states,
                                               ScoreCoeffFunction default_func,
                                               double selector_k,
                                               double selector_u0,
                                               double selector_urgency_alpha,
                                               bool random_llh_actions)
    : env_(env),
      llhs_(std::move(llhs)),
      pop_size_(population_size),
      seed_(seed),
      alpha_(alpha),
      gamma_(gamma),
      epsilon_(epsilon),
      eps_decay_(eps_decay),
      eps_min_(eps_min),
      use_local_search_(use_local_search),
      enable_dvfs_refine_(enable_dvfs_refine),
      alpha_scale_(alpha_scale),
      random_llh_actions_(random_llh_actions),
      legacy_num_states_(num_states),
      num_states_(num_states),
      num_actions_(static_cast<int>(llhs_.size())),
      selector_(selector_k, selector_u0, alpha_scale, selector_urgency_alpha),
      selected_score_function_(default_func) {
    (void)func_alpha;
    (void)func_gamma;
    (void)func_epsilon;
    (void)func_eps_decay;
    (void)func_eps_min;
    (void)func_num_states;

    if (num_actions_ <= 0) throw std::runtime_error("QHHWithScoreFuncQTable: llhs is empty");
    if (num_states_ <= 0) throw std::runtime_error("QHHWithScoreFuncQTable: num_states invalid");
    if (num_states_ <= 0) throw std::runtime_error("QHHWithScoreFuncQTable: num_states invalid");

    std::seed_seq seq{
        static_cast<uint32_t>(seed_),
        static_cast<uint32_t>(seed_ >> 32),
        0x9e3779b9u, 0x243f6a88u, 0xb7e15162u
    };
    std::vector<uint32_t> s(10);
    seq.generate(s.begin(), s.end());
    rng_init_.seed((uint64_t(s[0]) << 32) ^ s[1]);
    rng_llh_.seed((uint64_t(s[2]) << 32) ^ s[3]);
    rng_mut_.seed((uint64_t(s[4]) << 32) ^ s[5]);
    rng_misc_.seed((uint64_t(s[6]) << 32) ^ s[7]);

    Q_llh_.assign(num_states_, std::vector<double>(num_actions_, 0.0));
    llh_action_visit_count_.assign(num_states_, std::vector<int>(num_actions_, 0));
    reset_qlshh_stats_();
    selector_.set_alpha_scale(alpha_scale_);
    dvfs_refine_cfg_.enable_multigap = true;
    dvfs_refine_cfg_.allow_server_change = true;
    dvfs_refine_cfg_.rel_eps = 1e-12;
}

ScoreCoeffFunction QHHWithScoreFuncQTable::function_from_action_(int action) {
    switch (action) {
        case 0: return ScoreCoeffFunction::Sigmoid;
        case 1: return ScoreCoeffFunction::Arctan;
        case 2: return ScoreCoeffFunction::Tanh;
        case 3: return ScoreCoeffFunction::Softsign;
        case 4: return ScoreCoeffFunction::ISRU;
        default: return ScoreCoeffFunction::Tanh;
    }
}

void QHHWithScoreFuncQTable::set_llh_state_mode(LlhStateMode mode) {
    llh_state_mode_ = mode;
    if (llh_state_mode_ == LlhStateMode::QlshhPopulationBeta) {
        num_states_ = 4;
        Q_llh_.assign(num_states_, std::vector<double>(num_actions_, 0.0));
        llh_action_visit_count_.assign(num_states_, std::vector<int>(num_actions_, 0));
        reset_qlshh_stats_();
    } else {
        num_states_ = legacy_num_states_;
        Q_llh_.assign(num_states_, std::vector<double>(num_actions_, 0.0));
        llh_action_visit_count_.assign(num_states_, std::vector<int>(num_actions_, 0));
    }
}

void QHHWithScoreFuncQTable::set_qlshh_population_beta_mode_enabled(bool enabled) {
    if (enabled) {
        set_llh_state_mode(LlhStateMode::QlshhPopulationBeta);
        set_llh_reward_mode(LlhRewardMode::QlshhConstrainedGlobalBest);
    } else {
        set_llh_state_mode(LlhStateMode::LegacyBestScore);
        set_llh_reward_mode(LlhRewardMode::DenseBestSoFar);
    }
}

ScheduleSolution QHHWithScoreFuncQTable::run_for_cpu(double cpu_budget_seconds,
                                                     double* cpu_used_out,
                                                     bool include_initialization_in_budget) {
    if (!(cpu_budget_seconds > 0.0)) {
        throw std::runtime_error("QHHWithScoreFuncQTable: cpu_budget_seconds invalid");
    }

    const double total_start = cpu_now_sec_();
    DvfsRefineLSConfig fast_ls_cfg = dvfs_refine_cfg_;
    score_debug_trace_.clear();
    llh_debug_trace_.clear();
    recent_improvements_.clear();
    llh_action_visit_count_.assign(num_states_, std::vector<int>(num_actions_, 0));
    reset_qlshh_stats_();
    last_best_update_round_ = 0;
    last_total_rounds_ = 0;

    init_population_();
    evaluate_and_sort_population_();
    best_ = population_.front();

    const double t0 = include_initialization_in_budget ? total_start : cpu_now_sec_();

    ScheduleSolution child_sol;
    SolScore child_score;
    int round_cnt = 0;

    while ((cpu_now_sec_() - t0) < cpu_budget_seconds) {
        ++round_cnt;
        const bool use_qlshh_population_beta =
            llh_state_mode_ == LlhStateMode::QlshhPopulationBeta;
        const SolScore best_before_score =
            use_qlshh_population_beta ? population_.front().score : best_.score;
        const QlshhPopulationStateInfo old_qlshh_state =
            use_qlshh_population_beta ? compute_qlshh_population_beta_state_() : QlshhPopulationStateInfo{};
        const LlhStateContext state_ctx =
            use_qlshh_population_beta ? LlhStateContext{} : compute_llh_state_context_(best_before_score);
        const int llh_state = use_qlshh_population_beta ? old_qlshh_state.state : state_ctx.state;
        const int llh_action = get_llh_action_(llh_state);
        if (!random_llh_actions_ &&
            llh_state >= 0 && llh_state < num_states_ &&
            llh_action >= 0 && llh_action < num_actions_) {
            ++llh_action_visit_count_[static_cast<size_t>(llh_state)][static_cast<size_t>(llh_action)];
        }
        SolScore round_best_after_selector = best_before_score;
        SolScore round_best_after_refine = best_before_score;

        for (size_t i = 0; i < population_.size(); ++i) {
            if (include_initialization_in_budget && cpu_now_sec_() - t0 >= cpu_budget_seconds) break;
            child_sol = population_[i].sol;
            llhs_[static_cast<size_t>(llh_action)](child_sol, env_.wf, env_.res, rng_mut_);

            selector_.run(child_sol, env_.wf, env_.res, env_.R_con, selected_score_function_);
            append_score_debug_trace_();
            child_score = evaluate_(child_sol);
            if (lex_less_funcq(child_score, round_best_after_selector)) {
                round_best_after_selector = child_score;
            }

#ifndef QHH_ABLATION_NO_REFINE
            if (enable_dvfs_refine_ && (!include_initialization_in_budget || cpu_now_sec_() - t0 < cpu_budget_seconds)) {
                dvfs_refine_local_search(child_sol, env_, fast_ls_cfg);
                child_score = evaluate_(child_sol);
            }
#endif
            if (lex_less_funcq(child_score, round_best_after_refine)) {
                round_best_after_refine = child_score;
            }

            if (accept_replace_(population_[i].score, child_score)) {
                using std::swap;
                swap(population_[i].sol, child_sol);
                population_[i].score = child_score;
            }
        }

        std::sort(population_.begin(), population_.end(),
                  [](const Individual& a, const Individual& b) { return lex_less_funcq(a.score, b.score); });

        const SolScore& cur_best_score = population_.front().score;
        const SolScore& trace_score = cur_best_score;
        const double reward =
            (llh_reward_mode_ == LlhRewardMode::QlshhConstrainedGlobalBest)
                ? compute_qlshh_constrained_global_best_reward_(best_before_score, cur_best_score)
                : reward_with_constraints_(best_before_score, cur_best_score);

        if (lex_less_funcq(cur_best_score, best_.score)) {
            best_ = population_.front();
            last_best_update_round_ = round_cnt;
        }

        const double improvement = compute_improvement_(best_before_score, trace_score);
        push_recent_improvement_(improvement);
        const QlshhPopulationStateInfo next_qlshh_state =
            use_qlshh_population_beta ? compute_qlshh_population_beta_state_() : QlshhPopulationStateInfo{};
        const LlhStateContext next_state_ctx =
            use_qlshh_population_beta ? LlhStateContext{} : compute_llh_state_context_(best_.score);
        const int next_llh_state =
            use_qlshh_population_beta ? next_qlshh_state.state : next_state_ctx.state;

        learn_llh_(llh_state, llh_action, reward, next_llh_state);
        if (use_qlshh_population_beta && !random_llh_actions_) {
            record_qlshh_q_update_stats_(llh_state, llh_action, reward);
        }
        if (score_debug_trace_enabled_ || llh_debug_trace_enabled_) {
            LlHDebugTrace tr;
            tr.round = round_cnt;
            tr.llh_state = llh_state;
            tr.llh_action = llh_action;
            tr.reward = reward;
            tr.epsilon = epsilon_;
            tr.best_before = best_before_score;
            tr.best_after_selector = round_best_after_selector;
            tr.best_after_refine = round_best_after_refine;
            tr.cur_best = trace_score;
            tr.improvement = improvement;
            tr.next_llh_state = next_llh_state;
            tr.zone = state_ctx.zone;
            tr.trend = state_ctx.trend;
            tr.state = llh_state;
            tr.avg_imp = state_ctx.avg_imp;
            tr.recent_positive_count = state_ctx.recent_positive_count;
            tr.recent_window_size = state_ctx.recent_window_size;
            tr.next_zone = next_state_ctx.zone;
            tr.next_trend = next_state_ctx.trend;
            tr.next_avg_imp = next_state_ctx.avg_imp;
            tr.next_recent_positive_count = next_state_ctx.recent_positive_count;
            tr.next_recent_window_size = next_state_ctx.recent_window_size;
            tr.old_beta = old_qlshh_state.beta;
            tr.new_beta = next_qlshh_state.beta;
            tr.old_best_objective = scalarize_population_score_(best_before_score);
            tr.new_best_objective = scalarize_population_score_(cur_best_score);
            tr.V_t = state_ctx.violation_metric;
            tr.rho_D = state_ctx.slack_ratio;
            tr.stagnant = state_ctx.stagnating;
            llh_debug_trace_.push_back(tr);
        }

        std::string func_name = "N/A";
        const auto& trace = selector_.last_trace();
        if (!trace.empty()) {
            func_name = SelectServerWithScoreQTable::action_name(trace.back().action);
        }

        std::clog << ">>> [QHH+FuncQ RunCPU] Round " << round_cnt
                  << " | LLH: " << llh_action
                  << " | State: " << llh_state << "->" << next_llh_state
                  << " | Zone/Trend: " << state_ctx.zone << "/" << state_ctx.trend;
        if (use_qlshh_population_beta) {
            std::clog << " | Beta: " << std::fixed << std::setprecision(4)
                      << old_qlshh_state.beta << "->" << next_qlshh_state.beta;
        }
        std::clog
                  << " | Func: " << func_name
                  << " | Reward: " << std::fixed << std::setprecision(2) << reward
                  << " | AvgImp: " << std::setprecision(6) << state_ctx.avg_imp
                  << " | RecentPos: " << state_ctx.recent_positive_count
                  << " | EpsLLH: " << std::setprecision(3) << epsilon_ << "\n";
        print_score_detail_funcq("    Last Best: ", best_before_score);
        print_score_detail_funcq("    Curr Best: ", best_.score);
        std::clog << "------------------------------------------------------------" << std::endl;

        epsilon_ = std::max(eps_min_, epsilon_ * eps_decay_);
    }

    last_total_rounds_ = round_cnt;
    if (cpu_used_out) *cpu_used_out = (cpu_now_sec_() - t0);

//     for (size_t i = 0; i < population_.size(); ++i) {
// #ifndef QHH_ABLATION_NO_REFINE
//         if (enable_dvfs_refine_) {
//             ScheduleSolution candidate_sol = population_[i].sol;
//             dvfs_refine_local_search(candidate_sol, env_, fast_ls_cfg);
//             SolScore candidate_score = evaluate_(candidate_sol);
//
//             if (lex_less_funcq(candidate_score, population_[i].score)) {
//                 population_[i].sol = std::move(candidate_sol);
//                 population_[i].score = candidate_score;
//             }
//         }
// #endif
//     }

    std::sort(population_.begin(), population_.end(),
              [](const Individual& a, const Individual& b) { return lex_less_funcq(a.score, b.score); });
    if (lex_less_funcq(population_.front().score, best_.score)) {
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

QHHWithScoreFuncQTable::QHHConvergenceResult QHHWithScoreFuncQTable::run_until_convergence(double* cpu_used_out) {
    QHHConvergenceResult out;
    out.best = run_for_cpu(1.0, &out.cpu_converge_sec);
    out.rounds = 0;
    out.evals_total = 0;
    if (cpu_used_out) *cpu_used_out = out.cpu_converge_sec;
    return out;
}

double QHHWithScoreFuncQTable::cpu_now_sec_() {
    return double(std::clock()) / double(CLOCKS_PER_SEC);
}

std::vector<JobId> QHHWithScoreFuncQTable::random_topo_order_() {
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

void QHHWithScoreFuncQTable::append_score_debug_trace_() {
    if (!score_debug_trace_enabled_) return;
    const auto& trace = selector_.last_trace();
    score_debug_trace_.insert(score_debug_trace_.end(), trace.begin(), trace.end());
}

void QHHWithScoreFuncQTable::init_population_() {
    population_.clear();
    population_.reserve(pop_size_);

    const size_t n = env_.wf.num_jobs();
    const size_t reserve_elite = 0;
    const size_t num_rand = (pop_size_ > reserve_elite) ? (pop_size_ - reserve_elite) : 0;

    for (size_t k = 0; k < num_rand; ++k) {
        ScheduleSolution sol;
        sol.resize(n);
        sol.task_order = random_topo_order_();
        selector_.run(sol, env_.wf, env_.res, env_.R_con, selected_score_function_);
        append_score_debug_trace_();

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

    if (population_.empty()) throw std::runtime_error("QHHWithScoreFuncQTable: population init failed");
}

void QHHWithScoreFuncQTable::evaluate_and_sort_population_() {
    for (auto& ind : population_) {
        ind.score = evaluate_(ind.sol);
    }
    std::sort(population_.begin(), population_.end(),
              [](const Individual& a, const Individual& b) { return lex_less_funcq(a.score, b.score); });
}

SolScore QHHWithScoreFuncQTable::evaluate_(const ScheduleSolution& sol) const {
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

bool QHHWithScoreFuncQTable::softmax_accept_(double v_child, double v_parent, double tau) {
    tau = std::max(tau, 1e-12);
    const double x = (v_child - v_parent) / tau;
    if (x > 50.0) return false;
    if (x < -50.0) return true;

    const double p = 1.0 / (1.0 + std::exp(x));
    std::uniform_real_distribution<double> U(0.0, 1.0);
    return U(rng_misc_) < p;
}

bool QHHWithScoreFuncQTable::accept_replace_(const SolScore& parent,
                                             const SolScore& child,
                                             double tauE_ratio,
                                             double tauV_ratio,
                                             double max_worse_ratio) {
    if (lex_less_funcq(child, parent)) return true;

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

double QHHWithScoreFuncQTable::reward_with_constraints_(const SolScore& before,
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

double QHHWithScoreFuncQTable::compute_qlshh_constrained_global_best_reward_(
    const SolScore& old_best_score,
    const SolScore& new_best_score) const {
    constexpr double kRewardPositive = 1.0;
    constexpr double kRewardNoImprove = 0.0;
    constexpr double kRewardOneConstraintInfeasible = -1.0;
    constexpr double kRewardBothConstraintsInfeasible = -2.0;

    const bool deadline_ok = new_best_score.feasible_deadline;
    const bool reliability_ok = new_best_score.feasible_reliability;
    if (!deadline_ok && !reliability_ok) return kRewardBothConstraintsInfeasible;
    if (!deadline_ok || !reliability_ok || !new_best_score.feasible) {
        return kRewardOneConstraintInfeasible;
    }

    const LexKeyFuncQ old_key = lex_key_funcq(old_best_score);
    const LexKeyFuncQ new_key = lex_key_funcq(new_best_score);
    if (new_key.c < old_key.c) return kRewardPositive;
    if (new_key.c > old_key.c) return kRewardNoImprove;

    const double eps = 1e-9 * std::max(1.0, std::abs(old_key.v));
    if (new_key.v < old_key.v - eps) return kRewardPositive;
    return kRewardNoImprove;
}

double QHHWithScoreFuncQTable::compute_improvement_(const SolScore& best_before,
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

double QHHWithScoreFuncQTable::scalarize_population_score_(const SolScore& s) const {
    if (s.feasible) return s.energy;
    return 1e6 + 1e3 * s.penalty_score + s.energy;
}

QHHWithScoreFuncQTable::LlhStateContext QHHWithScoreFuncQTable::compute_llh_state_context_(
    const SolScore& ref_score) const {
    LlhStateContext ctx;

    double recent_sum = 0.0;
    int recent_positive_count = 0;
    for (double v : recent_improvements_) {
        recent_sum += v;
        if (v > 1e-8) ++recent_positive_count;
    }
    const int recent_window_size = static_cast<int>(recent_improvements_.size());
    const double avg_recent = recent_window_size > 0
        ? recent_sum / static_cast<double>(recent_window_size)
        : 0.0;

    ctx.avg_imp = avg_recent;
    ctx.recent_positive_count = recent_positive_count;
    ctx.recent_window_size = recent_window_size;

    if (!ref_score.feasible) {
        const double violation = std::max(ref_score.penalty_score - 1.0,
                                          ref_score.ddl_gap + ref_score.rel_gap);
        ctx.violation_metric = violation;
        int state = 2;
        if (violation > llh_state_disc_cfg_.violation_severe_threshold) state = 0;
        else if (violation > llh_state_disc_cfg_.violation_slight_threshold) state = 1;

        ctx.zone = state;
        ctx.trend = 2;
        ctx.state = std::min(std::max(state, 0), num_states_ - 1);
        return ctx;
    }

    const double D = std::max(env_.wf.deadline, 1e-12);
    const double slack_ratio = (D - ref_score.makespan) / D;
    ctx.slack_ratio = slack_ratio;

    int slack_bucket = 2;
    if (slack_ratio < llh_state_disc_cfg_.slack_tight_threshold) slack_bucket = 0;
    else if (slack_ratio < llh_state_disc_cfg_.slack_medium_threshold) slack_bucket = 1;

    const bool stagnating =
        recent_window_size >= static_cast<int>(llh_state_disc_cfg_.min_history_records) &&
        (recent_positive_count == 0 ||
         std::abs(avg_recent) <= llh_state_disc_cfg_.stagnation_tolerance);
    ctx.stagnating = stagnating;
    int state = (stagnating ? 6 : 3) + slack_bucket;
    state = std::min(std::max(state, 0), num_states_ - 1);

    ctx.zone = slack_bucket;
    ctx.trend = stagnating ? 1 : 0;
    ctx.state = state;
    return ctx;
}

QHHWithScoreFuncQTable::QlshhPopulationStateInfo
QHHWithScoreFuncQTable::compute_qlshh_population_beta_state_() const {
    QlshhPopulationStateInfo info;
    if (population_.empty()) return info;

    double best_objective = std::numeric_limits<double>::infinity();
    double worst_objective = -std::numeric_limits<double>::infinity();
    double objective_sum = 0.0;
    size_t valid_count = 0;

    for (const auto& ind : population_) {
        const double objective = scalarize_population_score_(ind.score);
        if (!std::isfinite(objective)) continue;
        best_objective = std::min(best_objective, objective);
        worst_objective = std::max(worst_objective, objective);
        objective_sum += objective;
        ++valid_count;
    }

    if (valid_count == 0) return info;

    info.best_objective = best_objective;
    info.worst_objective = worst_objective;
    info.mean_objective = objective_sum / static_cast<double>(valid_count);

    constexpr double kRangeEps = 1e-12;
    const double range = worst_objective - best_objective;
    if (!(range > kRangeEps)) {
        info.beta = 0.0;
        info.state = 0;
        return info;
    }

    double beta = (info.mean_objective - best_objective) / range;
    if (!std::isfinite(beta)) beta = 0.0;
    beta = std::min(1.0, std::max(0.0, beta));
    info.beta = beta;

    // QLSHH population beta states:
    // state 0: beta in [0, 0.25), population is concentrated near the best objective.
    // state 1: beta in [0.25, 0.5), still concentrated but with useful diversity.
    // state 2: beta in [0.5, 0.75), dispersed population with visible quality gaps.
    // state 3: beta >= 0.75, very dispersed population or large quality gaps.
    if (beta < 0.25) info.state = 0;
    else if (beta < 0.5) info.state = 1;
    else if (beta < 0.75) info.state = 2;
    else info.state = 3;

    info.state = std::min(std::max(info.state, 0), 3);
    return info;
}

void QHHWithScoreFuncQTable::push_recent_improvement_(double improvement) {
    recent_improvements_.push_back(improvement);
    const size_t max_window = std::max<size_t>(1, llh_state_disc_cfg_.history_length);
    while (recent_improvements_.size() > max_window) {
        recent_improvements_.pop_front();
    }
}

int QHHWithScoreFuncQTable::get_llh_action_(int state) {
    if (random_llh_actions_) {
        std::uniform_int_distribution<int> A(0, num_actions_ - 1);
        return A(rng_llh_);
    }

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

void QHHWithScoreFuncQTable::learn_llh_(int state, int action, double reward, int next_state) {
    if (random_llh_actions_) {
        return;
    }

    if (state < 0 || state >= num_states_ ||
        action < 0 || action >= num_actions_ ||
        next_state < 0 || next_state >= num_states_) {
        return;
    }

    double max_next = Q_llh_[next_state][0];
    for (int a = 1; a < num_actions_; ++a) {
        max_next = std::max(max_next, Q_llh_[next_state][a]);
    }
    const double target = reward + gamma_ * max_next;
    if (!std::isfinite(reward) || !std::isfinite(target)) {
        std::cerr << "[WARN] skip LLH Q update because reward/target is not finite: reward="
                  << reward << " target=" << target << "\n";
        return;
    }
    Q_llh_[state][action] = Q_llh_[state][action] + alpha_ * (target - Q_llh_[state][action]);
    if (!std::isfinite(Q_llh_[state][action])) {
        std::cerr << "[WARN] reset non-finite LLH Q value at state=" << state
                  << " action=" << action << "\n";
        Q_llh_[state][action] = 0.0;
    }
}

void QHHWithScoreFuncQTable::reset_qlshh_stats_() {
    qlshh_state_visit_count_.assign(4, 0);
    qlshh_state_action_count_.assign(4, std::vector<size_t>(static_cast<size_t>(num_actions_), 0));
    qlshh_state_action_reward_sum_.assign(4, std::vector<double>(static_cast<size_t>(num_actions_), 0.0));
    qlshh_action_total_count_.assign(static_cast<size_t>(num_actions_), 0);
    qlshh_action_reward_sum_.assign(static_cast<size_t>(num_actions_), 0.0);
}

void QHHWithScoreFuncQTable::record_qlshh_q_update_stats_(int state, int action, double reward) {
    if (state < 0 || state >= 4 || action < 0 || action >= num_actions_) return;
    const size_t s = static_cast<size_t>(state);
    const size_t a = static_cast<size_t>(action);
    ++qlshh_state_visit_count_[s];
    ++qlshh_state_action_count_[s][a];
    qlshh_state_action_reward_sum_[s][a] += reward;
    ++qlshh_action_total_count_[a];
    qlshh_action_reward_sum_[a] += reward;
}

} // namespace qhh
