#pragma once

#include <cstdint>
#include <deque>
#include <random>
#include <vector>

#include "dvfs_refine_local_search.h"
#include "select_server_with_score_tanh.h"
#include "../env/env.h"
#include "../utils/common_types.h"

namespace qhh {

class QHHWithScoreFuncQTable {
public:
    enum class LlhStateMode {
        LegacyBestScore,
        QlshhPopulationBeta
    };

    enum class LlhRewardMode {
        DenseBestSoFar,
        QlshhConstrainedGlobalBest
    };

    struct LlHDebugTrace {
        int round = 0;
        int llh_state = 0;
        int llh_action = 0;
        double reward = 0.0;
        double epsilon = 0.0;
        SolScore best_before;
        SolScore best_after_selector;
        SolScore best_after_refine;
        SolScore cur_best;
        double improvement = 0.0;
        int next_llh_state = 0;
        int zone = 0;
        int trend = 0;
        int state = 0;
        double avg_imp = 0.0;
        int recent_positive_count = 0;
        int recent_window_size = 0;
        int next_zone = 0;
        int next_trend = 0;
        double next_avg_imp = 0.0;
        int next_recent_positive_count = 0;
        int next_recent_window_size = 0;
        double old_beta = 0.0;
        double new_beta = 0.0;
        double old_best_objective = 0.0;
        double new_best_objective = 0.0;
        double V_t = 0.0;
        double rho_D = 0.0;
        bool stagnant = false;
    };

    struct LlhStateDiscretizationConfig {
        double violation_slight_threshold = 0.005;
        double violation_severe_threshold = 0.050;
        double slack_tight_threshold = 0.020;
        double slack_medium_threshold = 0.080;
        size_t history_length = 5;
        size_t min_history_records = 3;
        double stagnation_tolerance = 1e-6;
    };

    QHHWithScoreFuncQTable(Env& env,
                           std::vector<LLHFunc> llhs,
                           size_t population_size = 10,
                           uint64_t seed = 123,
                           double alpha = 0.1,
                           double gamma = 0.5,
                           double epsilon = 0.8,
                           double eps_decay = 0.995,
                           double eps_min = 0.05,
                           int num_states = 9,
                           bool use_local_search = false,
                           double alpha_scale = 1.0,
                           bool enable_dvfs_refine = true,
                           double func_alpha = 0.1,
                           double func_gamma = 0.5,
                           double func_epsilon = 0.3,
                           double func_eps_decay = 0.995,
                           double func_eps_min = 0.05,
                           int func_num_states = 5,
                           ScoreCoeffFunction default_func = ScoreCoeffFunction::Tanh,
                           double selector_k = 12.0,
                           double selector_u0 = 0.5,
                           double selector_urgency_alpha = 1.0,
                           bool random_llh_actions = false);

    ScheduleSolution run_for_cpu(double cpu_budget_seconds,
                                 double* cpu_used_out = nullptr,
                                 bool include_initialization_in_budget = false);

    struct QHHConvergenceResult {
        ScheduleSolution best;
        double cpu_converge_sec = 0.0;
        size_t evals_total = 0;
        size_t rounds = 0;
    };

    QHHConvergenceResult run_until_convergence(double* cpu_used_out = nullptr);

    const std::vector<std::vector<double>>& llh_q_table() const { return Q_llh_; }
    const std::vector<std::vector<double>>& score_func_q_table() const {
        static const std::vector<std::vector<double>> empty;
        return empty;
    }
    const std::vector<SelectScoreFunctionTrace>& score_debug_trace() const { return score_debug_trace_; }
    const std::vector<LlHDebugTrace>& llh_debug_trace() const { return llh_debug_trace_; }
    void set_score_debug_trace_enabled(bool enabled) { score_debug_trace_enabled_ = enabled; }
    void set_llh_debug_trace_enabled(bool enabled) { llh_debug_trace_enabled_ = enabled; }
    void set_fixed_score_action(int action) { selected_score_function_ = function_from_action_(action); }
    void set_selector_fixed_weights(bool enabled, double wT = 0.5, double wE = 0.5) {
        selector_.set_fixed_weights(enabled, wT, wE);
    }
    void set_dvfs_refine_config(const DvfsRefineLSConfig& cfg) { dvfs_refine_cfg_ = cfg; }
    void set_llh_state_discretization_config(const LlhStateDiscretizationConfig& cfg) {
        llh_state_disc_cfg_ = cfg;
        if (llh_state_disc_cfg_.history_length == 0) llh_state_disc_cfg_.history_length = 1;
        if (llh_state_disc_cfg_.min_history_records == 0) llh_state_disc_cfg_.min_history_records = 1;
    }
    void set_llh_state_mode(LlhStateMode mode);
    void set_llh_reward_mode(LlhRewardMode mode) { llh_reward_mode_ = mode; }
    void set_qlshh_population_beta_mode_enabled(bool enabled);
    bool random_llh_actions() const { return random_llh_actions_; }
    const std::vector<size_t>& qlshh_state_visit_count() const { return qlshh_state_visit_count_; }
    const std::vector<std::vector<size_t>>& qlshh_state_action_count() const { return qlshh_state_action_count_; }
    const std::vector<std::vector<double>>& qlshh_state_action_reward_sum() const { return qlshh_state_action_reward_sum_; }
    const std::vector<size_t>& qlshh_action_total_count() const { return qlshh_action_total_count_; }
    const std::vector<double>& qlshh_action_reward_sum() const { return qlshh_action_reward_sum_; }
    int last_best_update_round() const { return last_best_update_round_; }
    int last_total_rounds() const { return last_total_rounds_; }

private:
    static double cpu_now_sec_();

    struct LlhStateContext {
        int zone = 0;
        int trend = 1;
        int state = 1;
        double avg_imp = 0.0;
        int recent_positive_count = 0;
        int recent_window_size = 0;
        double violation_metric = 0.0;
        double slack_ratio = 0.0;
        bool stagnating = false;
    };

    struct QlshhPopulationStateInfo {
        int state = 0;
        double beta = 0.0;
        double best_objective = 0.0;
        double worst_objective = 0.0;
        double mean_objective = 0.0;
    };

    std::vector<JobId> random_topo_order_();
    void init_population_();
    void evaluate_and_sort_population_();
    SolScore evaluate_(const ScheduleSolution& sol) const;

    bool softmax_accept_(double v_child, double v_parent, double tau);
    bool accept_replace_(const SolScore& parent, const SolScore& child,
                         double tauE_ratio = 0.005,
                         double tauV_ratio = 0.10,
                         double max_worse_ratio = 0.10);

    double reward_with_constraints_(const SolScore& best_before,
                                    const SolScore& cur_best) const;
    double compute_qlshh_constrained_global_best_reward_(const SolScore& old_best_score,
                                                         const SolScore& new_best_score) const;

    double compute_improvement_(const SolScore& best_before,
                                const SolScore& cur_best) const;

    LlhStateContext compute_llh_state_context_(const SolScore& ref_score) const;
    QlshhPopulationStateInfo compute_qlshh_population_beta_state_() const;
    double scalarize_population_score_(const SolScore& s) const;
    void push_recent_improvement_(double improvement);
    int get_llh_action_(int state);
    void learn_llh_(int state, int action, double reward, int next_state);
    void reset_qlshh_stats_();
    void record_qlshh_q_update_stats_(int state, int action, double reward);
    void append_score_debug_trace_();
    static ScoreCoeffFunction function_from_action_(int action);

private:
    Env& env_;
    std::vector<LLHFunc> llhs_;
    size_t pop_size_;
    uint64_t seed_;

    double alpha_;
    double gamma_;
    double epsilon_;
    double eps_decay_;
    double eps_min_;

    bool use_local_search_;
    bool enable_dvfs_refine_ = true;
    DvfsRefineLSConfig dvfs_refine_cfg_;
    LlhStateDiscretizationConfig llh_state_disc_cfg_;
    double alpha_scale_ = 1.0;
    bool random_llh_actions_ = false;
    LlhStateMode llh_state_mode_ = LlhStateMode::LegacyBestScore;
    LlhRewardMode llh_reward_mode_ = LlhRewardMode::DenseBestSoFar;
    int legacy_num_states_ = 9;
    int num_states_;
    int num_actions_;

    std::vector<std::vector<double>> Q_llh_;
    std::vector<std::vector<int>> llh_action_visit_count_;

    SelectServerWithScoreQTable selector_;
    ScoreCoeffFunction selected_score_function_ = ScoreCoeffFunction::Tanh;
    bool score_debug_trace_enabled_ = false;
    bool llh_debug_trace_enabled_ = false;
    std::vector<SelectScoreFunctionTrace> score_debug_trace_;
    std::vector<LlHDebugTrace> llh_debug_trace_;
    std::deque<double> recent_improvements_;
    std::vector<size_t> qlshh_state_visit_count_;
    std::vector<std::vector<size_t>> qlshh_state_action_count_;
    std::vector<std::vector<double>> qlshh_state_action_reward_sum_;
    std::vector<size_t> qlshh_action_total_count_;
    std::vector<double> qlshh_action_reward_sum_;

    std::mt19937_64 rng_init_;
    std::mt19937_64 rng_llh_;
    std::mt19937_64 rng_mut_;
    std::mt19937_64 rng_misc_;

    std::vector<Individual> population_;
    Individual best_;
    int last_best_update_round_ = 0;
    int last_total_rounds_ = 0;
};

} // namespace qhh
