#pragma once
#include <cstdint>
#include <deque>
#include <random>
#include <vector>
#include "uasa.h"
#include "../env/env.h"
#include "../utils/common_types.h"
#include "../run/paper_settings.h"

namespace qhh {
class QHH {
public:
    QHH(Env& env, std::uint64_t seed);
    ScheduleSolution run_for_cpu(double cpu_budget_seconds);

private:
    static double cpu_now_sec_();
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
    double compute_improvement_(const SolScore& best_before,
                                const SolScore& cur_best) const;

    int state_for_(const SolScore& score) const;
    void push_recent_improvement_(double improvement);
    int get_llh_action_(int state);
    void learn_llh_(int state, int action, double reward, int next_state);

    Env& env_;
    std::vector<LLHFunc> llhs_;
    static constexpr int num_states_ = 7;
    int num_actions_;
    double epsilon_ = PaperSettings::initial_epsilon;
    std::vector<std::vector<double>> Q_llh_;
    std::vector<std::vector<int>> llh_action_visit_count_;
    UASA selector_;
    std::deque<double> recent_improvements_;
    std::mt19937_64 rng_init_, rng_llh_, rng_mut_, rng_misc_;
    std::vector<Individual> population_;
    Individual best_;
};
} // namespace qhh
