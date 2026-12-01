#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../model/resource.h"
#include "../model/solution.h"
#include "../model/workflow.h"
#include "../sim/idle_insertion.h"

namespace qhh {

enum class ScoreCoeffFunction {
    Sigmoid = 0,
    Arctan = 1,
    Tanh = 2,
    Softsign = 3,
    ISRU = 4
};

struct ScoreFunctionSelectState {
    JobId jid = -1;
    double d_i = 0.0;
    double r_u = 0.0;
    double d_eff = 0.0;
    double t_now = 0.0;
    double s_loc = 0.0;
    double s_glob = 0.0;
    double s_eff = 0.0;
    double u = 0.0;
    int urgency_state = 0;
};

struct SelectScoreFunctionTrace {
    static constexpr int kNumActions = 5;
    JobId jid = -1;
    int action = 0;
    double d_i = 0.0;
    double r_u = 0.0;
    double d_eff = 0.0;
    double t_now = 0.0;
    double s_loc = 0.0;
    double s_glob = 0.0;
    double s_eff = 0.0;
    double u = 0.0;
    int urgency_state = 0;
    double alpha = 0.0;
    double wT = 0.0;
    double wE = 0.0;
    double reward = 0.0;
    double selected_ft = 0.0;
    double gap_to_subdeadline = 0.0;
    int action_best_server[kNumActions] = {-1, -1, -1, -1, -1};
    double action_alpha[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_wT[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_wE[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_best_score[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_best_ft[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_best_energy[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_best_rel[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double action_best_gap_to_subdeadline[kNumActions] = {0.0, 0.0, 0.0, 0.0, 0.0};
};

class SelectServerWithScoreQTable {
public:
    SelectServerWithScoreQTable(double k = 12.0,
                                double u0 = 0.5,
                                double alpha_scale = 1.0,
                                double urgency_alpha = 1.0)
        : k_(k), u0_(u0), alpha_scale_(alpha_scale), urgency_alpha_(urgency_alpha) {}

    void init(const ResourcePool& res);

    void run(ScheduleSolution& sol,
             Workflow& wf,
             const ResourcePool& res,
             Reliability R_con,
             ScoreCoeffFunction selected_function = ScoreCoeffFunction::Tanh);

    void set_adaptive_params(double k, double u0) {
        k_ = k;
        u0_ = u0;
    }

    void set_alpha_scale(double alpha_scale) {
        alpha_scale_ = alpha_scale;
    }

    void set_urgency_alpha(double urgency_alpha) {
        urgency_alpha_ = urgency_alpha;
    }

    void set_fixed_weights(bool enabled, double wT = 0.5, double wE = 0.5) {
        fixed_weights_enabled_ = enabled;
        fixed_wT_ = wT;
        fixed_wE_ = wE;
    }

    const std::vector<SelectScoreFunctionTrace>& last_trace() const {
        return last_trace_;
    }

    static const char* function_name(ScoreCoeffFunction func);
    static const char* action_name(int action);

private:
    ScoreCoeffFunction function_from_action_(int action) const;

    ScoreFunctionSelectState build_state_(JobId jid,
                                          const Job& job,
                                          const ScheduleSolution& sol,
                                          double global_D) const;

    ScoreFunctionSelectState build_next_state_(JobId jid,
                                               const Job& job,
                                               double next_t_now,
                                               double global_D) const;

    double function_value_(ScoreCoeffFunction func, double u) const;

    double compute_local_reward_(double wT,
                                 double wE,
                                 double selected_ft,
                                 double minFT,
                                 double maxFT,
                                 double selected_energy,
                                 double minE,
                                 double maxE,
                                 double sub_deadline,
                                 double global_D) const;

private:
    std::vector<ServerTimeline> timelines_;
    double k_;
    double u0_;
    double alpha_scale_;
    double urgency_alpha_;
    bool fixed_weights_enabled_ = false;
    double fixed_wT_ = 0.5;
    double fixed_wE_ = 0.5;
    std::vector<SelectScoreFunctionTrace> last_trace_;
};

} // namespace qhh
