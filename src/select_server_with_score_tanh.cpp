#include "qhh/algo/select_server_with_score_tanh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <unordered_map>

#include "qhh/sim/energy_model.h"
#include "qhh/sim/reliability_model.h"
#include "qhh/sim/time_model.h"

namespace qhh {
namespace {

constexpr double kEps_qtable = 1e-12;
constexpr double kPi_qtable = 3.14159265358979323846;

/*
 * Candidate-aware shared-x multi-function scoring.
 *
 * Correct version:
 *   candidate urgency -> shared x -> selected nonlinear function -> g -> wT/wE
 *
 * Wrong old version:
 *   candidate urgency -> sigmoid -> pseudo-u -> selected nonlinear function
 *
 * In this version, all score coefficient functions receive the same public
 * input x_candidate. Therefore, Sigmoid, Arctan, Tanh, Softsign, and ISRU are
 * compared fairly.
 *
 * Meaning:
 *   x_candidate > 0  => deadline pressure is tight, favor finish time.
 *   x_candidate = 0  => balanced region, use 0.5/0.5.
 *   x_candidate < 0  => deadline pressure is relaxed, favor energy.
 */
constexpr double kCandidateTheta0 = 0.50;
constexpr double kCandidateDeadzone = 0.05;

/*
 * Extremely tight local deadline protection.
 *
 * If:
 *   d_i^sub <= FT_min + kExtremeTightRatio * (FT_max - FT_min)
 *
 * then:
 *   x_candidate = 1.0
 *
 * This does not filter any candidate. It only prevents energy-biased scoring
 * under extremely tight local deadline pressure.
 */
constexpr double kExtremeTightRatio = 0.10;

/*
 * Weight clamp.
 *
 * Recommended:
 *   alpha_scale_ = 0.06 or 0.08
 *
 * With alpha_scale_ = 0.08:
 *   wT is usually within [0.42, 0.58], but the clamp allows up to [0.40, 0.60].
 */
constexpr double kMinWeightT = 0.40;
constexpr double kMaxWeightT = 0.60;

/*
 * Mild local sub-deadline penalty.
 *
 * This is not deadline-safe candidate filtering. It only discourages candidates
 * that exceed the local sub-deadline.
 */
constexpr double kSubDeadlinePenalty = 0.15;

inline double clamp_double_qtable(double x, double lo, double hi) {
    if (!std::isfinite(x)) return lo;
    return std::max(lo, std::min(hi, x));
}

inline double clamp_prob_select(double x) {
    if (!std::isfinite(x)) return 1e-300;
    if (x < 1e-300) return 1e-300;
    if (x > 1.0) return 1.0;
    return x;
}

inline double clamp_f_qtable(double f) {
    if (!std::isfinite(f)) return 1e-12;
    if (f < 1e-12) return 1e-12;
    return f;
}

inline double centered_sigmoid_qtable(double x) {
    if (!std::isfinite(x)) return 0.0;

    x = clamp_double_qtable(x, -60.0, 60.0);

    const double y = 1.0 / (1.0 + std::exp(-x));
    return clamp_double_qtable(2.0 * y - 1.0, -1.0, 1.0);
}

/*
 * Compute the public candidate-aware input x_candidate.
 *
 * theta = (sub_deadline - minFT) / (maxFT - minFT)
 *
 * theta < 0.5:
 *   sub-deadline is close to the fastest reliability-feasible candidate.
 *   The task is relatively time-sensitive.
 *   x_candidate > 0.
 *
 * theta > 0.5:
 *   sub-deadline is relaxed within the reliability-feasible candidate range.
 *   The task can slightly favor energy.
 *   x_candidate < 0.
 *
 * theta around 0.5:
 *   balanced region.
 *   x_candidate = 0.
 */
inline double compute_candidate_x_qtable(
    double sub_deadline,
    double minFT,
    double maxFT
) {
    const double eps = 1e-12;
    const double rangeFT = std::max(eps, maxFT - minFT);

    double theta = (sub_deadline - minFT) / rangeFT;
    theta = clamp_double_qtable(theta, -0.5, 1.5);

    /*
     * theta < theta0 => tight   => x > 0
     * theta > theta0 => relaxed => x < 0
     */
    double x = kCandidateTheta0 - theta;

    /*
     * Stable middle region.
     */
    if (std::abs(x) <= kCandidateDeadzone) {
        x = 0.0;
    }

    return clamp_double_qtable(x, -1.0, 1.0);
}

/*
 * All functions directly consume the same public x_candidate.
 * Output g is centered in [-1, 1].
 *
 * g > 0  => favor time
 * g = 0  => balanced
 * g < 0  => favor energy
 */
inline double function_value_from_x_qtable(
    ScoreCoeffFunction func,
    double x_candidate,
    double k
) {
    const double x = k * x_candidate;

    switch (func) {
        case ScoreCoeffFunction::Sigmoid:
            return centered_sigmoid_qtable(x);

        case ScoreCoeffFunction::Arctan:
            return clamp_double_qtable(
                2.0 * std::atan(x) / kPi_qtable,
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::Tanh:
            return clamp_double_qtable(
                std::tanh(x),
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::Softsign:
            return clamp_double_qtable(
                x / (1.0 + std::abs(x)),
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::ISRU: {
            constexpr double kISRU = 1.0;
            return clamp_double_qtable(
                x / std::sqrt(1.0 + kISRU * x * x),
                -1.0,
                1.0
            );
        }

        default:
            return std::tanh(x);
    }
}

/*
 * Convert function output g in [-1, 1] to time-energy weights.
 */
inline void compute_time_energy_weights_from_g(
    double g,
    double alpha_scale,
    bool fixed_weights_enabled,
    double fixed_wT,
    double fixed_wE,
    double& out_wT,
    double& out_wE
) {
    if (fixed_weights_enabled) {
        out_wT = fixed_wT;
        out_wE = fixed_wE;
        return;
    }

    g = clamp_double_qtable(g, -1.0, 1.0);

    double wT = 0.5 + alpha_scale * g;
    wT = clamp_double_qtable(wT, kMinWeightT, kMaxWeightT);

    out_wT = wT;
    out_wE = 1.0 - wT;
}

inline int urgency_state_from_u_qtable(double u) {
    u = clamp_double_qtable(u, 0.0, 1.0);

    if (u < 0.25) return 0;
    if (u < 0.50) return 1;
    if (u < 0.75) return 2;
    return 3;
}

struct CandQ {
    ServerId vid{};
    double f{};
    double st{};
    double ft{};
    double E{};
    double R{};
};

} // namespace

const char* SelectServerWithScoreQTable::function_name(ScoreCoeffFunction func) {
    switch (func) {
        case ScoreCoeffFunction::Sigmoid:  return "Sigmoid";
        case ScoreCoeffFunction::Arctan:   return "Arctan";
        case ScoreCoeffFunction::Tanh:     return "Tanh";
        case ScoreCoeffFunction::Softsign: return "Softsign";
        case ScoreCoeffFunction::ISRU:     return "ISRU";
        default:                           return "Unknown";
    }
}

const char* SelectServerWithScoreQTable::action_name(int action) {
    switch (action) {
        case 0: return "Sigmoid";
        case 1: return "Arctan";
        case 2: return "Tanh";
        case 3: return "Softsign";
        case 4: return "ISRU";
        default: return "Unknown";
    }
}

ScoreCoeffFunction SelectServerWithScoreQTable::function_from_action_(int action) const {
    switch (action) {
        case 0: return ScoreCoeffFunction::Sigmoid;
        case 1: return ScoreCoeffFunction::Arctan;
        case 2: return ScoreCoeffFunction::Tanh;
        case 3: return ScoreCoeffFunction::Softsign;
        case 4: return ScoreCoeffFunction::ISRU;
        default: return ScoreCoeffFunction::Tanh;
    }
}

ScoreFunctionSelectState SelectServerWithScoreQTable::build_state_(
    JobId jid,
    const Job& job,
    const ScheduleSolution& sol,
    double global_D
) const {
    const double eps = 1e-9;

    const double d_i = std::max(eps, static_cast<double>(job.sub_deadline));
    const double r_u = static_cast<double>(job.upward_rank);
    const double D = std::max(eps, global_D);

    const double d_eff = d_i;
    const double t_now = sol.makespan;
    const double s_loc = d_i - t_now;
    const double s_glob = D - t_now;
    const double s_eff = std::min(s_loc, s_glob);

    const double rescue_window = std::max(eps, D - d_i);
    const double x_raw = (t_now - d_i) / rescue_window;

    double u = 0.5 + 0.5 * x_raw;
    u = std::clamp(u, 0.0, 1.0);

    int urgency_state = urgency_state_from_u_qtable(u);

    return ScoreFunctionSelectState{
        jid,
        d_i,
        r_u,
        d_eff,
        t_now,
        s_loc,
        s_glob,
        s_eff,
        u,
        urgency_state
    };
}

ScoreFunctionSelectState SelectServerWithScoreQTable::build_next_state_(
    JobId jid,
    const Job& job,
    double next_t_now,
    double global_D
) const {
    const double eps = 1e-9;

    const double d_i = std::max(eps, static_cast<double>(job.sub_deadline));
    const double r_u = static_cast<double>(job.upward_rank);
    const double D = std::max(eps, global_D);

    const double d_eff = d_i;
    const double s_loc = d_i - next_t_now;
    const double s_glob = D - next_t_now;
    const double s_eff = std::min(s_loc, s_glob);

    const double rescue_window = std::max(eps, D - d_i);
    const double x_raw = (next_t_now - d_i) / rescue_window;

    double u = 0.5 + 0.5 * x_raw;
    u = std::clamp(u, 0.0, 1.0);

    int urgency_state = urgency_state_from_u_qtable(u);

    return ScoreFunctionSelectState{
        jid,
        d_i,
        r_u,
        d_eff,
        next_t_now,
        s_loc,
        s_glob,
        s_eff,
        u,
        urgency_state
    };
}

/*
 * Kept for compatibility with existing declarations.
 *
 * Do not use this function for the new candidate-aware shared-x scoring path.
 * The new path uses function_value_from_x_qtable(), which directly maps the
 * public candidate input x into g in [-1, 1].
 */
double SelectServerWithScoreQTable::function_value_(
    ScoreCoeffFunction func,
    double u
) const {
    const double x = k_ * (u - u0_);

    switch (func) {
        case ScoreCoeffFunction::Sigmoid:
            return centered_sigmoid_qtable(x);

        case ScoreCoeffFunction::Arctan:
            return clamp_double_qtable(
                2.0 * std::atan(x) / kPi_qtable,
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::Tanh:
            return clamp_double_qtable(
                std::tanh(x),
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::Softsign:
            return clamp_double_qtable(
                x / (1.0 + std::abs(x)),
                -1.0,
                1.0
            );

        case ScoreCoeffFunction::ISRU: {
            constexpr double kISRU = 1.0;
            return clamp_double_qtable(
                x / std::sqrt(1.0 + kISRU * x * x),
                -1.0,
                1.0
            );
        }

        default:
            return std::tanh(x);
    }
}

double SelectServerWithScoreQTable::compute_local_reward_(
    double wT,
    double wE,
    double selected_ft,
    double minFT,
    double maxFT,
    double selected_energy,
    double minE,
    double maxE,
    double sub_deadline,
    double global_D
) const {
    if (!(std::isfinite(wT) && std::isfinite(wE) &&
          std::isfinite(selected_ft) && std::isfinite(minFT) && std::isfinite(maxFT) &&
          std::isfinite(selected_energy) && std::isfinite(minE) && std::isfinite(maxE) &&
          std::isfinite(sub_deadline) && std::isfinite(global_D))) {
        return 0.0;
    }

    const double eps = 1e-12;

    const double ft_hat =
        (selected_ft - minFT) / std::max(eps, maxFT - minFT + eps);

    const double e_hat =
        (selected_energy - minE) / std::max(eps, maxE - minE + eps);

    const double penalty_sub =
        std::max(
            0.0,
            (selected_ft - sub_deadline) / std::max(1e-9, global_D)
        );

    const double lambda_sub = 0.2;

    return -(wT * ft_hat + wE * e_hat + lambda_sub * penalty_sub);
}

void SelectServerWithScoreQTable::init(const ResourcePool& res) {
    const size_t m = res.num_servers();
    if (m == 0) throw std::runtime_error("ResourcePool has no servers");
    timelines_.assign(m, ServerTimeline{});
}

void SelectServerWithScoreQTable::run(
    ScheduleSolution& sol,
    Workflow& wf,
    const ResourcePool& res,
    Reliability R_con,
    ScoreCoeffFunction selected_function
) {
    const size_t m = res.num_servers();

    if (m == 0) {
        throw std::runtime_error("ResourcePool has no servers");
    }

    if (timelines_.size() != m) {
        init(res);
    }

    for (auto& tl : timelines_) {
        tl.reset();
    }

    last_trace_.clear();

    sol.resize(wf.num_jobs());
    sol.clear_runtime();
    sol.R_G = static_cast<Reliability>(1.0);

    if (sol.task_order.empty()) {
        sol.set_identity_order();
    }

    const auto& seq = sol.task_order;
    const size_t N = seq.size();

    if (N == 0) {
        return;
    }

    const double RconG = clamp_prob_select(static_cast<double>(R_con));

    std::vector<double> rmax_list;
    rmax_list.reserve(N);

    double Rmax_G = 1.0;

    for (size_t i = 0; i < N; ++i) {
        const JobId jid = seq[i];
        const Job& job = wf.job(jid);

        double rmax = clamp_prob_select(static_cast<double>(job.R_max));
        if (rmax < 1e-15) {
            rmax = 1e-15;
        }

        rmax_list.push_back(rmax);
        Rmax_G = clamp_prob_select(Rmax_G * rmax);
    }

    const double log_Rmax_G = std::log(std::max(Rmax_G, 1e-300));
    const double log_Rcon_G = std::log(std::max(RconG, 1e-300));

    const double alpha_R =
        (std::abs(log_Rmax_G) < 1e-12)
            ? 1.0
            : (log_Rcon_G / log_Rmax_G);

    std::vector<double> preR(N, 1.0);

    for (size_t i = 0; i < N; ++i) {
        double x = std::pow(rmax_list[i], alpha_R);
        preR[i] = std::clamp(x, 1e-15, 1.0);
    }

    std::vector<double> suffix_pre(N + 1, 1.0);

    for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
        suffix_pre[static_cast<size_t>(i)] =
            clamp_prob_select(
                suffix_pre[static_cast<size_t>(i + 1)] *
                preR[static_cast<size_t>(i)]
            );
    }

    const double R_mean =
        std::pow(clamp_prob_select(RconG), 1.0 / std::max<size_t>(N, 1));

    const double global_D = static_cast<double>(wf.deadline);

    auto eval_one = [&](JobId jid, ServerId vid, double f) -> CandQ {
        f = clamp_f_qtable(f);

        TaskTiming t;

        TimeModelCTM_v1::compute_task_duration(
            wf,
            res,
            jid,
            vid,
            f,
            sol.timing,
            t
        );

        const Time st =
            timelines_[static_cast<size_t>(vid)].find_idle_slot(
                t.total_duration,
                t.start_time
            );

        t.start_time = st;
        t.finish_time = st + t.total_duration;

        EnergyModelDVFS::fill_task_energy(t, res.server(vid));
        ReliabilityModelDVFS::fill_task_reliability(t, res.server(vid));

        return {
            vid,
            f,
            static_cast<double>(st),
            static_cast<double>(t.finish_time),
            static_cast<double>(t.energy),
            static_cast<double>(t.rel)
        };
    };

    double RassG = 1.0;

    for (size_t y0 = 0; y0 < N; ++y0) {
        const JobId jid = seq[y0];
        Job& job = wf.job(jid);

        const double Rass_j = clamp_prob_select(RassG);
        const double Rpre_j = clamp_prob_select(suffix_pre[y0 + 1]);
        const double denom = std::max(1e-300, Rass_j * Rpre_j);

        double raw_sub = clamp_prob_select(RconG / denom);

        if (y0 > 0) {
            const double threshold = std::pow(R_mean, static_cast<double>(y0));
            if (Rass_j > threshold) {
                raw_sub = std::min(raw_sub, R_mean);
            }
        }

        double R_sub = std::clamp(raw_sub, 1e-15, 1.0);
        job.R_sub = static_cast<Reliability>(R_sub);

        std::vector<CandQ> cands;
        cands.reserve(m);

        for (ServerId vid = 0; vid < static_cast<ServerId>(m); ++vid) {
            cands.push_back(eval_one(jid, vid, res.server(vid).f_max_ratio()));
        }

        auto ok_rel = [&](const CandQ& c) {
            return (c.R + kEps_qtable >= R_sub);
        };

        std::vector<size_t> feasible_rel_idx;
        feasible_rel_idx.reserve(cands.size());

        for (size_t i = 0; i < cands.size(); ++i) {
            if (ok_rel(cands[i])) {
                feasible_rel_idx.push_back(i);
            }
        }

        size_t best_idx = 0;

        if (!feasible_rel_idx.empty()) {
            double minFT = 1e300;
            double maxFT = -1.0;
            double minE = 1e300;
            double maxE = -1.0;

            for (size_t idx : feasible_rel_idx) {
                minFT = std::min(minFT, cands[idx].ft);
                maxFT = std::max(maxFT, cands[idx].ft);
                minE = std::min(minE, cands[idx].E);
                maxE = std::max(maxE, cands[idx].E);
            }

            const double range_FT = std::max(1e-9, maxFT - minFT);
            const double range_E = std::max(1e-9, maxE - minE);

            const double sub_deadline = static_cast<double>(job.sub_deadline);

            /*
             * Public candidate input for all functions.
             */
            double x_candidate = compute_candidate_x_qtable(
                sub_deadline,
                minFT,
                maxFT
            );

            /*
             * Extreme-tight protection.
             * Still no deadline-safe candidate filtering.
             */
            const bool extremely_tight =
                sub_deadline <= minFT + kExtremeTightRatio * range_FT;

            if (extremely_tight) {
                x_candidate = 1.0;
            }

            /*
             * Convert x to pseudo-u only for Q-table state encoding.
             * The selected nonlinear function itself must consume x_candidate.
             */
            double candidate_u = 0.5 + 0.5 * x_candidate;
            candidate_u = clamp_double_qtable(candidate_u, 0.0, 1.0);

            ScoreFunctionSelectState state =
                build_state_(jid, job, sol, global_D);

            state.u = candidate_u;
            state.urgency_state = urgency_state_from_u_qtable(candidate_u);

            const int action =
                std::clamp(
                    static_cast<int>(selected_function),
                    0,
                    SelectScoreFunctionTrace::kNumActions - 1
                );
            const ScoreCoeffFunction func = function_from_action_(action);

            const double g =
                function_value_from_x_qtable(
                    func,
                    x_candidate,
                    k_
                );

            double wT = 0.5;
            double wE = 0.5;

            compute_time_energy_weights_from_g(
                g,
                alpha_scale_,
                fixed_weights_enabled_,
                fixed_wT_,
                fixed_wE_,
                wT,
                wE
            );

            double best_score = 1e300;
            best_idx = feasible_rel_idx.front();

            SelectScoreFunctionTrace trace{};
            trace.jid = jid;
            trace.action = action;
            trace.d_i = state.d_i;
            trace.r_u = state.r_u;
            trace.d_eff = state.d_eff;
            trace.t_now = state.t_now;
            trace.s_loc = state.s_loc;
            trace.s_glob = state.s_glob;
            trace.s_eff = state.s_eff;
            trace.u = state.u;
            trace.urgency_state = state.urgency_state;

            for (size_t idx : feasible_rel_idx) {
                const double ft_norm =
                    (cands[idx].ft - minFT) / range_FT;

                const double e_norm =
                    (cands[idx].E - minE) / range_E;

                const double sub_violation =
                    std::max(
                        0.0,
                        (cands[idx].ft - sub_deadline) /
                        std::max(1e-9, global_D)
                    );

                const double score =
                    wT * ft_norm +
                    wE * e_norm +
                    kSubDeadlinePenalty * sub_violation;

                if (score < best_score) {
                    best_score = score;
                    best_idx = idx;
                }
            }

            /*
             * Trace all possible actions under the same x_candidate.
             * This is the important part:
             * every function directly consumes x_candidate, not sigmoid pseudo-u.
             */
            for (int a = 0; a < SelectScoreFunctionTrace::kNumActions; ++a) {
                const ScoreCoeffFunction func_a = function_from_action_(a);

                const double g_a =
                    function_value_from_x_qtable(
                        func_a,
                        x_candidate,
                        k_
                    );

                double wT_a = 0.5;
                double wE_a = 0.5;

                compute_time_energy_weights_from_g(
                    g_a,
                    alpha_scale_,
                    fixed_weights_enabled_,
                    fixed_wT_,
                    fixed_wE_,
                    wT_a,
                    wE_a
                );

                double best_score_a = 1e300;
                size_t best_idx_a = feasible_rel_idx.front();

                for (size_t idx : feasible_rel_idx) {
                    const double ft_norm =
                        (cands[idx].ft - minFT) / range_FT;

                    const double e_norm =
                        (cands[idx].E - minE) / range_E;

                    const double sub_violation =
                        std::max(
                            0.0,
                            (cands[idx].ft - sub_deadline) /
                            std::max(1e-9, global_D)
                        );

                    const double score_a =
                        wT_a * ft_norm +
                        wE_a * e_norm +
                        kSubDeadlinePenalty * sub_violation;

                    if (score_a < best_score_a) {
                        best_score_a = score_a;
                        best_idx_a = idx;
                    }
                }

                trace.action_best_server[a] =
                    static_cast<int>(cands[best_idx_a].vid);

                /*
                 * action_alpha now stores centered output g_a, not old alpha.
                 */
                trace.action_alpha[a] = g_a;
                trace.action_wT[a] = wT_a;
                trace.action_wE[a] = wE_a;
                trace.action_best_score[a] = best_score_a;
                trace.action_best_ft[a] = cands[best_idx_a].ft;
                trace.action_best_energy[a] = cands[best_idx_a].E;
                trace.action_best_rel[a] = cands[best_idx_a].R;
                trace.action_best_gap_to_subdeadline[a] =
                    state.d_i - cands[best_idx_a].ft;
            }

            const double reward = compute_local_reward_(
                wT,
                wE,
                cands[best_idx].ft,
                minFT,
                maxFT,
                cands[best_idx].E,
                minE,
                maxE,
                state.d_i,
                global_D
            );

            last_trace_.push_back(trace);
            last_trace_.back().alpha = g;
            last_trace_.back().wT = wT;
            last_trace_.back().wE = wE;
            last_trace_.back().reward = reward;
            last_trace_.back().selected_ft = cands[best_idx].ft;
            last_trace_.back().gap_to_subdeadline =
                state.d_i - cands[best_idx].ft;
        } else {
            /*
             * Original fallback:
             * no reliability-feasible candidate exists.
             */
            double best_score = 1e300;

            for (size_t i = 0; i < cands.size(); ++i) {
                const double violation_R = std::max(0.0, R_sub - cands[i].R);
                const double score = 1e6 * violation_R + 1e-3 * cands[i].E;

                if (score < best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
        }

        const CandQ& pick = cands[best_idx];

        TaskTiming& t = sol.timing[jid];

        TimeModelCTM_v1::compute_task_duration(
            wf,
            res,
            jid,
            pick.vid,
            pick.f,
            sol.timing,
            t
        );

        t.start_time =
            timelines_[static_cast<size_t>(pick.vid)].find_idle_slot(
                t.total_duration,
                t.start_time
            );

        t.finish_time = t.start_time + t.total_duration;
        t.scheduled = true;

        EnergyModelDVFS::fill_task_energy(t, res.server(pick.vid));
        ReliabilityModelDVFS::fill_task_reliability(t, res.server(pick.vid));

        sol.task_to_server[jid] = pick.vid;
        sol.frequencies[jid] = pick.f;

        timelines_[static_cast<size_t>(pick.vid)].update_idle_slot(
            t.start_time,
            t.finish_time
        );

        sol.energy_total += t.energy;
        sol.makespan = std::max(
            sol.makespan,
            static_cast<double>(t.finish_time)
        );

        RassG = clamp_prob_select(RassG * static_cast<double>(t.rel));
        sol.R_G = static_cast<Reliability>(RassG);
    }
}

} // namespace qhh
