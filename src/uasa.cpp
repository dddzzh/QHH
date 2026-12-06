#include "qhh/run/paper_settings.h"
#include "qhh/algo/uasa.h"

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

constexpr double kReliabilityTolerance = 1e-12;
constexpr double kCandidateTheta0 = 0.50;
constexpr double kCandidateDeadzone = 0.05;
constexpr double kExtremeTightRatio = 0.10;
constexpr double kMinWeightT = 0.40;
constexpr double kMaxWeightT = 0.60;
constexpr double kSubDeadlinePenalty = 0.15;

inline double clamp_score(double x, double lo, double hi) {
    if (!std::isfinite(x)) return lo;
    return std::max(lo, std::min(hi, x));
}

inline double clamp_prob_select(double x) {
    if (!std::isfinite(x)) return 1e-300;
    if (x < 1e-300) return 1e-300;
    if (x > 1.0) return 1.0;
    return x;
}

inline double clamp_frequency(double f) {
    if (!std::isfinite(f)) return 1e-12;
    if (f < 1e-12) return 1e-12;
    return f;
}

inline double candidate_urgency(
    double sub_deadline,
    double minFT,
    double maxFT
) {
    const double eps = 1e-12;
    const double rangeFT = std::max(eps, maxFT - minFT);

    double theta = (sub_deadline - minFT) / rangeFT;
    theta = clamp_score(theta, -0.5, 1.5);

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

    return clamp_score(x, -1.0, 1.0);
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

void UASA::init(const ResourcePool& res) {
    const size_t m = res.num_servers();
    if (m == 0) throw std::runtime_error("ResourcePool has no servers");
    timelines_.assign(m, ServerTimeline{});
}

void UASA::run(
    ScheduleSolution& sol,
    Workflow& wf,
    const ResourcePool& res,
    Reliability R_con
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
        f = clamp_frequency(f);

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
            return (c.R + kReliabilityTolerance >= R_sub);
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

            double x_candidate = candidate_urgency(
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

            const double g = clamp_score(std::tanh(PaperSettings::urgency_slope * x_candidate), -1.0, 1.0);
            const double wT = clamp_score(0.5 + PaperSettings::weight_scale * g, kMinWeightT, kMaxWeightT);
            const double wE = 1.0 - wT;
            double best_score = 1e300;
            best_idx = feasible_rel_idx.front();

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
