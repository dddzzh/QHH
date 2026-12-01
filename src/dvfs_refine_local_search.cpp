#include "qhh/algo/dvfs_refine_local_search.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qhh/sim/time_model.h"
#include "qhh/sim/energy_model.h"
#include "qhh/sim/reliability_model.h"

#include "qhh/sim/idle_insertion.h"

namespace qhh {
namespace {


static inline double clamp_prob(double x) {
    if (!std::isfinite(x)) return 1e-300;
    if (x < 1e-300) return 1e-300;
    if (x > 1.0) return 1.0;
    return x;
}

static inline double safe_prod(double a, double b) {
    return clamp_prob(a * b);
}
    static std::vector<JobId> topo_order_by_planned_start(const Workflow& wf,
                                                          const ScheduleSolution& sol) {
    const size_t n = wf.num_jobs();
    std::vector<int> indeg(n, 0);
    for (JobId u = 0; u < (JobId)n; ++u) indeg[(size_t)u] = (int)wf.job(u).parents.size();

    auto planned_start = [&](JobId j) {
        const auto& t = sol.timing[(size_t)j];
        return t.scheduled ? t.start_time : std::numeric_limits<Time>::infinity();
    };

    struct Node { Time st; JobId id; };
    struct Cmp {
        bool operator()(const Node& a, const Node& b) const {
            if (std::abs(a.st - b.st) > 1e-9) return a.st > b.st;  
            return a.id > b.id;
        }
    };
    std::priority_queue<Node, std::vector<Node>, Cmp> pq;

    for (JobId j = 0; j < (JobId)n; ++j)
        if (indeg[(size_t)j] == 0) pq.push(Node{planned_start(j), j});

    std::vector<JobId> order;
    order.reserve(n);

    while (!pq.empty()) {
        JobId u = pq.top().id;
        pq.pop();
        order.push_back(u);
        for (JobId v : wf.job(u).children) {
            int& d = indeg[(size_t)v];
            --d;
            if (d == 0) pq.push(Node{planned_start(v), v});
        }
    }

    if (order.size() != n) throw std::runtime_error("SyncOrder failed: not a DAG?");
    return order;
}


struct Interval { Time s; Time e; };


static Time comm_time_parent_child(const Workflow& wf,
                                   const ResourcePool& res,
                                   JobId parent,
                                   JobId child,
                                   ServerId parent_server,
                                   ServerId child_server) {
    if (parent_server == child_server) return 0.0;

    const Job& cj = wf.job(child);
    const auto it = cj.in_from_parent.find(parent);
    if (it == cj.in_from_parent.end()) {

        throw std::runtime_error("DVFS-LS: missing in_from_parent edge");
    }

    const double bytes = it->second;
    const double bw_src = res.bandwidth_of_server(parent_server);
    const double bw_dst = res.bandwidth_of_server(child_server);
    const double bw_eff = std::max(1e-9, std::min(bw_src, bw_dst));
    return static_cast<Time>(bytes / bw_eff);
}


static std::vector<double> get_freqs_asc_with_fmax(const Server& server) {
    std::vector<double> freqs = server.freq_levels;
    const double fmax = server.f_max_ratio();
    if (freqs.empty()) freqs.push_back(fmax);

    bool has_fmax = false;
    for (double x : freqs) {
        if (std::abs(x - fmax) <= 1e-12) { has_fmax = true; break; }
    }
    if (!has_fmax) freqs.push_back(fmax);

    std::sort(freqs.begin(), freqs.end());
    freqs.erase(std::unique(freqs.begin(), freqs.end(),
                            [](double a, double b){ return std::abs(a-b) <= 1e-12; }),
                freqs.end());
    return freqs;
}


static bool find_min_freq_meet_rel(const Job& job,
                                   const Server& server,
                                   const std::vector<double>& freqs_asc,
                                   double R_req,
                                   double rel_eps,
                                   double& out_fmin) {
    if (freqs_asc.empty()) return false;


    const double r_hi = ReliabilityModelDVFS::task_reliability_from_workload(job, server, freqs_asc.back());
    if (r_hi + rel_eps < R_req) return false;


    int lo = 0, hi = static_cast<int>(freqs_asc.size()) - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const double f = freqs_asc[static_cast<size_t>(mid)];
        const double r = ReliabilityModelDVFS::task_reliability_from_workload(job, server, f);
        if (r + rel_eps >= R_req) hi = mid;
        else lo = mid + 1;
    }
    out_fmin = freqs_asc[static_cast<size_t>(lo)];
    return true;
}


static bool snap_freq_ge(const std::vector<double>& freqs_asc, double f_req, double& out_f) {
    for (double f : freqs_asc) {
        if (f + 1e-12 >= f_req) { out_f = f; return true; }
    }
    return false;
}


static void collect_intervals_on_server_excluding(const ScheduleSolution& sol,
                                              ServerId vid, JobId exclude,
                                              std::vector<Interval>& out) {
    out.clear();
    for (size_t j = 0; j < sol.timing.size(); ++j) {
        const JobId jid = static_cast<JobId>(j);
        if (jid == exclude) continue;
        const TaskTiming& tt = sol.timing[j];
        if (!tt.scheduled) continue;
        if (tt.server != vid) continue;
        out.push_back({tt.start_time, tt.finish_time});
    }
    std::sort(out.begin(), out.end(), [](const Interval& a, const Interval& b){ return a.s < b.s; });


    std::vector<Interval> merged;
    for (const auto& iv : out) {
        if (merged.empty() || iv.s > merged.back().e + 1e-12) merged.push_back(iv);
        else merged.back().e = std::max(merged.back().e, iv.e);
    }
    out.swap(merged);
}


static void build_gaps_from_intervals(const std::vector<Interval>& fixed,
                                      Time bound,
                                      std::vector<std::pair<Time,Time>>& gaps) {
    gaps.clear();
    Time cur = 0.0;
    const Time B = (bound > 0.0 ? bound : std::numeric_limits<Time>::infinity());

    for (const auto& iv : fixed) {
        if (iv.s > cur + 1e-12) gaps.push_back({cur, std::min(iv.s, B)});
        cur = std::max(cur, iv.e);
        if (cur >= B - 1e-12) break;
    }
    if (cur < B - 1e-12) gaps.push_back({cur, B});
}


static Time rt_bound_for_server(const Workflow& wf, const ResourcePool& res,
                            const ScheduleSolution& sol,
                            JobId jid, ServerId cand_server, Time D_req) {
    Time bound = (D_req > 0.0) ? D_req : std::numeric_limits<Time>::infinity();
    const Job& job = wf.job(jid);

    for (JobId succ : job.children) {
        const TaskTiming& st = sol.timing[static_cast<size_t>(succ)];
        if (!st.scheduled) continue;
        const Time eprime = comm_time_parent_child(wf, res, jid, succ, cand_server, st.server);
        bound = std::min(bound, st.start_time - eprime);
    }
    return bound;
}


static void recompute_solution_stats(ScheduleSolution& sol,
                                     const Workflow& wf,
                                     const ResourcePool& res,
                                     double R_req) {
    (void)res;
    sol.makespan = 0.0;
    sol.energy_total = 0.0;
    double RG = 1.0;

    for (size_t j = 0; j < wf.num_jobs(); ++j) {
        const TaskTiming& t = sol.timing[j];
        if (!t.scheduled) continue;
        sol.makespan = std::max(sol.makespan, t.finish_time);
        sol.energy_total += t.energy;
        RG = safe_prod(RG, clamp_prob(t.rel));
    }
    sol.R_G = RG;

    const Time D_req = wf.deadline;
    sol.feasible_deadline = (D_req <= 0.0) || (sol.makespan <= D_req + 1e-9);
    sol.feasible_reliability = (sol.R_G >= R_req - 1e-12);
}

#include "dvfs_refine_audit.inc"

} // namespace

// ============================================================================


// ============================================================================
void dvfs_refine_local_search(ScheduleSolution& sol, const Env& env,
                              const DvfsRefineLSConfig& cfg) {
    const Workflow& wf = env.wf;
    const ResourcePool& res = env.res;
    const double R_req = env.R_con;
    const Time   D_req = wf.deadline;

    const int N = static_cast<int>(wf.num_jobs());
    if (N <= 0) return;


    if (sol.task_order.empty()) {

        throw std::runtime_error("DVFS-LS: sol.task_order is empty");
    }


    std::vector<double> base_rel(static_cast<size_t>(N), 1.0);
    for (int i = 0; i < N; ++i) {
        const JobId jid = sol.task_order[static_cast<size_t>(i)];
        const ServerId  vid = sol.task_to_server[static_cast<size_t>(jid)];
        const double f  = sol.frequencies[static_cast<size_t>(jid)];
        const Job& job  = wf.job(jid);
        const Server& server = res.server(vid);
        base_rel[static_cast<size_t>(jid)] =
            clamp_prob(ReliabilityModelDVFS::task_reliability_from_workload(job, server, f));
    }


    double RG_base = 1.0;
    for (int i = 0; i < N; ++i) {
        const JobId jid = sol.task_order[static_cast<size_t>(i)];
        RG_base = safe_prod(RG_base, base_rel[static_cast<size_t>(jid)]);
    }


    double beta_r = 1.0;
    if (RG_base > R_req + 1e-15) {
        beta_r = std::pow(std::max(1e-300, R_req) / std::max(1e-300, RG_base),
                          1.0 / static_cast<double>(N));
        if (!(beta_r > 0.0)) beta_r = 1.0;
        if (beta_r > 1.0) beta_r = 1.0;
    } else {
        beta_r = 1.0;
    }


    std::vector<double> prefix_prod(static_cast<size_t>(N + 1), 1.0);
    for (int i = 1; i <= N; ++i) {
        const JobId jid = sol.task_order[static_cast<size_t>(i - 1)];
        prefix_prod[static_cast<size_t>(i)] =
            safe_prod(prefix_prod[static_cast<size_t>(i - 1)], base_rel[static_cast<size_t>(jid)]);
    }


    double suffix_prod_new = 1.0;

    double trace_energy = sol.energy_total;
    double trace_reliability = RG_base;
    if (cfg.trace) cfg.trace->clear();
    std::vector<Interval> fixed_intervals;
    std::vector<std::pair<Time,Time>> gaps;


    for (int i = N; i >= 1; --i) {
        const int cur_pos = i - 1;
        const JobId jid = sol.task_order[static_cast<size_t>(cur_pos)];
        const Job& job  = wf.job(jid);


        const double prod_prefix = prefix_prod[static_cast<size_t>(i - 1)];
        const double br_pow = (cfg.use_beta_factor && beta_r < 1.0)
            ? std::pow(beta_r, cfg.beta_exponent_scale * static_cast<double>(i)) : 1.0;

        double denom = prod_prefix;
        denom = safe_prod(denom, suffix_prod_new);
        denom = safe_prod(denom, clamp_prob(br_pow));

        double Ri_req = (R_req > 1e-300) ? (R_req / std::max(1e-300, denom)) : 1e-300;
        const double raw_bound_observed = Ri_req;
        if (Ri_req > 1.0) Ri_req = 1.0;
        if (Ri_req < 1e-300) Ri_req = 1e-300;


        const double probability_clipped_observed = Ri_req;
        Ri_req = std::min(Ri_req, clamp_prob(job.R_max));
        std::vector<DvfsCandidateTrace> audit_rows;
        auto* audit_out = cfg.on_task ? &audit_rows : nullptr;
        int selected_candidate = 0;
        if (audit_out) {
            const auto& old=sol.timing[static_cast<size_t>(jid)];
            DvfsCandidateTrace c;c.id=0;c.source="original";c.server=old.server;
            c.frequency=old.f;c.start=old.start_time;c.finish=old.finish_time;
            c.duration=old.proc_time;c.reliability=old.rel;c.energy=old.energy;
            c.available=true;c.reason="original_configuration_backup";audit_rows.push_back(c);
        }


        bool found = false;
        TaskTiming best_tt;
        double best_energy = std::numeric_limits<double>::infinity();


        {
            const TaskTiming& cur = sol.timing[static_cast<size_t>(jid)];
            if (cur.scheduled) {
                best_tt = cur;
                best_energy = cur.energy;
                found = true;
            }
        }


        for (const auto& server : res.servers) {
            if (!cfg.allow_server_change && server.id != sol.task_to_server[static_cast<size_t>(jid)]) continue;

            const double fmax = server.f_max_ratio();
            const std::vector<double> freqs_asc = get_freqs_asc_with_fmax(server);


            double f_rel_min = std::numeric_limits<double>::quiet_NaN();
            if (!find_min_freq_meet_rel(job, server, freqs_asc, Ri_req, cfg.rel_eps, f_rel_min)) {
                audit_server_gate(audit_out,server,job,false,"reliability_no_frequency");
                continue;
            }


            const Time rt_bound = rt_bound_for_server(wf, res, sol, jid, server.id, D_req);
            if (!(rt_bound > 0.0) && std::isfinite(rt_bound)) {
                audit_server_gate(audit_out,server,job,true,"time_nonpositive_latest",rt_bound);
                continue;
            }


            if (cfg.enable_multigap) {
                collect_intervals_on_server_excluding(sol, server.id, jid, fixed_intervals);
                build_gaps_from_intervals(fixed_intervals, rt_bound, gaps);
            } else {
                gaps.clear();
                gaps.push_back({0.0, rt_bound});
            }


            TaskTiming t_fmax, t_f0;
            TimeModelCTM_v1::compute_task_duration(wf, res, jid, server.id, fmax, sol.timing, t_fmax);
            TimeModelCTM_v1::compute_task_duration(wf, res, jid, server.id, f_rel_min, sol.timing, t_f0);


            const Time ready = t_fmax.start_time;
            const Time w  = t_fmax.proc_time;
            const Time w0 = t_f0.proc_time;


            for (const auto& g : gaps) {
                const Time gap_s = g.first;
                const Time gap_e = g.second;

                const Time EST = std::max(ready, gap_s);
                Time RT = std::min(rt_bound, gap_e);


                const bool unbounded = !std::isfinite(RT);
                if (unbounded) RT = gap_e;

                ActualCandidateGuard audit(audit_out,server.id,static_cast<int>(&g-gaps.data()),
                                           gap_s,gap_e,ready,RT,f_rel_min);
                const Time Do = RT - EST;
                if (!(Do > 1e-12)) {audit.row.actual_time_check=0;audit.row.reason="time_no_positive_window";continue;}
                audit.row.f_time = (static_cast<double>(w)*fmax)/std::max(1e-12,static_cast<double>(Do));

                double f_sel = std::numeric_limits<double>::quiet_NaN();
                bool right_align = false;

                if (!unbounded && Do + 1e-12 >= w0) {

                    f_sel = f_rel_min;
                    right_align = true;
                } else if (Do + 1e-12 >= w) {

                    const double f_time_req = (static_cast<double>(w) * fmax) /
                                              std::max(1e-12, static_cast<double>(Do));
                    const double f_req = std::max(f_rel_min, f_time_req);
                    if (!snap_freq_ge(freqs_asc, f_req, f_sel)) {audit.row.reason="frequency_snap_failed";continue;}
                    right_align = false;
                } else {
                    audit.row.actual_time_check=0;audit.row.reason="time_insufficient_at_fmax";
                    continue;
                }


                TaskTiming cand;
                TimeModelCTM_v1::compute_task_duration(wf, res, jid, server.id, f_sel, sol.timing, cand);

                audit.row.frequency=f_sel;audit.row.duration=cand.proc_time;
                const Time dur = cand.proc_time;
                Time AST = 0.0, AFT = 0.0;

                if (right_align) {

                    AFT = RT;
                    AST = AFT - dur;
                    audit.row.start=AST;audit.row.finish=AFT;
                    if (AST + 1e-9 < EST) {audit.row.actual_time_check=0;audit.row.reason="time_right_alignment_before_ready";continue;}
                } else {

                    AST = EST;
                    AFT = AST + dur;
                    audit.row.start=AST;audit.row.finish=AFT;
                    if (!unbounded && AFT > RT + 1e-9) {audit.row.actual_time_check=0;audit.row.reason="time_after_latest";continue;}
                }


                if (AST < gap_s - 1e-9) {audit.row.actual_time_check=0;audit.row.reason="time_before_gap";continue;}
                if (AFT > gap_e + 1e-9 && std::isfinite(gap_e)) {audit.row.actual_time_check=0;audit.row.reason="time_after_gap";continue;}


                cand.server = server.id;
                cand.f = f_sel;
                cand.scheduled = true;

                cand.start_time = AST;
                cand.finish_time = AFT;
                cand.total_duration = cand.proc_time;


                cand.start_of_compute_real = AST;
                cand.end_processing_time = AST + cand.proc_time;


                cand.rel = ReliabilityModelDVFS::task_reliability_from_workload(job, server, f_sel);
                EnergyModelDVFS::fill_task_energy(cand, server);
                audit.row.reliability=cand.rel;audit.row.energy=cand.energy;
                audit.row.available=true;audit.row.actual_time_check=1;
                audit.row.reason="feasible";


                if (cand.energy < best_energy) {
                    selected_candidate=audit.row.id;
                    best_energy = cand.energy;
                    best_tt = cand;
                    found = true;
                }
            }
        }


        if (!found) {
            continue;
        }


        if (cfg.trace || cfg.on_task) {
            const auto& old = sol.timing[static_cast<size_t>(jid)];
            DvfsRefineTrace tr;
            tr.p = i; tr.task = jid; tr.R0 = RG_base; tr.beta = beta_r;
            tr.factor = br_pow; tr.prefix = prod_prefix; tr.suffix = suffix_prod_new;
            tr.subR = Ri_req;
            tr.raw_bound=raw_bound_observed;tr.before_probability_clip=probability_clipped_observed;
            tr.task_energy_before=old.energy;tr.task_energy_after=best_tt.energy;
            tr.task_reliability_before=old.rel;tr.task_reliability_after=best_tt.rel;
            tr.start_before=old.start_time;tr.finish_before=old.finish_time;
            tr.start_after=best_tt.start_time;tr.finish_after=best_tt.finish_time;
            tr.selected_candidate=selected_candidate;
            tr.energy_before = trace_energy;
            tr.reliability_before = trace_reliability;
            trace_energy += best_tt.energy - old.energy;
            trace_reliability *= clamp_prob(best_tt.rel) / clamp_prob(old.rel);
            tr.energy_after = trace_energy;
            tr.reliability_after = trace_reliability;
            tr.server_before = old.server; tr.server_after = best_tt.server;
            tr.frequency_before = old.f; tr.frequency_after = best_tt.f;
            tr.configuration_changed = old.server != best_tt.server || old.f != best_tt.f;
            if (cfg.trace) cfg.trace->push_back(tr);
            if (cfg.on_task) {
                for(auto& c:audit_rows) c.selected=(c.id==selected_candidate);
                if(cfg.diagnostic_candidates) diagnostic_candidates(sol,env,cfg,tr,audit_rows);
                cfg.on_task(tr,audit_rows,sol);
            }
        }
        sol.task_to_server[static_cast<size_t>(jid)] = best_tt.server;
        sol.frequencies[static_cast<size_t>(jid)] = best_tt.f;
        sol.timing[static_cast<size_t>(jid)] = best_tt;


        suffix_prod_new = safe_prod(suffix_prod_new, clamp_prob(best_tt.rel));
    }

    // ============================================================================


    // ============================================================================
    if(cfg.reverse_snapshot) {
        *cfg.reverse_snapshot=sol;
        recompute_solution_stats(*cfg.reverse_snapshot,wf,res,R_req);
    }
    sol.task_order = topo_order_by_planned_start(wf, sol);

    // ============================================================================


    // ============================================================================

    sol.clear_runtime();
    std::vector<ServerTimeline> timelines(res.num_servers());

    for (JobId jid : sol.task_order) {
        size_t j = static_cast<size_t>(jid);
        ServerId vid = sol.task_to_server[j];
        double f = sol.frequencies[j];


        TaskTiming t;
        TimeModelCTM_v1::compute_task_duration(wf, res, jid, vid, f, sol.timing, t);


        Time start = timelines[static_cast<size_t>(vid)].find_idle_slot(t.total_duration, t.start_time);
        Time finish = start + t.total_duration;


        timelines[static_cast<size_t>(vid)].update_idle_slot(start, finish);


        t.start_time = start;
        t.finish_time = finish;
        t.start_of_compute_real = start;
        t.end_processing_time = finish;
        t.scheduled = true;

        EnergyModelDVFS::fill_task_energy(t, res.server(vid));
        ReliabilityModelDVFS::fill_task_reliability(t, res.server(vid));

        sol.timing[j] = t;
    }


    recompute_solution_stats(sol, wf, res, R_req);
}

} // namespace qhh
