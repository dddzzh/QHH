// Included inside the refiner's anonymous namespace. No audit result enters selection.
struct ActualCandidateGuard {
    std::vector<DvfsCandidateTrace>* out;
    DvfsCandidateTrace row;
    ActualCandidateGuard(std::vector<DvfsCandidateTrace>* target, ServerId server, int gap,
                         double gs, double ge, double ready, double latest, double fmin)
        : out(target) {
        row.id = target ? static_cast<int>(target->size()) : -1;
        row.server=server;row.gap=gap;row.gap_start=gs;row.gap_end=ge;
        row.ready=ready;row.latest=latest;row.f_rel_active=fmin;
        row.actual_reliability_check=1;
    }
    ~ActualCandidateGuard() { if(out) out->push_back(row); }
};

static void audit_server_gate(std::vector<DvfsCandidateTrace>* out, const Server& server,
                              const Job& job, bool reliability_ok, const char* reason,
                              double latest=std::numeric_limits<double>::quiet_NaN()) {
    if(!out) return;
    DvfsCandidateTrace c;c.id=static_cast<int>(out->size());c.server=server.id;
    c.source="actual_server_gate";c.frequency=server.f_max_ratio();
    c.reliability=ReliabilityModelDVFS::task_reliability_from_workload(job,server,c.frequency);
    c.actual_reliability_check=reliability_ok?1:0;
    c.actual_time_check=reliability_ok?0:-1;c.latest=latest;c.reason=reason;
    out->push_back(c);
}

static void diagnostic_candidates(const ScheduleSolution& sol,const Env& env,
                                  const DvfsRefineLSConfig& cfg,const DvfsRefineTrace& tr,
                                  std::vector<DvfsCandidateTrace>& out) {
    const auto& wf=env.wf;const auto& res=env.res;const auto& job=wf.job(tr.task);
    const double other=tr.prefix*tr.suffix;
    const double bf=std::pow(tr.beta,tr.p);
    for(bool beta : {false,true}) {
        double raw=env.R_con/std::max(1e-300,other*(beta?bf:1.0));
        const double bound=std::min(std::max(1e-300,std::min(1.0,raw)),clamp_prob(job.R_max));
        const std::string source=beta?"diagnostic_beta":"diagnostic_exact";
        for(const auto& server:res.servers) {
            if(!cfg.allow_server_change && server.id!=sol.task_to_server[tr.task]) continue;
            auto fs=get_freqs_asc_with_fmax(server);
            double f0=std::numeric_limits<double>::quiet_NaN();
            if(!find_min_freq_meet_rel(job,server,fs,bound,cfg.rel_eps,f0)) {
                DvfsCandidateTrace c;c.id=static_cast<int>(out.size());c.server=server.id;
                c.source=source;c.diagnostic_only=true;c.frequency=server.f_max_ratio();
                c.reliability=ReliabilityModelDVFS::task_reliability_from_workload(job,server,c.frequency);
                c.reason="reliability_no_frequency";out.push_back(c);continue;
            }
            const Time rt=rt_bound_for_server(wf,res,sol,tr.task,server.id,wf.deadline);
            if(!(rt>0) && std::isfinite(rt)) {
                DvfsCandidateTrace c;c.id=static_cast<int>(out.size());c.server=server.id;
                c.source=source;c.diagnostic_only=true;c.f_rel_active=f0;c.latest=rt;
                c.reason="time_nonpositive_latest";out.push_back(c);continue;
            }
            std::vector<Interval> intervals;std::vector<std::pair<Time,Time>> gaps;
            if(cfg.enable_multigap) {collect_intervals_on_server_excluding(sol,server.id,tr.task,intervals);build_gaps_from_intervals(intervals,rt,gaps);}
            else gaps.push_back({0,rt});
            TaskTiming hi,lo;
            TimeModelCTM_v1::compute_task_duration(wf,res,tr.task,server.id,server.f_max_ratio(),sol.timing,hi);
            TimeModelCTM_v1::compute_task_duration(wf,res,tr.task,server.id,f0,sol.timing,lo);
            for(size_t g=0;g<gaps.size();++g) {
                DvfsCandidateTrace c;c.id=static_cast<int>(out.size());c.server=server.id;c.gap=int(g);
                c.source=source;c.diagnostic_only=true;c.f_rel_active=f0;
                c.gap_start=gaps[g].first;c.gap_end=gaps[g].second;c.ready=hi.start_time;
                c.latest=std::min(rt,c.gap_end);
                const double est=std::max(c.ready,c.gap_start),window=c.latest-est;
                bool unbounded=!std::isfinite(c.latest),right=false;
                if(!(window>1e-12)) {c.reason="time_no_positive_window";out.push_back(c);continue;}
                c.f_time=hi.proc_time*server.f_max_ratio()/std::max(1e-12,window);
                if(!unbounded && window+1e-12>=lo.proc_time) {c.frequency=f0;right=true;}
                else if(window+1e-12>=hi.proc_time) {
                    if(!snap_freq_ge(fs,std::max(f0,c.f_time),c.frequency)) {c.reason="frequency_snap_failed";out.push_back(c);continue;}
                } else {c.reason="time_insufficient_at_fmax";out.push_back(c);continue;}
                TaskTiming tt;TimeModelCTM_v1::compute_task_duration(wf,res,tr.task,server.id,c.frequency,sol.timing,tt);
                c.duration=tt.proc_time;c.start=right?c.latest-c.duration:est;c.finish=c.start+c.duration;
                c.reliability=ReliabilityModelDVFS::task_reliability_from_workload(job,server,c.frequency);
                EnergyModelDVFS::fill_task_energy(tt,server);c.energy=tt.energy;
                if(right && c.start+1e-9<est) c.reason="time_right_alignment_before_ready";
                else if(!right && !unbounded && c.finish>c.latest+1e-9) c.reason="time_after_latest";
                else if(c.start<c.gap_start-1e-9) c.reason="time_before_gap";
                else if(c.finish>c.gap_end+1e-9 && std::isfinite(c.gap_end)) c.reason="time_after_gap";
                else {c.available=true;c.reason="diagnostic_feasible";}
                out.push_back(c);
            }
        }
    }
}
