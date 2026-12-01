#pragma once
#include <map>
#include <sstream>
#include "qhh/sim/time_model.h"
#include "qhh/sim/reliability_model.h"

// Streaming observer: receives const state; its comparisons never enter MG-DVFS.
struct BetaCandidateAudit {
    std::ofstream& tasks;std::ofstream& candidates;std::ofstream& decisions;
    const qhh::Env& env;std::string dataset,variant;int round;uint64_t seed;bool detailed;
    int n;double e0;double eps=1e-9;
    static void headers(std::ostream& t,std::ostream& c,std::ostream& d) {
        t<<"dataset,round,instance_seed,variant,step,p,task_id,progress,R0,R_req,beta_r,prefix,suffix,other_product,beta_factor,active_factor,exact_bound,beta_bound,raw_active_bound,probability_clipped_bound,effective_bound,clamp_reason,reliability_tolerance,task_R_before,task_R_after,R_before,R_after,task_energy_before,task_energy_after,energy_before,energy_after,delta_E,delta_R,margin_consumed_fraction,cumulative_saving_fraction,margin_status,server_before,server_after,f_before,f_after,server_changed,frequency_changed,retained_original,accepted_new_candidate,selected_candidate,actual_candidate_rows,actual_complete_candidates,diagnostic_candidate_rows\n";
        c<<"dataset,round,instance_seed,variant,step,p,task_id,candidate_id,source,diagnostic_only,server,frequency,gap_id,gap_start,gap_end,duration,start,finish,ready,latest,task_reliability,other_product,candidate_R_G,task_energy,objective,delta_task_energy,exact_bound,beta_bound,effective_bound,reliability_tolerance,pass_exact_strict,pass_beta_strict,pass_exact_tol,pass_beta_tol,pass_active_tol,actual_reliability_check,actual_time_check,diagnostic_time_check,entered_choice,selected,rejection_reason,f_rel_active,f_rel_exact_effective,f_rel_beta_effective,f_rel_exact_raw,f_rel_beta_raw,f_time,not_generated_under_active_boundary,time_bound_epsilon,window_epsilon,frequency_epsilon\n";
        d<<"dataset,round,instance_seed,variant,step,p,task_id,candidate_scope,selected_candidate,selected_server,selected_frequency,selected_energy,best_exact_candidate,best_exact_energy,best_beta_candidate,best_beta_energy,best_beta_minus_exact_energy,beta_additional_exclusions,cheaper_than_selected_failing_active_reliability,actual_rows,diagnostic_rows,original_retained,actual_selection_replay_ok\n";
    }
    static double nan() {return std::numeric_limits<double>::quiet_NaN();}
    static double clipped(double r,double maxr) {return std::min(std::clamp(r,1e-300,1.0),std::clamp(maxr,1e-300,1.0));}
    double min_frequency(int server,int job,double bound) const {
        auto fs=env.res.server(server).freq_levels;fs.push_back(env.res.server(server).f_max_ratio());
        std::sort(fs.begin(),fs.end());
        for(double f:fs) if(qhh::ReliabilityModelDVFS::task_reliability_from_workload(env.wf.job(job),env.res.server(server),f)+eps>=bound)return f;
        return nan();
    }
    void operator()(const qhh::DvfsRefineTrace& tr,const std::vector<qhh::DvfsCandidateTrace>& rows,
                    const qhh::ScheduleSolution& state) {
        const int step=n-tr.p+1;const double other=tr.prefix*tr.suffix,bf=std::pow(tr.beta,tr.p);
        const double exact=env.R_con/std::max(1e-300,other),beta=env.R_con/std::max(1e-300,other*bf);
        const double maxr=env.wf.job(tr.task).R_max;
        struct Boundary {double ef,bf,er,br;};std::map<int,Boundary> boundaries;
        auto prefix=[&](std::ostream& o){o<<dataset<<','<<round<<','<<seed<<','<<variant<<','<<step<<','<<tr.p<<','<<tr.task;};
        auto finite=[](std::ostream& o,double x){if(std::isfinite(x))o<<x;};
        int best_e=-1,best_b=-1,excluded=0,cheaper=0,actual=0,diagnostic=0,complete=0,selected_count=0;
        double energy_e=std::numeric_limits<double>::infinity(),energy_b=energy_e;
        int replay_id=0;double replay_energy=tr.task_energy_before;
        for(const auto& c:rows) {
            if(c.diagnostic_only)++diagnostic;else ++actual;
            if(c.source=="actual" && c.available)++complete;
            if(!c.diagnostic_only && c.source!="original" && c.available && c.energy<replay_energy) {replay_energy=c.energy;replay_id=c.id;}
            if(c.selected)++selected_count;
            double r=c.reliability;
            // Any extra calculation here is labelled diagnostic; no early check is fabricated.
            if(!std::isfinite(r)&&std::isfinite(c.frequency)) r=qhh::ReliabilityModelDVFS::task_reliability_from_workload(env.wf.job(tr.task),env.res.server(c.server),c.frequency);
            int pe=std::isfinite(r)?(r+eps>=exact):-1,pb=std::isfinite(r)?(r+eps>=beta):-1;
            int pa=std::isfinite(r)?(r+eps>=tr.subR):-1,pt=-1;
            if(std::isfinite(c.start)&&std::isfinite(c.finish)) {
                if(c.source=="original") {
                    qhh::TaskTiming tt;qhh::TimeModelCTM_v1::compute_task_duration(env.wf,env.res,tr.task,c.server,c.frequency,state.timing,tt);
                    double latest=env.wf.deadline;
                    for(auto ch:env.wf.job(tr.task).children) {
                        const auto& st=state.timing[ch];double comm=0;
                        if(st.server!=c.server)comm=env.wf.job(ch).in_from_parent.at(tr.task)/std::max(1e-9,std::min(env.res.bandwidth_of_server(c.server),env.res.bandwidth_of_server(st.server)));
                        latest=std::min(latest,st.start_time-comm);
                    }
                    pt=c.start+1e-9>=tt.start_time && c.finish<=latest+1e-9;
                    for(size_t j=0;j<state.timing.size();++j) {const auto& x=state.timing[j];if(int(j)!=tr.task&&x.server==c.server&&x.scheduled&&c.start<x.finish_time-1e-9&&c.finish>x.start_time+1e-9)pt=0;}
                } else pt=c.available?1:((c.reason.rfind("time_",0)==0)?0:-1);
            } else if(c.actual_time_check==0 || c.reason.rfind("time_",0)==0) pt=0;
            if(pt==1 && pe==1 && std::isfinite(c.energy) && c.energy<energy_e) {energy_e=c.energy;best_e=c.id;}
            if(pt==1 && pb==1 && std::isfinite(c.energy) && c.energy<energy_b) {energy_b=c.energy;best_b=c.id;}
            if(pt==1 && pe==1 && pb==0)++excluded;
            if(pt==1 && pa==0 && std::isfinite(c.energy)&&c.energy<tr.task_energy_after)++cheaper;
            if(!detailed)continue;
            if(!boundaries.count(c.server))boundaries[c.server]={min_frequency(c.server,tr.task,clipped(exact,maxr)),min_frequency(c.server,tr.task,clipped(beta,maxr)),min_frequency(c.server,tr.task,exact),min_frequency(c.server,tr.task,beta)};
            auto bd=boundaries[c.server];
            std::string reason=c.reason;
            if(!c.diagnostic_only && c.available) {
                if(c.selected)reason=c.source=="original"?"original_configuration_retained":"selected";
                else if(c.energy==tr.task_energy_after)reason="feasible_tie_kept_earlier";
                else reason="feasible_worse_objective";
            }
            if(c.source!="original"&&pt==0&&pa==0)reason="reliability_and_"+reason;
            if(std::isfinite(c.frequency)&&(!std::isfinite(r)|| (c.available&&!std::isfinite(c.energy))))reason="numerical_anomaly";
            prefix(candidates);candidates<<','<<c.id<<','<<c.source<<','<<c.diagnostic_only<<','<<c.server<<',';
            for(double x:{c.frequency})finite(candidates,x);
            candidates<<','<<c.gap;
            for(double x:{c.gap_start,c.gap_end,c.duration,c.start,c.finish,c.ready,c.latest,r,other,std::isfinite(r)?other*r:nan(),c.energy,c.energy,std::isfinite(c.energy)?c.energy-tr.task_energy_before:nan(),exact,beta,tr.subR,eps}) {candidates<<',';finite(candidates,x);}
            candidates<<','<<(std::isfinite(r)?int(r>=exact):-1)<<','<<(std::isfinite(r)?int(r>=beta):-1)<<','<<pe<<','<<pb<<','<<pa<<','<<c.actual_reliability_check<<','<<c.actual_time_check<<','<<pt<<','<<(!c.diagnostic_only&&c.available)<<','<<c.selected<<','<<reason;
            for(double x:{c.f_rel_active,bd.ef,bd.bf,bd.er,bd.br,c.f_time}) {candidates<<',';finite(candidates,x);}
            const double active=variant=="MGDVFS_beta"?bd.bf:bd.ef;
            candidates<<','<<(c.diagnostic_only&&std::isfinite(c.frequency)&&(!std::isfinite(active)||c.frequency+1e-12<active))<<",1e-9,1e-12,1e-12\n";
        }
        if(replay_id!=tr.selected_candidate || selected_count!=1 || replay_energy!=tr.task_energy_after)throw std::runtime_error("candidate selection replay mismatch");
        prefix(decisions);decisions<<','<<(detailed?"actual_plus_two_rule_diagnostics":"actual_only")<<','<<tr.selected_candidate<<','<<tr.server_after<<','<<tr.frequency_after<<','<<tr.task_energy_after<<','<<best_e<<',';finite(decisions,energy_e);decisions<<','<<best_b<<',';finite(decisions,energy_b);decisions<<',';finite(decisions,(best_e>=0&&best_b>=0)?energy_b-energy_e:nan());
        decisions<<','<<excluded<<','<<cheaper<<','<<actual<<','<<diagnostic<<','<<(tr.selected_candidate==0)<<",1\n";
        std::string clamp="none";
        if(tr.raw_bound!=tr.before_probability_clip)clamp="probability_clamp";
        if(tr.before_probability_clip!=tr.subR)clamp=clamp=="none"?"job_Rmax_cap":clamp+"+job_Rmax_cap";
        const double margin=tr.R0-env.R_con;
        prefix(tasks);tasks<<','<<double(step)/n<<','<<tr.R0<<','<<env.R_con<<','<<tr.beta<<','<<tr.prefix<<','<<tr.suffix<<','<<other<<','<<bf<<','<<tr.factor<<','<<exact<<','<<beta<<','<<tr.raw_bound<<','<<tr.before_probability_clip<<','<<tr.subR<<','<<clamp<<','<<eps<<','<<tr.task_reliability_before<<','<<tr.task_reliability_after<<','<<tr.reliability_before<<','<<tr.reliability_after<<','<<tr.task_energy_before<<','<<tr.task_energy_after<<','<<tr.energy_before<<','<<tr.energy_after<<','<<tr.energy_before-tr.energy_after<<','<<tr.reliability_before-tr.reliability_after<<',';
        if(margin>1e-12)tasks<<(tr.R0-tr.reliability_after)/margin;
        tasks<<','<<(e0>1e-12?(e0-tr.energy_after)/e0:0)<<','<<(margin>1e-12?"ok":"initial_margin_too_small")<<','<<tr.server_before<<','<<tr.server_after<<','<<tr.frequency_before<<','<<tr.frequency_after<<','<<(tr.server_before!=tr.server_after)<<','<<(tr.frequency_before!=tr.frequency_after)<<','<<(tr.selected_candidate==0)<<','<<(tr.selected_candidate!=0)<<','<<tr.selected_candidate<<','<<actual<<','<<complete<<','<<diagnostic<<'\n';
    }
};
