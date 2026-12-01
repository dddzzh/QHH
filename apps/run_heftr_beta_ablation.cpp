#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <ctime>
#endif
#include "qhh/algo/heft_r.h"
#include "qhh/algo/deadline.h"
#include "qhh/algo/distribution_of_deadline.h"
#include "qhh/algo/dvfs_refine_local_search.h"
#include "qhh/env/env_factory.h"
#include "qhh/run/paper_settings.h"
#include "qhh/sim/reliability_model.h"
#include "qhh/sim/simulator.h"
#include "beta_candidate_audit.h"

namespace fs = std::filesystem;
double cpu_seconds() {
#ifdef _WIN32
    FILETIME c,e,k,u;
    if (!GetProcessTimes(GetCurrentProcess(),&c,&e,&k,&u)) throw std::runtime_error("GetProcessTimes");
    ULARGE_INTEGER a,b; a.LowPart=k.dwLowDateTime;a.HighPart=k.dwHighDateTime;
    b.LowPart=u.dwLowDateTime;b.HighPart=u.dwHighDateTime;
    return (a.QuadPart+b.QuadPart)*1e-7;
#else
    return double(std::clock())/CLOCKS_PER_SEC;
#endif
}
std::ofstream output(const fs::path& p) {
    std::ofstream f(p); if(!f) throw std::runtime_error("cannot write "+p.string());
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f << std::setprecision(17); return f;
}
void require(bool ok,const std::string& what) {if(!ok) throw std::runtime_error(what);}
bool close(double a,double b) {return std::abs(a-b)<=1e-9*std::max({1.0,std::abs(a),std::abs(b)});}
void same(const qhh::ScheduleSolution& a,const qhh::ScheduleSolution& b) {
    require(a.task_order==b.task_order && a.task_to_server==b.task_to_server && a.frequencies==b.frequencies,"non-reproducible configuration");
    require(a.energy_total==b.energy_total && a.R_G==b.R_G && a.makespan==b.makespan,"non-reproducible evaluation");
    for(size_t j=0;j<a.num_jobs();++j)require(a.timing[j].start_time==b.timing[j].start_time&&a.timing[j].finish_time==b.timing[j].finish_time&&a.timing[j].energy==b.timing[j].energy&&a.timing[j].rel==b.timing[j].rel,"non-reproducible task timing");
}
void validate(const qhh::Env& env,const qhh::ScheduleSolution& s, bool use_idle_insertion = true) {
    auto copy=s; qhh::SimulatorCTM_v1 sim; sim.simulate(copy,env.wf,env.res,use_idle_insertion);
    require(close(copy.energy_total,s.energy_total)&&close(copy.R_G,s.R_G)&&close(copy.makespan,s.makespan),"public simulator mismatch");
    std::vector<int> pos(s.num_jobs(),-1);
    for(size_t p=0;p<s.task_order.size();++p) {auto j=s.task_order[p];require(pos.at(j)==-1,"duplicate task");pos[j]=int(p);}
    for(size_t j=0;j<s.num_jobs();++j) {
        require(s.timing[j].scheduled && pos[j]>=0,"missing task");
        for(auto p:env.wf.job(j).parents) require(pos[p]<pos[j],"non-topological order");
    }
    for(const auto& server:env.res.servers) {
        std::vector<std::pair<double,double>> iv;
        for(auto& t:s.timing) if(t.server==server.id) iv.push_back({t.start_time,t.finish_time});
        std::sort(iv.begin(),iv.end());
        for(size_t i=1;i<iv.size();++i) require(iv[i].first>=iv[i-1].second-1e-8,"server overlap");
    }
}
void schedule(const fs::path& path,const qhh::ScheduleSolution& s) {
    auto f=output(path);f<<"position,task,server,frequency,start,finish,energy,reliability\n";
    for(size_t p=0;p<s.task_order.size();++p) {auto j=s.task_order[p];const auto& t=s.timing[j];
        f<<p+1<<','<<j<<','<<t.server<<','<<t.f<<','<<t.start_time<<','<<t.finish_time<<','<<t.energy<<','<<t.rel<<'\n';}
}

void run_reliability_sweep(const fs::path& dir, int rounds,
                           const std::vector<std::string>& datasets) {
    constexpr double base_ratio = 0.93;
    constexpr double tolerance = 1e-12;
    require(!fs::exists(dir / "runs.csv"), "output already exists; choose a new --out directory");
    fs::create_directories(dir);
    auto runs = output(dir / "runs.csv");
    runs << "dataset,round,instance_seed,Rr,R_max,R_req,deadline,initial_R,beta_r,"
            "R_beta,meets_beta,R_no_beta,meets_no_beta\n";

    for (const auto& dataset : datasets) {
        for (int round = 0; round < rounds; ++round) {
            qhh::EnvConfig config;
            config.dax_path = (fs::path("data") / (dataset + ".xml")).string();
            config.numMobileDevices = 0;
            config.numEdgeServers = 20;
            config.numCenterServers = 8;
            config.step = 0.1;
            config.Rr = base_ratio;
            config.deadline_relax = 1.5;
            config.seed = 123 + uint64_t(round) * 9973;
            auto env = qhh::create_env(config);
            // Keep the deadline and sub-deadlines from the 0.93 reference across the sweep.
            auto reference = qhh::calculate_global_deadline_from_heft(env, config.deadline_relax);
            qhh::distribute_sub_deadlines_IEE_pure(env, reference.second, nullptr, false);

            for (const double ratio : {base_ratio, 0.95, 0.97, 0.99}) {
                env.R_con = ratio * env.wf.R_max;
                const auto initial = ratio == base_ratio ? reference.second : qhh::HEFT_R(env);
                auto with_beta = initial;
                auto without_beta = initial;
                qhh::DvfsRefineLSConfig config_without_beta;
                config_without_beta.use_beta_factor = false;
                qhh::dvfs_refine_local_search(with_beta, env);
                qhh::dvfs_refine_local_search(without_beta, env, config_without_beta);
                validate(env, with_beta);
                validate(env, without_beta);

                const double beta = initial.R_G > env.R_con + 1e-15
                    ? std::pow(env.R_con / initial.R_G, 1.0 / initial.num_jobs())
                    : 1.0;
                const bool meets_beta = with_beta.R_G >= env.R_con - tolerance;
                const bool meets_no_beta = without_beta.R_G >= env.R_con - tolerance;
                runs << dataset << ',' << round + 1 << ',' << config.seed << ',' << ratio
                     << ',' << env.wf.R_max << ',' << env.R_con << ',' << env.wf.deadline
                     << ',' << initial.R_G << ',' << beta << ',' << with_beta.R_G
                     << ',' << meets_beta << ',' << without_beta.R_G << ',' << meets_no_beta << '\n';
            }
            runs.flush();
            std::cout << dataset << ' ' << round + 1 << '/' << rounds << std::endl;
        }
    }
}

qhh::ScheduleSolution uasa_upward_rank(qhh::Env& env) {
    static const qhh::PaperSettings paper_config;
    qhh::ScheduleSolution solution(env.wf.num_jobs());
    solution.task_order = env.wf.topological_order();
    std::stable_sort(solution.task_order.begin(), solution.task_order.end(), [&](qhh::JobId a, qhh::JobId b) {
        return env.wf.job(a).upward_rank > env.wf.job(b).upward_rank;
    });
    qhh::SelectServerWithScoreQTable selector(paper_config.qhh_func_selector_k,
                                              paper_config.qhh_func_selector_u0,
                                              paper_config.qhh_func_alpha_scale,
                                              paper_config.qhh_func_selector_urgency_alpha);
    selector.run(solution, env.wf, env.res, env.R_con, paper_config.qhh_func_default_score_func);
    return solution;
}

void run_beta_release(const fs::path& dir, int rounds,
                      const std::vector<std::string>& datasets,
                      const std::vector<double>& exponent_scales, double lambda_scale,
                      bool verify, bool write_task_trace, bool allow_server_change, int seed_offset,
                      bool slack_sweep, bool rr_sweep, bool use_uasa_rank) {
    require(!fs::exists(dir / "runs.csv"), "output already exists; choose a new --out directory");
    fs::create_directories(dir);
    auto runs = output(dir / "runs.csv");
    runs << "dataset,tasks,round,instance_seed,exponent_scale,alpha,Rr,R_req,deadline,"
            "initial_energy,initial_R,initial_makespan,early_tasks,early_energy,early_R,"
            "early_margin_used_fraction,energy,R_G,makespan,feasible_reliability,feasible_deadline,"
            "lambda_scale,lambda_max_min,lambda_max_max,R_max,allow_server_change,"
            "target_slack_per_task,initial_slack_per_task,late_frequency_reductions,initial_constructor\n";
    std::ofstream task_trace;
    if (write_task_trace) {
        task_trace = output(dir / "task_trace.csv");
        task_trace << "dataset,instance_seed,exponent_scale,step,task_id,R_after,energy_after,"
                      "task_energy_before,task_energy_after,server_before,server_after,f_before,f_after,"
                      "target_slack_per_task,Rr\n";
    }

    constexpr double tolerance = 1e-12;
    std::vector<std::pair<double, double>> targets{{0.93, 0.0}};
    if (slack_sweep) {
        for (const double slack : {4e-5, 8e-5, 1.2e-4}) targets.emplace_back(0.93, slack);
    }
    if (rr_sweep) {
        targets.clear();
        for (int percent = 85; percent <= 99; percent += 2) targets.emplace_back(percent / 100.0, 0.0);
    }
    for (const auto& dataset : datasets) {
        for (int round = 0; round < rounds; ++round) {
            qhh::EnvConfig config;
            config.dax_path = (fs::path("data") / (dataset + ".xml")).string();
            config.numMobileDevices = 0;
            config.numEdgeServers = 20;
            config.numCenterServers = 8;
            config.step = 0.1;
            config.Rr = 0.93;
            config.deadline_relax = 1.5;
            config.seed = 123 + (uint64_t(round) + uint64_t(seed_offset)) * 9973;
            auto env = qhh::create_env_ready(config);
            if (lambda_scale != 1.0) {
                // Keep the reference deadlines fixed when stressing the reliability model.
                for (auto& server : env.res.servers) {
                    server.rel.lambda_max *= lambda_scale;
                }
                qhh::ReliabilityModelDVFS::fill_workflow_Rmin_Rmax(env.wf, env.res);
                env.R_con = config.Rr * env.wf.R_max;
            }
            const auto server_lambda_less = [](const auto& a, const auto& b) {
                return a.rel.lambda_max < b.rel.lambda_max;
            };
            const auto lambda_range = std::minmax_element(env.res.servers.begin(), env.res.servers.end(),
                                                          server_lambda_less);
            const auto nominal_initial = use_uasa_rank ? uasa_upward_rank(env) : qhh::HEFT_R(env);
            require(close(env.R_con, config.Rr * env.wf.R_max), "reliability mode mismatch");

            for (const auto& [ratio, slack_per_task] : targets) {
                env.R_con = ratio * env.wf.R_max;
                const auto initial = ratio == config.Rr ? nominal_initial
                    : (use_uasa_rank ? uasa_upward_rank(env) : qhh::HEFT_R(env));
                validate(env, initial, use_uasa_rank);
                if (slack_per_task > 0.0) {
                    env.R_con = initial.R_G * std::exp(-double(initial.num_jobs()) * slack_per_task);
                }
                const double effective_ratio = slack_per_task == 0.0 ? ratio : env.R_con / env.wf.R_max;
                const double margin = std::log(initial.R_G) - std::log(env.R_con);
                if (slack_per_task > 0.0) {
                    require(std::abs(margin / initial.num_jobs() - slack_per_task) <= 1e-12,
                            "matched slack does not reproduce the requested value");
                }
                for (const double scale : exponent_scales) {
                    auto solution = initial;
                    std::vector<qhh::DvfsRefineTrace> trace;
                    qhh::DvfsRefineLSConfig refine;
                    refine.allow_server_change = allow_server_change;
                    refine.use_beta_factor = scale > 0;
                    refine.beta_exponent_scale = scale;
                    refine.trace = &trace;
                    qhh::dvfs_refine_local_search(solution, env, refine);
                    validate(env, solution);
                    if (!allow_server_change) {
                        require(solution.task_to_server == initial.task_to_server, "fixed-server mapping changed");
                    }
                    require(!trace.empty() && trace.size() == initial.num_jobs(), "incomplete task trace");
                    for (const auto& step : trace) {
                        require(close(step.factor, std::pow(step.beta, scale * step.p)), "wrong beta factor");
                    }
                    if (verify) {
                        auto repeated = initial;
                        refine.trace = nullptr;
                        qhh::dvfs_refine_local_search(repeated, env, refine);
                        same(solution, repeated);
                        if (scale == 1 && allow_server_change) {
                            auto original = initial;
                            qhh::dvfs_refine_local_search(original, env);
                            same(solution, original);
                        }
                    }

                    const auto early_tasks = (trace.size() + 4) / 5;
                    const auto& early = trace[early_tasks - 1];
                    const auto late_frequency_reductions = std::count_if(
                        trace.begin() + early_tasks, trace.end(), [](const auto& step) {
                            return step.frequency_after < step.frequency_before - 1e-12;
                        });
                    if (write_task_trace) {
                        for (size_t j = 0; j < trace.size(); ++j) {
                            const auto& step = trace[j];
                            task_trace << dataset << ',' << config.seed << ',' << scale << ',' << j+1
                                       << ',' << step.task << ',' << step.reliability_after << ',' << step.energy_after
                                       << ',' << step.task_energy_before << ',' << step.task_energy_after
                                       << ',' << step.server_before << ',' << step.server_after
                                       << ',' << step.frequency_before << ',' << step.frequency_after
                                       << ',' << slack_per_task << ',' << effective_ratio << '\n';
                        }
                    }
                    const double margin_used = margin > tolerance
                        ? (std::log(initial.R_G) - std::log(early.reliability_after)) / margin
                        : std::numeric_limits<double>::quiet_NaN();
                    runs << dataset << ',' << trace.size() << ',' << round + 1 << ',' << config.seed
                         << ',' << scale << ',' << config.deadline_relax << ',' << effective_ratio
                         << ',' << env.R_con << ',' << env.wf.deadline << ',' << initial.energy_total
                         << ',' << initial.R_G << ',' << initial.makespan << ',' << early_tasks
                         << ',' << early.energy_after << ',' << early.reliability_after << ',' << margin_used
                         << ',' << solution.energy_total << ',' << solution.R_G << ',' << solution.makespan
                         << ',' << (solution.R_G >= env.R_con - tolerance)
                         << ',' << (solution.makespan <= env.wf.deadline + tolerance)
                         << ',' << lambda_scale << ',' << lambda_range.first->rel.lambda_max
                         << ',' << lambda_range.second->rel.lambda_max << ',' << env.wf.R_max
                         << ',' << allow_server_change << ',' << slack_per_task
                         << ',' << margin / initial.num_jobs() << ',' << late_frequency_reductions
                         << ',' << (use_uasa_rank ? "UASA_UPRANK" : "HEFT_R") << '\n';
                }
            }
            runs.flush();
            std::cout << dataset << ' ' << round + 1 << '/' << rounds << std::endl;
        }
    }
}

int main(int argc,char** argv) {try {
    fs::path dir;
    int rounds=20;std::string only;bool verify=false;bool reliability_sweep=false;bool beta_release=false;
    bool beta_pair = false;
    bool write_task_trace = false;
    bool slack_sweep = false;
    bool rr_sweep = false;
    bool use_uasa_rank = false;
    bool allow_server_change = true;
    int seed_offset = 20;
    double lambda_scale = 1.0;
    for(int i=1;i<argc;++i) {std::string a=argv[i];
        if(a=="--out"&&i+1<argc) dir=argv[++i];
        else if(a=="--rounds"&&i+1<argc) rounds=std::stoi(argv[++i]);
        else if(a=="--dataset"&&i+1<argc) only=argv[++i];
        else if(a=="--verify") verify=true;
        else if(a=="--reliability-sweep") reliability_sweep=true;
        else if(a=="--beta-release") beta_release=true;
        else if(a=="--beta-pair") beta_pair=true;
        else if(a=="--task-trace") write_task_trace=true;
        else if(a=="--slack-sweep") slack_sweep=true;
        else if(a=="--rr-sweep") rr_sweep=true;
        else if(a=="--uasa-rank") use_uasa_rank=true;
        else if(a=="--fixed-server") allow_server_change=false;
        else if(a=="--seed-offset"&&i+1<argc) seed_offset=std::stoi(argv[++i]);
        else if(a=="--lambda-scale"&&i+1<argc) lambda_scale=std::stod(argv[++i]);
        else throw std::runtime_error("unknown argument "+a);
    }
    require(rounds>0,"rounds must be positive");
    require(!beta_pair || beta_release, "--beta-pair requires --beta-release");
    require(!write_task_trace || beta_release, "--task-trace requires --beta-release");
    require(!slack_sweep || beta_release, "--slack-sweep requires --beta-release");
    require(!rr_sweep || beta_release, "--rr-sweep requires --beta-release");
    require(!use_uasa_rank || beta_release, "--uasa-rank requires --beta-release");
    require(!(slack_sweep && rr_sweep), "choose either --slack-sweep or --rr-sweep");
    require(seed_offset >= 0, "--seed-offset must be nonnegative");
    require(beta_release || (allow_server_change && seed_offset == 20),
            "--fixed-server and --seed-offset require --beta-release");
    require(std::isfinite(lambda_scale) && lambda_scale > 0.0, "--lambda-scale must be finite and positive");
    require(lambda_scale == 1.0 || beta_release, "--lambda-scale requires --beta-release");
    require(!(reliability_sweep && beta_release), "choose one beta experiment mode");
    if(dir.empty() && beta_release) dir="results/response/beta_release";
    if(dir.empty()) dir=reliability_sweep ? "results/response/beta_reliability_sweep"
                                         : "results/response/beta_factor_heftr_process_20261120";
    std::vector<std::string> datasets={"CyberShake_100","CyberShake_1000","Epigenomics_100","Epigenomics_997","Inspiral_100","Inspiral_1000","Montage_100","Montage_1000","Sipht_100","Sipht_1000"};
    if(!only.empty()) datasets={only};
    if(beta_release) {
        const auto scales = beta_pair ? std::vector<double>{0.0, 1.0} : std::vector<double>{0.0, 0.5, 1.0};
        run_beta_release(dir, rounds, datasets, scales, lambda_scale, verify, write_task_trace,
                         allow_server_change, seed_offset, slack_sweep, rr_sweep, use_uasa_rank);
        return 0;
    }
    if(reliability_sweep) {
        require(!verify,"--verify is only supported for the detailed process experiment");
        run_reliability_sweep(dir, rounds, datasets);
        return 0;
    }
    require(!fs::exists(dir/"runs.csv"),"output already exists; choose a new --out directory");
    fs::create_directories(dir/"schedules");fs::create_directories(dir/"instances");
    auto runs=output(dir/"runs.csv"),trace=output(dir/"task_trace.csv"),candidates=output(dir/"candidate_trace.csv"),decisions=output(dir/"decision_summary.csv"),realign=output(dir/"realignment_checks.csv"),instances=output(dir/"instance_manifest.csv");
    const std::string runs_header="dataset,tasks,servers,round,instance_seed,algorithm_seed,variant,alpha,Rr,R_req,deadline,initial_energy,initial_R,initial_makespan,energy,R_G,makespan,feasible_reliability,feasible_deadline,feasible,refine_cpu_sec,refine_wall_sec,heftr_cpu_sec,heftr_wall_sec,passes,changed_tasks,mean_frequency,status,reliability_mode,R_max,R0,beta_r,trace_enabled,candidate_trace_enabled,untraced_cpu_sec,untraced_wall_sec,error_message";
    runs<<runs_header<<'\n';
    auto failed_input=[&](const std::string& ds,int round,uint64_t seed,const std::string& status,std::string error,const qhh::Env* env){
        for(char& c:error)if(c==','||c=='\n'||c=='\r')c=';';
        for(const std::string variant:{"MGDVFS_beta","MGDVFS_noBeta"}) {
            std::map<std::string,std::string> values={{"dataset",ds},{"round",std::to_string(round)},{"instance_seed",std::to_string(seed)},{"variant",variant},{"alpha","1.5"},{"Rr","0.93"},{"reliability_mode","relative_to_rmax"},{"status",status},{"error_message",error},{"feasible","0"},{"feasible_reliability","0"},{"feasible_deadline","0"},{"trace_enabled","1"}};
            if(env) {values["R_max"]=std::to_string(env->wf.R_max);values["R_req"]=std::to_string(env->R_con);}
            std::istringstream names(runs_header);std::string name;bool first=true;
            while(std::getline(names,name,',')){if(!first)runs<<',';first=false;runs<<values[name];}runs<<'\n';
        }runs.flush();
    };
    BetaCandidateAudit::headers(trace,candidates,decisions);
    realign<<"dataset,round,instance_seed,variant,reverse_energy,final_energy,reverse_R,final_R,reverse_makespan,final_makespan,mapping_changes,frequency_changes,time_changes,energy_changes,reliability_changes,order_changed\n";
    instances<<"dataset,round,instance_seed,reliability_mode,Rr,R_max,R_req,R0,beta_r,deadline,initial_energy,initial_makespan\n";
    int done=0;
    for(const auto& ds:datasets) for(int r=0;r<rounds;++r) {
        const uint64_t seed=123+uint64_t(r)*9973;
        qhh::EnvConfig ec;ec.dax_path=(fs::path("data")/(ds+".xml")).string();
        ec.numMobileDevices=0;ec.numEdgeServers=20;ec.numCenterServers=8;
        ec.step=.1;ec.Rr=.93;ec.deadline_relax=1.5;ec.seed=seed;
        qhh::Env env;
        try {env=qhh::create_env_ready(ec);}catch(const std::exception& e){failed_input(ds,r+1,seed,"input_generation_error",e.what(),nullptr);done+=2;continue;}
        auto w=std::chrono::steady_clock::now();double c=cpu_seconds();
        qhh::ScheduleSolution initial;
        try {initial=qhh::HEFT_R(env);}catch(const std::exception& e){failed_input(ds,r+1,seed,"no_feasible_input",e.what(),&env);done+=2;continue;}
        double hc=cpu_seconds()-c,hw=std::chrono::duration<double>(std::chrono::steady_clock::now()-w).count();
        const std::string key=ds+"_r"+std::to_string(r+1)+"_s"+std::to_string(seed);
        require(close(env.R_con,.93*env.wf.R_max),"reliability mode mismatch");
        const double beta_r=initial.R_G>env.R_con+1e-15?std::pow(env.R_con/initial.R_G,1./initial.num_jobs()):1.;
        instances<<ds<<','<<r+1<<','<<seed<<",relative_to_rmax,0.93,"<<env.wf.R_max<<','<<env.R_con<<','<<initial.R_G<<','<<beta_r<<','<<env.wf.deadline<<','<<initial.energy_total<<','<<initial.makespan<<'\n';
        schedule(dir/"schedules"/(key+"_HEFTR.csv"),initial);
        auto inputs=output(dir/"instances"/(key+".txt"));
        inputs<<"R_req "<<env.R_con<<" deadline "<<env.wf.deadline<<"\n";
        for(auto& s:env.res.servers) {inputs<<"server "<<s.id<<' '<<s.power.P_ind<<' '<<s.power.C_ef<<' '<<s.power.mu<<' '<<s.rel.lambda_max<<' '<<s.rel.f_max<<' '<<s.S<<' '<<s.time_factor<<' '<<env.res.bandwidth_of_server(s.id);for(auto f:s.freq_levels)inputs<<' '<<f;inputs<<'\n';}
        for(size_t j=0;j<env.wf.num_jobs();++j) {auto& job=env.wf.job(j);inputs<<"task "<<j<<' '<<job.workload<<' '<<job.sub_deadline<<' '<<job.R_max;for(auto t:job.exec_time_fmax_by_server)inputs<<' '<<t;inputs<<'\n';for(auto p:job.parents)inputs<<"edge "<<p<<' '<<j<<' '<<job.in_from_parent.at(p)<<'\n';}
        // Alternate order across pairs to reduce systematic timing-order bias.
        for(int v=0;v<2;++v) {
            const bool beta=((v+r)%2==0);const std::string name=beta?"MGDVFS_beta":"MGDVFS_noBeta";
            auto sol=initial;std::vector<qhh::DvfsRefineTrace> records;
            qhh::ScheduleSolution reverse;
            const bool detailed=r==0&&(ds=="CyberShake_100"||ds=="Inspiral_1000"||ds=="Epigenomics_997");
            BetaCandidateAudit observer{trace,candidates,decisions,env,ds,name,r+1,seed,detailed,int(initial.num_jobs()),initial.energy_total};
            qhh::DvfsRefineLSConfig cfg;cfg.use_beta_factor=beta;cfg.trace=&records;
            cfg.on_task=std::ref(observer);cfg.diagnostic_candidates=detailed;cfg.reverse_snapshot=&reverse;
            w=std::chrono::steady_clock::now();c=cpu_seconds();
            std::string status="ok",error;
            try {qhh::dvfs_refine_local_search(sol,env,cfg);} catch(const std::exception& e) {status="error";error=e.what();std::replace(error.begin(),error.end(),',',';');std::cerr<<key<<' '<<name<<": "<<e.what()<<'\n';}
            double cpu=cpu_seconds()-c,wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-w).count();
            double untraced_cpu=0,untraced_wall=0;
            try {if(status=="ok") {
                validate(env,sol);require(records.size()==env.wf.num_jobs(),"incomplete task trace");
                for(size_t j=0;j<records.size();++j) {auto& t=records[j];require(t.p==int(records.size()-j),"wrong scan position");require(close(t.factor,beta?std::pow(t.beta,t.p):1),"wrong beta factor");}
                require(close(records.back().energy_after,sol.energy_total)&&close(records.back().reliability_after,sol.R_G),"trace/final mismatch");
                if(verify) {auto rep=initial;qhh::DvfsRefineLSConfig rc;rc.use_beta_factor=beta;
                    auto uw=std::chrono::steady_clock::now();double uc=cpu_seconds();
                    qhh::dvfs_refine_local_search(rep,env,rc);
                    untraced_cpu=cpu_seconds()-uc;untraced_wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-uw).count();same(sol,rep);
                    if(beta) {auto def=initial;qhh::dvfs_refine_local_search(def,env);same(sol,def);}}
            }}catch(const std::exception& e){status="validation_error";error=e.what();std::replace(error.begin(),error.end(),',',';');}
            int changed=0;for(auto& t:records)changed+=t.configuration_changed;
            double freq=0;for(auto f:sol.frequencies)freq+=f;freq/=sol.num_jobs();
            const bool okR=status=="ok"&&sol.R_G>=env.R_con-1e-12,okD=status=="ok"&&sol.makespan<=env.wf.deadline+1e-12;
            runs<<ds<<','<<sol.num_jobs()<<",28,"<<r+1<<','<<seed<<",,"<<name<<",1.5,0.93,"<<env.R_con<<','<<env.wf.deadline<<','<<initial.energy_total<<','<<initial.R_G<<','<<initial.makespan<<','<<sol.energy_total<<','<<sol.R_G<<','<<sol.makespan<<','<<okR<<','<<okD<<','<<(okR&&okD)<<','<<cpu<<','<<wall<<','<<hc<<','<<hw<<",1,"<<changed<<','<<freq<<','<<status<<",relative_to_rmax,"<<env.wf.R_max<<','<<initial.R_G<<','<<beta_r<<",1,"<<detailed<<','<<untraced_cpu<<','<<untraced_wall<<','<<error<<'\n';
            if(!reverse.task_order.empty()) {
                int mc=0,fc=0,tc=0,ecount=0,rcount=0;
                for(size_t j=0;j<sol.num_jobs();++j){mc+=reverse.task_to_server[j]!=sol.task_to_server[j];fc+=reverse.frequencies[j]!=sol.frequencies[j];tc+=reverse.timing[j].start_time!=sol.timing[j].start_time||reverse.timing[j].finish_time!=sol.timing[j].finish_time;ecount+=reverse.timing[j].energy!=sol.timing[j].energy;rcount+=reverse.timing[j].rel!=sol.timing[j].rel;}
                realign<<ds<<','<<r+1<<','<<seed<<','<<name<<','<<reverse.energy_total<<','<<sol.energy_total<<','<<reverse.R_G<<','<<sol.R_G<<','<<reverse.makespan<<','<<sol.makespan<<','<<mc<<','<<fc<<','<<tc<<','<<ecount<<','<<rcount<<','<<(reverse.task_order!=sol.task_order)<<'\n';
                schedule(dir/"schedules"/(key+"_"+name+"_reverse.csv"),reverse);
            }
            schedule(dir/"schedules"/(key+"_"+name+".csv"),sol);
            runs.flush();trace.flush();
            std::cout<<"["<<++done<<'/'<<datasets.size()*rounds*2<<"] "<<key<<' '<<name<<" E="<<sol.energy_total<<" R="<<sol.R_G<<" feasible="<<(okR&&okD)<<std::endl;
        }
    }
    return 0;
}catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<std::endl;return 1;}}
