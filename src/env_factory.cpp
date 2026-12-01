#include "qhh/env/env_factory.h"

#include <filesystem>
#include <limits>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <array>
#include <random>
#include <stdexcept>

#include "qhh/io/dax_reader.h"
#include "qhh/model/resource_factory.h"
#include "qhh/sim/reliability_model.h"
#include "qhh/algo/deadline_preparer.h"

namespace fs = std::filesystem;

namespace qhh
{
    namespace {

        // Legacy uniform execution-time setup kept for rollback/reference:
        // base_w ~ U(35, 75), edge clamp [50, 100], cloud clamp [10, 60],
        // task-server jitter ~ U(0.95, 1.05).
        constexpr bool kUseHeterogeneousExecTimeGeneration = false;
        constexpr Time kLegacyBaseExecTimeMinSec = 35.0;
        constexpr Time kLegacyBaseExecTimeMaxSec = 75.0;
        constexpr Time kLegacyEdgeExecTimeMinSec = 50.0;
        constexpr Time kLegacyEdgeExecTimeMaxSec = 100.0;
        constexpr Time kLegacyCloudExecTimeMinSec = 10.0;
        constexpr Time kLegacyCloudExecTimeMaxSec = 60.0;
        constexpr double kLegacyTaskServerJitterMin = 0.95;
        constexpr double kLegacyTaskServerJitterMax = 1.05;

        // Stronger heterogeneity for Q-learning/LLH signal tests.
        constexpr Time kExecTimeMinSec = 5.0;
        constexpr Time kExecTimeMaxSec = 260.0;
        constexpr double kAffinityLogSigma = 0.42;

        struct RunningStats {
            double min = std::numeric_limits<double>::infinity();
            double max = -std::numeric_limits<double>::infinity();
            double sum = 0.0;
            size_t count = 0;

            void add(double v) {
                if (v < min) min = v;
                if (v > max) max = v;
                sum += v;
                ++count;
            }

            double mean() const {
                return count > 0 ? (sum / static_cast<double>(count)) : 0.0;
            }
        };

        double sample_uniform(std::mt19937_64& rng, double lo, double hi)
        {
            if (hi < lo) std::swap(lo, hi);
            std::uniform_real_distribution<double> dist(lo, hi);
            return dist(rng);
        }

        double sample_lognormal(std::mt19937_64& rng, double median, double sigma)
        {
            std::lognormal_distribution<double> dist(std::log(std::max(median, 1e-9)), sigma);
            return dist(rng);
        }

        double sample_heterogeneous_base_exec_time(std::mt19937_64& rng)
        {
            std::uniform_real_distribution<double> bucket(0.0, 1.0);
            const double u = bucket(rng);

            // small 50%, medium 30%, large 15%, huge 5%.
            if (u < 0.50) return sample_lognormal(rng, 28.0, 0.35);
            if (u < 0.80) return sample_lognormal(rng, 62.0, 0.38);
            if (u < 0.95) return sample_lognormal(rng, 125.0, 0.42);
            return sample_lognormal(rng, 210.0, 0.32);
        }

        struct ProfileAccum {
            const char* name = "";
            RunningStats time_factor;
            RunningStats p_ind;
            RunningStats c_ef;
            RunningStats mu;
            RunningStats lambda_max;
            size_t count = 0;
        };

        void print_server_profile_generation_stats(const ResourcePool& res)
        {
            std::array<ProfileAccum, 4> stats{{
                {"EdgeLowPower"}, {"EdgeGeneral"}, {"CloudGeneral"}, {"CloudHighPerf"}
            }};

            auto profile_slot = [&](const std::string& name) -> ProfileAccum& {
                for (auto& s : stats) {
                    if (name == s.name) return s;
                }
                throw std::runtime_error("Unknown server profile: " + name);
            };

            for (const auto& server : res.servers)
            {
                ProfileAccum& slot = profile_slot(server.profile_name);
                ++slot.count;
                slot.time_factor.add(server.time_factor);
                slot.p_ind.add(server.power.P_ind);
                slot.c_ef.add(server.power.C_ef);
                slot.mu.add(server.power.mu);
                slot.lambda_max.add(server.rel.lambda_max);
            }

            std::clog << std::fixed << std::setprecision(6);
            std::clog << "[server_profile_generation_stats]\n";
            for (const auto& slot : stats)
            {
                std::clog << "  " << slot.name << "_count = " << slot.count << "\n";
            }
            for (const auto& slot : stats)
            {
                std::clog << "  [" << slot.name << "]\n";
                std::clog << "    time_factor min/max/mean = " << slot.time_factor.min
                          << " / " << slot.time_factor.max
                          << " / " << slot.time_factor.mean() << "\n";
                std::clog << "    P_ind min/max/mean = " << slot.p_ind.min
                          << " / " << slot.p_ind.max
                          << " / " << slot.p_ind.mean() << "\n";
                std::clog << "    C_ef min/max/mean = " << slot.c_ef.min
                          << " / " << slot.c_ef.max
                          << " / " << slot.c_ef.mean() << "\n";
                std::clog << "    mu min/max/mean = " << slot.mu.min
                          << " / " << slot.mu.max
                          << " / " << slot.mu.mean() << "\n";
                std::clog << "    lambda_max min/max/mean = " << slot.lambda_max.min
                          << " / " << slot.lambda_max.max
                          << " / " << slot.lambda_max.mean() << "\n";
            }
        }

        void print_exec_time_generation_stats(
            const Workflow& wf,
            const ResourcePool& res,
            const RunningStats& base_stats,
            const RunningStats& edge_stats_sec,
            const RunningStats& cloud_stats_sec)
        {
            std::clog << std::fixed << std::setprecision(6);
            std::clog << "[exec_time_generation_stats]\n";
            std::clog << "  time_unit_stored = s\n";
            std::clog << "  base_w_seconds_min = " << base_stats.min
                      << " / max = " << base_stats.max
                      << " / mean = " << base_stats.mean() << "\n";
            std::clog << "  edge_w_seconds_min = " << edge_stats_sec.min
                      << " / max = " << edge_stats_sec.max
                      << " / mean = " << edge_stats_sec.mean() << "\n";
            std::clog << "  cloud_w_seconds_min = " << cloud_stats_sec.min
                      << " / max = " << cloud_stats_sec.max
                      << " / mean = " << cloud_stats_sec.mean() << "\n";
            std::clog << "  edge_mean_seconds / cloud_mean_seconds = "
                      << edge_stats_sec.mean() << " / " << cloud_stats_sec.mean() << "\n";

            std::vector<ServerId> edge_low_power;
            std::vector<ServerId> edge_general;
            std::vector<ServerId> cloud_general;
            std::vector<ServerId> cloud_high_perf;
            for (const auto& server : res.servers)
            {
                if (server.profile_name == "EdgeLowPower") edge_low_power.push_back(server.id);
                else if (server.profile_name == "EdgeGeneral") edge_general.push_back(server.id);
                else if (server.profile_name == "CloudGeneral") cloud_general.push_back(server.id);
                else if (server.profile_name == "CloudHighPerf") cloud_high_perf.push_back(server.id);
            }

            const size_t max_tasks = std::min<size_t>(5, wf.num_jobs());
            const size_t max_edge_low_power = std::min<size_t>(3, edge_low_power.size());
            const size_t max_edge_general = std::min<size_t>(3, edge_general.size());
            const size_t max_cloud_general = std::min<size_t>(3, cloud_general.size());
            const size_t max_cloud_high_perf = std::min<size_t>(3, cloud_high_perf.size());

            std::clog << "[exec_time_generation_samples_seconds]\n";
            for (size_t jid = 0; jid < max_tasks; ++jid)
            {
                const Job& job = wf.jobs[jid];
                std::clog << "  task=" << jid;
                for (size_t i = 0; i < max_edge_low_power; ++i)
                {
                    const ServerId sid = edge_low_power[i];
                    std::clog << " edge_low_power_s" << sid << "=" << job.exec_time_at_fmax(sid);
                }
                for (size_t i = 0; i < max_edge_general; ++i)
                {
                    const ServerId sid = edge_general[i];
                    std::clog << " edge_general_s" << sid << "=" << job.exec_time_at_fmax(sid);
                }
                for (size_t i = 0; i < max_cloud_general; ++i)
                {
                    const ServerId sid = cloud_general[i];
                    std::clog << " cloud_general_s" << sid << "=" << job.exec_time_at_fmax(sid);
                }
                for (size_t i = 0; i < max_cloud_high_perf; ++i)
                {
                    const ServerId sid = cloud_high_perf[i];
                    std::clog << " cloud_high_perf_s" << sid << "=" << job.exec_time_at_fmax(sid);
                }
                std::clog << "\n";
            }
        }

        void initialize_task_server_exec_time_at_fmax(Workflow& wf,
                                                      const ResourcePool& res,
                                                      uint64_t seed)
        {
            std::mt19937_64 rng;
            if (seed == 0)
            {
                std::random_device rd;
                rng.seed((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()));
            }
            else
            {
                rng.seed(seed);
            }

            RunningStats base_stats;
            RunningStats edge_stats_sec;
            RunningStats cloud_stats_sec;

            for (auto& job : wf.jobs)
            {
                const double base_w = kUseHeterogeneousExecTimeGeneration
                    ? sample_heterogeneous_base_exec_time(rng)
                    : sample_uniform(rng,
                                     kLegacyBaseExecTimeMinSec,
                                     kLegacyBaseExecTimeMaxSec);
                base_stats.add(base_w);
                job.exec_time_fmax_by_server.assign(res.num_servers(), 0.0);
                for (const auto& server : res.servers)
                {
                    const double jitter = kUseHeterogeneousExecTimeGeneration
                        ? sample_lognormal(rng, 1.0, kAffinityLogSigma)
                        : sample_uniform(rng,
                                         kLegacyTaskServerJitterMin,
                                         kLegacyTaskServerJitterMax);
                    double w_sec = base_w * server.time_factor * jitter;
                    if (kUseHeterogeneousExecTimeGeneration)
                    {
                        w_sec = std::clamp(w_sec, kExecTimeMinSec, kExecTimeMaxSec);
                    }
                    else
                    {
                        if (server.layer_name == "cloud")
                        {
                            w_sec = std::clamp(w_sec, kLegacyCloudExecTimeMinSec, kLegacyCloudExecTimeMaxSec);
                        }
                        else
                        {
                            w_sec = std::clamp(w_sec, kLegacyEdgeExecTimeMinSec, kLegacyEdgeExecTimeMaxSec);
                        }
                    }
                    if (server.layer_name == "cloud") cloud_stats_sec.add(w_sec);
                    else edge_stats_sec.add(w_sec);
                    job.exec_time_fmax_by_server[static_cast<size_t>(server.id)] = w_sec;
                }
            }

            print_server_profile_generation_stats(res);
            print_exec_time_generation_stats(wf, res, base_stats, edge_stats_sec, cloud_stats_sec);
        }

    } // namespace

    static std::string build_dax_path_by_name(const EnvConfig& cfg)
    {
        fs::path p = fs::path(cfg.data_dir) /
            (cfg.dataName + "_" + std::to_string(cfg.datasetScale) + ".xml");
        return p.lexically_normal().string();
    }


    static std::string resolve_existing_path(const std::string& p)
    {
        fs::path in(p);
        if (in.is_absolute()) return in.string();

        fs::path tries[] = {
            in,
            fs::path(".") / in,
            fs::path("..") / in,
            fs::path("..") / fs::path("..") / in,
            fs::path("..") / fs::path("..") / fs::path("..") / in
        };

        for (auto& t : tries)
        {
            std::error_code ec;
            if (fs::exists(t, ec) && !ec) return t.lexically_normal().string();
        }
        return in.string();
    }

    Env create_env(const EnvConfig& cfg)
    {
        Env env;
        env.seed = cfg.seed;
        env.deadline_relax = cfg.deadline_relax;


        ResourceFactoryConfig rcfg;
        rcfg.num_fog = cfg.numEdgeServers;
        rcfg.num_cloud = cfg.numCenterServers;
        rcfg.step = cfg.step;
        rcfg.seed = cfg.seed;

        auto rb = create_hosts_and_servers_cpp(rcfg);
        env.res = std::move(rb.pool);


        double meanS = 0.0;
        for (const auto& server : env.res.servers) meanS += server.S;
        meanS /= std::max<size_t>(1, env.res.servers.size());

        double mean_b = 0.0;
        for (const auto& server : env.res.servers) mean_b += env.res.bandwidth_of_server(server.id);
        mean_b /= std::max<size_t>(1, env.res.servers.size());

        std::string dax = cfg.dax_path.empty() ? build_dax_path_by_name(cfg) : cfg.dax_path;
        dax = resolve_existing_path(dax);
        env.dax_path = dax;

        if (!fs::exists(fs::path(dax)))
        {
            throw std::runtime_error("create_env: dax not found: " + dax +
                " | cwd=" + fs::current_path().string());
        }


        env.wf = read_workflow_from_dax_xy_style(
            dax,
            meanS,
            mean_b,
            cfg.runtime_low, cfg.runtime_high,
            cfg.random_edge_min, cfg.random_edge_max,
            cfg.seed
        );
        initialize_task_server_exec_time_at_fmax(env.wf, env.res, cfg.seed);
        ReliabilityModelDVFS::fill_workflow_Rmin_Rmax(env.wf, env.res);
        env.R_con = cfg.Rr * env.wf.R_max;
        // 计算 Upward Rank
        double mean_pa = 0.0;
        for (const auto& server : env.res.servers) mean_pa += server.S;
        mean_pa /= std::max<size_t>(1, env.res.servers.size());
        double mean_bw = 0.0;
        for (const auto& server : env.res.servers) mean_bw += env.res.bandwidth_of_server(server.id);
        mean_bw /= std::max<size_t>(1, env.res.servers.size());

        env.wf.calculate_upward_ranks(mean_pa, mean_bw);

        env.wf.deadline = (cfg.base_makespan_sec > 0.0)
                              ? (cfg.deadline_relax * cfg.base_makespan_sec)
                              : 0.0;

        return env;
    }

    Env create_env_ready(const EnvConfig& cfg)
    {
        Env env = create_env(cfg);

        prepare_deadlines(env, cfg.deadline_relax, /*return_details=*/false, nullptr);
        return env;
    }
}
