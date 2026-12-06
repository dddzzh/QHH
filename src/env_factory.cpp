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

        constexpr Time kBaseExecTimeMinSec = 35.0;
        constexpr Time kBaseExecTimeMaxSec = 75.0;
        constexpr Time kEdgeExecTimeMinSec = 50.0;
        constexpr Time kEdgeExecTimeMaxSec = 100.0;
        constexpr Time kCloudExecTimeMinSec = 10.0;
        constexpr Time kCloudExecTimeMaxSec = 60.0;
        constexpr double kTaskServerJitterMin = 0.95;
        constexpr double kTaskServerJitterMax = 1.05;

        double sample_uniform(std::mt19937_64& rng, double lo, double hi)
        {
            if (hi < lo) std::swap(lo, hi);
            std::uniform_real_distribution<double> dist(lo, hi);
            return dist(rng);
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

            for (auto& job : wf.jobs)
            {
                const double base_w = sample_uniform(rng, kBaseExecTimeMinSec, kBaseExecTimeMaxSec);
                job.exec_time_fmax_by_server.assign(res.num_servers(), 0.0);
                for (const auto& server : res.servers)
                {
                    const double jitter = sample_uniform(rng, kTaskServerJitterMin, kTaskServerJitterMax);
                    const double runtime = base_w * server.time_factor * jitter;
                    const double w_sec = server.layer_name == "cloud"
                        ? std::clamp(runtime, kCloudExecTimeMinSec, kCloudExecTimeMaxSec)
                        : std::clamp(runtime, kEdgeExecTimeMinSec, kEdgeExecTimeMaxSec);
                    job.exec_time_fmax_by_server[static_cast<size_t>(server.id)] = w_sec;
                }
            }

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
