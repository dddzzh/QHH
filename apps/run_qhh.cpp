#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qhh/algo/qhh_llh_library.h"
#include "qhh/algo/qhh_with_score_func_tanh.h"
#include "qhh/env/env_factory.h"
#include "qhh/run/paper_settings.h"
#include "qhh/sim/simulator.h"

namespace {
double positive_number(const std::string& text) {
    std::size_t end;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value) || value <= 0)
        throw std::invalid_argument("Expected a positive finite number: " + text);
    return value;
}
double clock_seconds() {
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "Usage: run_qhh DAX.xml SEED ALPHA RELIABILITY_RATIO BUDGET_SECONDS\n";
        return 2;
    }
    try {
        qhh::EnvConfig config;
        config.dax_path = argv[1];
        const std::string seed = argv[2];
        if (seed.empty() || seed.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("Expected a positive instance seed");
        config.seed = std::stoull(seed);
        config.deadline_relax = positive_number(argv[3]);
        config.Rr = positive_number(argv[4]);
        const double budget = positive_number(argv[5]);
        if (!config.seed || config.deadline_relax < 1 || config.Rr > 1)
            throw std::invalid_argument("Require seed > 0, alpha >= 1 and reliability ratio <= 1");
        config.numEdgeServers = 20;
        config.numCenterServers = 8;
        config.step = 0.1;
        auto env = qhh::create_env_ready(config);
        const qhh::PaperSettings settings;
        const double start = clock_seconds();
        qhh::QHHWithScoreFuncQTable solver(env, qhh::build_new4_qhh_llhs(env.wf),
            settings.qhh_func_pop_size, config.seed, settings.qhh_func_alpha,
            settings.qhh_func_gamma, settings.qhh_func_epsilon, settings.qhh_func_eps_decay,
            settings.qhh_func_eps_min, settings.qhh_func_num_states, settings.qhh_func_use_local_search,
            settings.qhh_func_alpha_scale, settings.qhh_func_enable_dvfs_refine,
            settings.qhh_func_score_alpha, settings.qhh_func_score_gamma, settings.qhh_func_score_epsilon,
            settings.qhh_func_score_eps_decay, settings.qhh_func_score_eps_min,
            settings.qhh_func_score_num_states, settings.qhh_func_default_score_func,
            settings.qhh_func_selector_k, settings.qhh_func_selector_u0, settings.qhh_func_selector_urgency_alpha);
        auto solution = solver.run_for_cpu(std::max(1e-9, budget - (clock_seconds() - start)), nullptr, true);
        qhh::SimulatorCTM_v1 simulator;
        simulator.simulate(solution, env.wf, env.res, true);
        const double used = clock_seconds() - start;
        std::cout << "dataset,seed,alpha,Rr,deadline,R_req,cpu_budget_sec,cpu_used_sec,energy,makespan,R_G,feasible_deadline,feasible_reliability\n"
                  << std::setprecision(17) << std::filesystem::path(config.dax_path).stem().string()
                  << ',' << config.seed << ',' << config.deadline_relax << ',' << config.Rr
                  << ',' << env.wf.deadline << ',' << env.R_con << ',' << budget << ',' << used
                  << ',' << solution.energy_total << ',' << solution.makespan << ',' << solution.R_G
                  << ',' << (solution.makespan <= env.wf.deadline + 1e-9)
                  << ',' << (solution.R_G >= env.R_con - 1e-12) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
