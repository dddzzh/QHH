#pragma once
#include <functional>
#include <limits>

#include "../env/env.h"
#include "../model/solution.h"

namespace qhh {

    struct DvfsCandidateTrace {
        int id = -1, server = -1, gap = -1;
        std::string source = "actual";
        bool diagnostic_only = false, available = false, selected = false;
        int actual_reliability_check = -1, actual_time_check = -1;
        double frequency = std::numeric_limits<double>::quiet_NaN();
        double gap_start = std::numeric_limits<double>::quiet_NaN();
        double gap_end = std::numeric_limits<double>::quiet_NaN();
        double ready = std::numeric_limits<double>::quiet_NaN();
        double latest = std::numeric_limits<double>::quiet_NaN();
        double duration = std::numeric_limits<double>::quiet_NaN();
        double start = std::numeric_limits<double>::quiet_NaN();
        double finish = std::numeric_limits<double>::quiet_NaN();
        double reliability = std::numeric_limits<double>::quiet_NaN();
        double energy = std::numeric_limits<double>::quiet_NaN();
        double f_rel_active = std::numeric_limits<double>::quiet_NaN();
        double f_time = std::numeric_limits<double>::quiet_NaN();
        std::string reason = "not_evaluated";
    };

    struct DvfsRefineTrace {
        int p = 0, task = 0;
        double R0 = 1, beta = 1, factor = 1, prefix = 1, suffix = 1;
        double subR = 1, energy_before = 0, energy_after = 0;
        double reliability_before = 1, reliability_after = 1;
        int server_before = -1, server_after = -1;
        double frequency_before = 1, frequency_after = 1;
        bool configuration_changed = false;
        double raw_bound = 1, before_probability_clip = 1;
        double task_reliability_before = 1, task_reliability_after = 1;
        double task_energy_before = 0, task_energy_after = 0;
        double start_before = 0, finish_before = 0;
        double start_after = 0, finish_after = 0;
        int selected_candidate = 0;
    };

    struct DvfsRefineLSConfig {
        bool use_beta_factor = true;
        std::vector<DvfsRefineTrace>* trace = nullptr;
        bool allow_server_change = true;    
        bool enable_multigap = true;    
        double rel_eps = 1e-9;          
        // Observation only; callbacks cannot modify the current schedule.
        std::function<void(const DvfsRefineTrace&, const std::vector<DvfsCandidateTrace>&,
                           const ScheduleSolution&)> on_task;
        bool diagnostic_candidates = false;
        ScheduleSolution* reverse_snapshot = nullptr;
        double beta_exponent_scale = 1.0;  // Fraction of the original log-margin reservation.
    };


    void dvfs_refine_local_search(ScheduleSolution& sol, const Env& env,
                                  const DvfsRefineLSConfig& cfg = DvfsRefineLSConfig());

} // namespace qhh
