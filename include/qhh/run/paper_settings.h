#pragma once
#include "qhh/algo/select_server_with_score_tanh.h"

namespace qhh {
struct PaperSettings {
    std::size_t qhh_func_pop_size = 10;
    double qhh_func_alpha = 0.25;
    double qhh_func_gamma = 0.30;
    double qhh_func_epsilon = 0.95;
    double qhh_func_eps_decay = 0.995;
    double qhh_func_eps_min = 0.10;
    int qhh_func_num_states = 7;
    bool qhh_func_use_local_search = false;
    double qhh_func_alpha_scale = 0.08;
    bool qhh_func_enable_dvfs_refine = true;
    double qhh_func_score_alpha = 0.10;
    double qhh_func_score_gamma = 0.90;
    double qhh_func_score_epsilon = 0.80;
    double qhh_func_score_eps_decay = 0.995;
    double qhh_func_score_eps_min = 0.02;
    int qhh_func_score_num_states = 5;
    ScoreCoeffFunction qhh_func_default_score_func = ScoreCoeffFunction::Tanh;
    double qhh_func_selector_k = 4.0;
    double qhh_func_selector_u0 = 0.5;
    double qhh_func_selector_urgency_alpha = 1.0;
};
} // namespace qhh
