#pragma once
#include <cstddef>

namespace qhh {
struct PaperSettings {
    static constexpr std::size_t population_size = 10;
    static constexpr double learning_rate = 0.25;
    static constexpr double discount = 0.30;
    static constexpr double initial_epsilon = 0.95;
    static constexpr double epsilon_decay = 0.995;
    static constexpr double minimum_epsilon = 0.10;
    static constexpr double urgency_slope = 4.0;
    static constexpr double weight_scale = 0.08;
};
} // namespace qhh
