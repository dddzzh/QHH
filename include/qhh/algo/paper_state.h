#pragma once
#include <cstddef>

namespace qhh {
inline int paper_state(bool feasible, double slack, std::size_t observations, double mean_improvement,
                       double tight, double medium, std::size_t min_observations, double tolerance) {
    if (!feasible) return 0;
    const int bucket = slack < tight ? 0 : (slack < medium ? 1 : 2);
    // Until three observations exist, there is no evidence of stagnation.
    const bool improving = observations < min_observations || mean_improvement > tolerance;
    return (improving ? 1 : 4) + bucket;
}
}
