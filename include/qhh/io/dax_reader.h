#pragma once
#include <cstdint>
#include <string>
#include "../model/workflow.h"

namespace qhh {

    // DAX supplies the dependencies. Sampled runtimes and transfer times in seconds
    // determine workload and edge bytes through the mean processing rate and bandwidth.
    Workflow read_workflow_from_dax_xy_style(const std::string& dax_path,
                                            double pa_average = 2e9,
                                            double bandwidth_average = (1024.0 * 1000.0 * 1000.0 / 8.0),

                                            double runtime_low = 0.01,
                                            double runtime_high = 0.1,

                                            double random_edge_min = 0.01, // 10ms
                                            double random_edge_max = 0.1, // 100ms
                                            uint64_t seed = 0);

} // namespace qhh
