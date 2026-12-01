#pragma once
#include <cstdint>
#include <string>

#include "env.h"

namespace qhh {

    struct EnvConfig {

        std::string dax_path;


        std::string data_dir = "data";
        std::string dataName = "CyberShake";
        int datasetScale = 100;

        int numMobileDevices = 0;  
        int numEdgeServers = 10;  // fog
        int numCenterServers = 1;  

        double step = 0.1;
        double Rr = 0.95;
        double deadline_relax = 1.2;
        uint64_t seed = 123;

        // dax_reader 参数
        double runtime_low = 10.0;
        double runtime_high = 100.0;
        double random_edge_min = 1.0;
        double random_edge_max = 10.0;

        // deadline 
        double base_makespan_sec = 0.0;
    };

    Env create_env(const EnvConfig& cfg);
    // 一键版：create_env + prepare_deadlines
    Env create_env_ready(const EnvConfig& cfg);
} // namespace qhh
