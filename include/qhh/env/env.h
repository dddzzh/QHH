#pragma once
#include <cstdint>
#include <string>

#include "../model/workflow.h"
#include "../model/resource.h"

namespace qhh
{
    struct Env
    {
        Workflow wf;
        ResourcePool res;

        // ===== 全局实验参数 =====
        double R_con = 0.0;  
        double deadline_relax = 1.0;  
        uint64_t seed = 0;

        // 方便调试/复现实验
        std::string dax_path;
    };

}
