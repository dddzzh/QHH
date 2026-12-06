#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../model/resource.h"
#include "../model/solution.h"
#include "../model/workflow.h"
#include "../sim/idle_insertion.h"

namespace qhh {

class UASA {
public:
    void run(ScheduleSolution& sol, Workflow& wf, const ResourcePool& res, Reliability R_con);
private:
    void init(const ResourcePool& res);
    std::vector<ServerTimeline> timelines_;
};
} // namespace qhh
