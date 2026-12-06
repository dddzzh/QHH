#pragma once

#include <random>
#include <vector>

#include "../model/resource.h"
#include "../model/solution.h"
#include "../model/workflow.h"

namespace qhh {

using LLHFunc = void(*)(ScheduleSolution& sol,
                        const Workflow& wf,
                        const ResourcePool& res,
                        std::mt19937_64& rng);

std::vector<LLHFunc> build_qhh_llhs();
} // namespace qhh
