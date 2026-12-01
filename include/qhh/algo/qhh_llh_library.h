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

std::vector<LLHFunc> build_default_qhh_llhs(const Workflow& wf);

void llh_local_legal_insert_or_swap(ScheduleSolution& sol,
                                    const Workflow& wf,
                                    const ResourcePool& res,
                                    std::mt19937_64& rng);

void llh_critical_or_energy_task_reinsert(ScheduleSolution& sol,
                                          const Workflow& wf,
                                          const ResourcePool& res,
                                          std::mt19937_64& rng);

void llh_medium_block_relocate(ScheduleSolution& sol,
                               const Workflow& wf,
                               const ResourcePool& res,
                               std::mt19937_64& rng);

void llh_random_block_reinsert(ScheduleSolution& sol,
                               const Workflow& wf,
                               const ResourcePool& res,
                               std::mt19937_64& rng);

void llh_random_pair_swap_repair(ScheduleSolution& sol,
                                 const Workflow& wf,
                                 const ResourcePool& res,
                                 std::mt19937_64& rng);

std::vector<LLHFunc> build_extended_qhh_llhs(const Workflow& wf);
std::vector<LLHFunc> build_new4_qhh_llhs(const Workflow& wf);
std::vector<LLHFunc> build_random_swap_qhh_llhs(const Workflow& wf);
std::vector<LLHFunc> build_useful4_qhh_llhs(const Workflow& wf);

} // namespace qhh
