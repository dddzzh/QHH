#pragma once
#include <algorithm>
#include <cmath>

#include "../model/resource.h"
#include "../model/solution.h"

namespace qhh {

    struct EnergyModelDVFS {


        static double clamp_f(double f) {
            if (f > 1.0) f = 1.0;
            return std::max(1e-12, f);
        }

        static double dynamic_power(const Server& server, double f) {
            const double C  = std::max(0.0, server.power.C_ef);
            const double mu = server.power.mu;
            const double ff = clamp_f(f);
            return C * std::pow(ff, mu);
        }

        static double static_power(const Server& server) {
            return std::max(0.0, server.power.P_ind);
        }


        static Energy task_energy(const Server& server, const TaskTiming& t) {
            const double Pind = static_power(server);
            const double Pdyn = dynamic_power(server, t.f);
            const Time exec_t = std::max<Time>(0.0, t.proc_time);
            return (Pind + Pdyn) * exec_t;
        }


        static void fill_task_energy(TaskTiming& t, const Server& server) {
            t.energy = task_energy(server, t);
        }
    };

} // namespace qhh
