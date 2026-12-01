#include "qhh/model/resource_factory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace qhh {

static double rand_u(std::mt19937_64& rng, double lo, double hi) {
  if (hi < lo) std::swap(lo, hi);
  std::uniform_real_distribution<double> dist(lo, hi);
  return dist(rng);
}

static double round2(double x) {
  return std::round(x * 100.0) / 100.0;
}

/*
 * Resource Factory Parameter Setting
 *
 * Design target:
 *   Cloud: faster, more reliable, but more energy-consuming.
 *   Edge : more energy-efficient, slower, and slightly less reliable.
 *
 * This version:
 *   - Keeps cloud parameters unchanged.
 *   - Slightly improves edge execution speed and reliability.
 *   - Keeps edge energy parameters unchanged.
 *
 * Reason:
 *   Under very tight deadline settings such as 1.1, the previous edge resources
 *   may be too slow or too unreliable to provide enough feasible choices.
 *   This version increases the usable edge candidate space without changing
 *   cloud behavior.
 *
 * Important:
 *   1. Keep the original profile names:
 *      - EdgeLowPower
 *      - EdgeGeneral
 *      - CloudGeneral
 *      - CloudHighPerf
 *
 *   2. Bandwidth logic:
 *      - edge bandwidth  = cfg.edge_bandwidth_mbps
 *        This means all edge servers use the same edge bandwidth.
 *
 *      - cloud bandwidth = cfg.cloud_bandwidth_mbps_lo ~ cfg.cloud_bandwidth_mbps_hi
 *        This means cloud bandwidth is randomly generated in this range.
 *        If you want fixed cloud bandwidth, set lo == hi in the config.
 *
 *   3. Do not use MIPS from the old file.
 *      Server speed S is still generated from cfg.edge_server_s_* and
 *      cfg.cloud_server_s_*.
 *
 *   4. time_factor is used to create the main speed difference:
 *      smaller time_factor means faster execution.
 */

static ServerProfile make_cloud_high_perf_profile() {
  ServerProfile p;
  p.name = "CloudHighPerf";
  p.layer = "cloud";

  /*
   * Cloud parameters are intentionally unchanged.
   */
  p.time_factor_min = 0.35;
  p.time_factor_max = 0.60;

  p.p_ind_min = 0.180;
  p.p_ind_max = 0.320;
  p.c_ef_min = 0.500;
  p.c_ef_max = 0.850;
  p.mu_min = 2.90;
  p.mu_max = 3.10;

  p.lambda_min = 2.0e-7;
  p.lambda_max = 5.0e-7;

  return p;
}

static ServerProfile make_cloud_general_profile() {
  ServerProfile p;
  p.name = "CloudGeneral";
  p.layer = "cloud";

  /*
   * Cloud parameters are intentionally unchanged.
   */
  p.time_factor_min = 0.55;
  p.time_factor_max = 0.80;

  p.p_ind_min = 0.120;
  p.p_ind_max = 0.220;
  p.c_ef_min = 0.350;
  p.c_ef_max = 0.600;
  p.mu_min = 2.80;
  p.mu_max = 3.00;

  p.lambda_min = 4.0e-7;
  p.lambda_max = 8.0e-7;

  return p;
}

static ServerProfile make_edge_general_profile() {
  ServerProfile p;
  p.name = "EdgeGeneral";
  p.layer = "edge";

  /*
   * Slightly faster than the previous version.
   *
   * Old:
   *   0.90 ~ 1.20
   *
   * New:
   *   0.82 ~ 1.08
   *
   * Reason:
   *   The old EdgeGeneral may be too slow under deadline=1.1,
   *   which reduces feasible choices and pushes too many tasks to cloud.
   */
  p.time_factor_min = 0.82;
  p.time_factor_max = 1.08;

  /*
   * Keep edge energy parameters unchanged.
   */
  p.p_ind_min = 0.030;
  p.p_ind_max = 0.070;
  p.c_ef_min = 0.080;
  p.c_ef_max = 0.160;
  p.mu_min = 2.80;
  p.mu_max = 3.00;

  /*
   * Slightly improve edge reliability.
   *
   * Old:
   *   1.0e-6 ~ 1.8e-6
   *
   * New:
   *   8.0e-7 ~ 1.5e-6
   *
   * Reason:
   *   If too many edge candidates are filtered out by reliability,
   *   the scheduler loses low-energy choices and the feasible set becomes narrow.
   */
  p.lambda_min = 8.0e-7;
  p.lambda_max = 1.5e-6;

  return p;
}

static ServerProfile make_edge_low_power_profile() {
  ServerProfile p;
  p.name = "EdgeLowPower";
  p.layer = "edge";

  /*
   * Slightly faster than the previous version.
   *
   * Old:
   *   1.10 ~ 1.40
   *
   * New:
   *   0.98 ~ 1.25
   *
   * Reason:
   *   EdgeLowPower should remain slower than EdgeGeneral, but it should not be
   *   so slow that selecting it almost always damages tight-deadline feasibility.
   */
  p.time_factor_min = 0.98;
  p.time_factor_max = 1.25;

  /*
   * Keep lowest energy cost unchanged.
   */
  p.p_ind_min = 0.010;
  p.p_ind_max = 0.030;
  p.c_ef_min = 0.040;
  p.c_ef_max = 0.070;
  p.mu_min = 2.70;
  p.mu_max = 2.85;

  /*
   * Slightly improve reliability.
   *
   * Old:
   *   8.0e-7 ~ 1.3e-6
   *
   * New:
   *   7.0e-7 ~ 1.2e-6
   */
  p.lambda_min = 7.0e-7;
  p.lambda_max = 1.2e-6;

  return p;
}

static std::vector<int> allocate_counts_by_ratio(int total, const std::vector<int>& weights) {
  std::vector<int> counts(weights.size(), 0);
  if (total <= 0 || weights.empty()) return counts;

  const int weight_sum = std::accumulate(weights.begin(), weights.end(), 0);
  if (weight_sum <= 0) {
    counts.front() = total;
    return counts;
  }

  std::vector<double> remainders(weights.size(), 0.0);
  int assigned = 0;

  for (size_t i = 0; i < weights.size(); ++i) {
    const double exact =
        static_cast<double>(total) *
        static_cast<double>(weights[i]) /
        static_cast<double>(weight_sum);

    counts[i] = static_cast<int>(std::floor(exact));
    remainders[i] = exact - static_cast<double>(counts[i]);
    assigned += counts[i];
  }

  while (assigned < total) {
    size_t best = 0;
    for (size_t i = 1; i < remainders.size(); ++i) {
      if (remainders[i] > remainders[best]) best = i;
    }

    ++counts[best];
    remainders[best] = -1.0;
    ++assigned;
  }

  return counts;
}

double mbps_to_bytes_per_sec(double mbps) {
  const double clamped_mbps = std::max(mbps, 1e-9);
  return clamped_mbps * 1000.0 * 1000.0 / 8.0;
}

double calculate_f_ee(double P_ind, double mu, double C_ef) {
  const double denom = (mu - 1.0) * C_ef;
  if (denom <= 1e-15) return 1.0;

  const double x = P_ind / denom;
  if (x <= 0.0) return 0.0;

  return std::pow(x, 1.0 / mu);
}

std::vector<double> make_freq_levels(double f_min, double step, double f_max) {
  if (step <= 0.0) {
    throw std::invalid_argument("step must be > 0");
  }

  if (f_max <= 0.0) {
    f_max = 1.0;
  }

  const double eps = 1e-12;
  const double start = std::ceil((f_min + eps) / step) * step;

  std::vector<double> freqs;

  if (start > f_max) {
    freqs.push_back(round2(f_max));
    return freqs;
  }

  for (double f = start; f <= f_max + step / 2.0; f += step) {
    const double ff = std::min(f, f_max);
    const double v = round2(ff);

    if (freqs.empty() || std::fabs(freqs.back() - v) > 1e-12) {
      freqs.push_back(v);
    }
  }

  if (!freqs.empty() && std::fabs(freqs.back() - f_max) < 1e-9) {
    freqs.back() = f_max;
  } else if (freqs.empty()) {
    freqs.push_back(round2(f_max));
  } else if (std::fabs(freqs.back() - f_max) > 1e-12) {
    freqs.push_back(f_max);
  }

  return freqs;
}

ResourceBuildResult create_hosts_and_servers_cpp(const ResourceFactoryConfig& cfg) {
  ResourceBuildResult out;

  std::mt19937_64 rng;
  if (cfg.seed == 0) {
    std::random_device rd;
    rng.seed(((uint64_t)rd() << 32) ^ (uint64_t)rd());
  } else {
    rng.seed(cfg.seed);
  }

  const int num_fog = std::max(0, cfg.num_fog);
  const int num_cloud = std::max(0, cfg.num_cloud);
  const double step = cfg.step;

  const ServerProfile edge_low_power = make_edge_low_power_profile();
  const ServerProfile edge_general = make_edge_general_profile();
  const ServerProfile cloud_general = make_cloud_general_profile();
  const ServerProfile cloud_high_perf = make_cloud_high_perf_profile();

  /*
   * Keep the original resource-count structure.
   *
   * For num_fog = 20:
   *   EdgeLowPower : EdgeGeneral = 8 : 6 after ratio allocation
   *
   * For num_cloud = 8 cloud centers:
   *   CloudGeneral : CloudHighPerf = 7 : 7 after ratio allocation
   *
   * Do not add new profile names here, because downstream code may depend on the
   * existing profile_name values.
   */
  const std::vector<int> edge_counts = allocate_counts_by_ratio(num_fog, {8, 6});
  const std::vector<int> cloud_counts = allocate_counts_by_ratio(num_cloud, {7, 7});

  auto add_profiled_server = [&](const ServerProfile& profile, int ordinal_in_profile) {
    const double P_ind = rand_u(rng, profile.p_ind_min, profile.p_ind_max);
    const double C_ef = rand_u(rng, profile.c_ef_min, profile.c_ef_max);
    const double mu = rand_u(rng, profile.mu_min, profile.mu_max);
    const double lambda_max = rand_u(rng, profile.lambda_min, profile.lambda_max);

    const double time_factor =
        rand_u(rng, profile.time_factor_min, profile.time_factor_max);

    const double f_ee = calculate_f_ee(P_ind, mu, C_ef);

    if (profile.layer == "edge") {
      /*
       * Bandwidth is intentionally kept unchanged.
       *
       * Important:
       *   Edge bandwidth is fixed for all edge servers because it directly uses:
       *     cfg.edge_bandwidth_mbps
       */
      const double bandwidth =
          mbps_to_bytes_per_sec(cfg.edge_bandwidth_mbps);

      /*
       * Do not use MIPS from the old parameter file.
       * Server speed S still comes from the existing config range.
       */
      const double S =
          rand_u(rng, cfg.edge_server_s_lo, cfg.edge_server_s_hi);

      const double f_min = std::max(0.3, f_ee);
      std::vector<double> freqs = make_freq_levels(f_min, step, 1.0);

      EdgeServerSpec spec;
      spec.bandwidth = bandwidth;
      spec.name = profile.name + "_" + std::to_string(ordinal_in_profile);
      spec.profile_name = profile.name;
      spec.layer_name = profile.layer;
      spec.time_factor = time_factor;
      spec.S = S;
      spec.freq_levels = std::move(freqs);
      spec.power = DvfsPowerParams{P_ind, C_ef, mu};
      spec.rel = ReliabilityParams{lambda_max, 1.0};

      ServerId sid = add_edge_server(out.pool, spec);
      out.edge_server_ids.push_back(sid);
      return;
    }

    /*
     * Bandwidth is intentionally kept unchanged.
     *
     * Important:
     *   Cloud bandwidth is NOT fixed unless cfg.cloud_bandwidth_mbps_lo
     *   equals cfg.cloud_bandwidth_mbps_hi.
     *
     *   It is randomly sampled from:
     *     [cfg.cloud_bandwidth_mbps_lo, cfg.cloud_bandwidth_mbps_hi]
     */
    const double bandwidth_mbps =
        rand_u(rng, cfg.cloud_bandwidth_mbps_lo, cfg.cloud_bandwidth_mbps_hi);

    const double bandwidth =
        mbps_to_bytes_per_sec(bandwidth_mbps);

    Host h;
    h.type = HostType::CloudCenter;
    h.bandwidth = bandwidth;
    h.name = profile.name + "_Host_" + std::to_string(ordinal_in_profile);

    const int hid = out.pool.add_host(std::move(h));

    /*
     * Do not use MIPS from the old parameter file.
     * Server speed S still comes from the existing config range.
     */
    const double S =
        rand_u(rng, cfg.cloud_server_s_lo, cfg.cloud_server_s_hi);

    const double f_min = std::max(0.1, f_ee);
    std::vector<double> freqs = make_freq_levels(f_min, step, 1.0);

    Server server;
    server.host_id = hid;
    server.name = profile.name + "_" + std::to_string(ordinal_in_profile);
    server.profile_name = profile.name;
    server.layer_name = profile.layer;
    server.time_factor = time_factor;
    server.S = S;
    server.freq_levels = std::move(freqs);
    server.power = DvfsPowerParams{P_ind, C_ef, mu};
    server.rel = ReliabilityParams{lambda_max, 1.0};

    out.pool.add_server(std::move(server));
  };

  for (int i = 0; i < edge_counts[0]; ++i) {
    add_profiled_server(edge_low_power, i);
  }

  for (int i = 0; i < edge_counts[1]; ++i) {
    add_profiled_server(edge_general, i);
  }

  for (int i = 0; i < cloud_counts[0]; ++i) {
    add_profiled_server(cloud_general, i);
  }

  for (int i = 0; i < cloud_counts[1]; ++i) {
    add_profiled_server(cloud_high_perf, i);
  }

  return out;
}

} // namespace qhh
