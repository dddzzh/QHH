#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "resource.h"

namespace qhh {

struct ServerProfile {
  std::string name;
  std::string layer;  // "edge" or "cloud"

  double time_factor_min = 1.0;
  double time_factor_max = 1.0;

  double p_ind_min = 0.0;
  double p_ind_max = 0.0;
  double c_ef_min = 0.0;
  double c_ef_max = 0.0;
  double mu_min = 3.0;
  double mu_max = 3.0;

  double lambda_min = 0.0;
  double lambda_max = 0.0;
};

struct ResourceBuildResult {
  ResourcePool pool;
  std::vector<ServerId> edge_server_ids;
};

struct ResourceFactoryConfig {
  int num_mobile = 0;
  int num_fog = 20;
  int num_cloud = 8;

  double step = 0.05;
  uint64_t seed = 0;

  double edge_server_s_lo = 220.0;
  double edge_server_s_hi = 360.0;
  double cloud_server_s_lo = 500.0;
  double cloud_server_s_hi = 1500.0;

  // User-facing config unit: Mbps. Internally converted to bytes/sec.
  double edge_bandwidth_mbps = 1024.0;
  double cloud_bandwidth_mbps_lo = 10.0;
  double cloud_bandwidth_mbps_hi = 1024.0;
};

double mbps_to_bytes_per_sec(double mbps);
double calculate_f_ee(double P_ind, double mu, double C_ef);
std::vector<double> make_freq_levels(double f_min, double step, double f_max = 1.0);

ResourceBuildResult create_hosts_and_servers_cpp(const ResourceFactoryConfig& cfg);

}  // namespace qhh
