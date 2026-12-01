#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "types.h"

namespace qhh {

enum class HostType : int {
  Edge = 0,
  CloudCenter = 1,
  MobileDevice = 2,
};

struct DvfsPowerParams {
  double P_ind = 0.0;
  double C_ef = 0.0;
  double mu = 3.0;
};

struct ReliabilityParams {
  double lambda_max = 0.0; // failure rate at f_max, unit: 1/second
  double f_max = 1.0;
};

struct Server {
  ServerId id = kInvalidServer;
  int host_id = -1;
  double S = 0.0;
  std::string name;
  std::string profile_name;
  std::string layer_name;
  double time_factor = 1.0;
  std::vector<double> freq_levels;
  DvfsPowerParams power;
  ReliabilityParams rel;

  double f_max_ratio() const {
    if (freq_levels.empty()) return 1.0;
    return *std::max_element(freq_levels.begin(), freq_levels.end());
  }

  double snap_to_level(double f) const {
    if (freq_levels.empty()) return f;
    auto it = std::min_element(
        freq_levels.begin(), freq_levels.end(),
        [f](double a, double b) { return std::abs(a - f) < std::abs(b - f); });
    return *it;
  }
};

struct Host {
  int id = -1;
  HostType type = HostType::Edge;
  double bandwidth = 0.0; // bytes/sec
  std::vector<ServerId> servers;
  std::string name;
};

class ResourcePool {
 public:
  std::vector<Host> hosts;
  std::vector<Server> servers;
  std::vector<int> server_to_host;

 public:
  void clear() {
    hosts.clear();
    servers.clear();
    server_to_host.clear();
  }

  size_t num_hosts() const { return hosts.size(); }
  size_t num_servers() const { return servers.size(); }

  Host& host(int hid) {
    if (hid < 0 || static_cast<size_t>(hid) >= hosts.size()) {
      throw std::out_of_range("host id");
    }
    return hosts[static_cast<size_t>(hid)];
  }

  const Host& host(int hid) const {
    if (hid < 0 || static_cast<size_t>(hid) >= hosts.size()) {
      throw std::out_of_range("host id");
    }
    return hosts[static_cast<size_t>(hid)];
  }

  Server& server(ServerId sid) {
    if (sid < 0 || static_cast<size_t>(sid) >= servers.size()) {
      throw std::out_of_range("server id");
    }
    return servers[static_cast<size_t>(sid)];
  }

  const Server& server(ServerId sid) const {
    if (sid < 0 || static_cast<size_t>(sid) >= servers.size()) {
      throw std::out_of_range("server id");
    }
    return servers[static_cast<size_t>(sid)];
  }

  const Host& host_of_server(ServerId sid) const {
    if (sid < 0 || static_cast<size_t>(sid) >= server_to_host.size()) {
      throw std::out_of_range("server id");
    }
    return host(server_to_host[static_cast<size_t>(sid)]);
  }

  double bandwidth_of_server(ServerId sid) const {
    const double bw = host_of_server(sid).bandwidth;
    return (bw > 1e-9) ? bw : 1e-9;
  }

  int add_host(Host h) {
    h.id = static_cast<int>(hosts.size());
    hosts.push_back(std::move(h));
    return hosts.back().id;
  }

  ServerId add_server(Server s) {
    s.id = static_cast<ServerId>(servers.size());
    servers.push_back(std::move(s));
    server_to_host.push_back(servers.back().host_id);
    if (servers.back().host_id >= 0) {
      host(servers.back().host_id).servers.push_back(servers.back().id);
    }
    return servers.back().id;
  }
};

struct EdgeServerSpec {
  double bandwidth = 0.0;
  std::string name;
  std::string profile_name;
  std::string layer_name;
  double time_factor = 1.0;
  double S = 0.0;
  std::vector<double> freq_levels;
  DvfsPowerParams power;
  ReliabilityParams rel;
};

inline ServerId add_edge_server(ResourcePool& pool, const EdgeServerSpec& spec) {
  Host h;
  h.type = HostType::Edge;
  h.bandwidth = spec.bandwidth;
  h.name = spec.name;
  const int hid = pool.add_host(std::move(h));

  Server server;
  server.host_id = hid;
  server.name = spec.name;
  server.profile_name = spec.profile_name;
  server.layer_name = spec.layer_name;
  server.time_factor = spec.time_factor;
  server.S = spec.S;
  server.freq_levels = spec.freq_levels;
  server.power = spec.power;
  server.rel = spec.rel;
  return pool.add_server(std::move(server));
}

}  // namespace qhh
