#include "qhh/io/dax_reader.h"
#include "../third_party/tinyxml2/tinyxml2.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <fstream>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace qhh {

struct FileRec {
  std::string name;
  double size = 0.0;
};

struct RawTask {
  int id_num = -1;
  double runtime_xml = 0.0;  
  std::vector<FileRec> IFile;
  std::vector<FileRec> OFile;
  std::unordered_set<std::string> ONameSet;
};

static const char* local_name(const char* full) {
  if (!full) return "";
  const char* p = std::strchr(full, ':');
  return p ? (p + 1) : full;
}

static bool is_elem(const tinyxml2::XMLElement* e, const char* name) {
  return e && std::string(local_name(e->Name())) == name;
}

static std::string get_str_attr(const tinyxml2::XMLElement* e, const char* k) {
  const char* v = e ? e->Attribute(k) : nullptr;
  return (v && *v) ? std::string(v) : std::string();
}

static int readID_like_xy(const std::string& id) {
  int ret = 0;
  for (char c : id) {
    if (c >= '0' && c <= '9') ret = ret * 10 + (c - '0');
  }
  return ret;
}

static double parse_double_attr(const tinyxml2::XMLElement* e, const char* k) {
  if (!e) return 0.0;
  double v = 0.0;
  if (e->QueryDoubleAttribute(k, &v) == tinyxml2::XML_SUCCESS) {
    return std::fabs(v);
  }
  return 0.0;
}

static std::string uses_filename(const tinyxml2::XMLElement* uses) {
  std::string f = get_str_attr(uses, "file");
  if (!f.empty()) return f;
  f = get_str_attr(uses, "name");
  if (!f.empty()) return f;
  f = get_str_attr(uses, "lfn");
  return f;
}

static std::string read_all_bytes(const std::string& path) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin) {
    std::ostringstream oss;
    oss << "open dax file failed: " << path
        << " | errno=" << errno
        << " | msg=" << (std::strerror(errno) ? std::strerror(errno) : "(null)");
    throw std::runtime_error(oss.str());
  }
  std::string data;
  fin.seekg(0, std::ios::end);
  std::streamoff sz = fin.tellg();
  if (sz < 0) sz = 0;
  data.resize((size_t)sz);
  fin.seekg(0, std::ios::beg);
  if (sz > 0) fin.read(&data[0], sz);
  return data;
}

Workflow read_workflow_from_dax_xy_style(const std::string& dax_path,
                                        double pa_average,
                                        double bandwidth_average,
                                        double runtime_low,
                                        double runtime_high,
                                        double random_edge_min,
                                        double random_edge_max,
                                        uint64_t seed)
{
    using namespace tinyxml2;


    if (pa_average <= 0.0) pa_average = 2e9;

    if (!(bandwidth_average > 0.0)) {
        throw std::runtime_error("read_workflow_from_dax_xy_style: bandwidth_average must be > 0");
    }

    if (!(runtime_low > 0.0)) runtime_low = 10.0;
    if (runtime_high < runtime_low) runtime_high = runtime_low;


    if (!(random_edge_min > 0.0)) random_edge_min = 1e-6;
    if (random_edge_max < random_edge_min) random_edge_max = random_edge_min;

    const std::string xml = read_all_bytes(dax_path);

    XMLDocument doc;
    const XMLError err = doc.Parse(xml.data(), xml.size());
    if (err != XML_SUCCESS) {
        std::ostringstream oss;
        oss << "read dax failed: " << dax_path
            << " | tinyxml2=" << doc.ErrorIDToName(err)
            << " | msg=" << (doc.ErrorStr() ? doc.ErrorStr() : "(null)");
        throw std::runtime_error(oss.str());
    }

    const XMLElement* root = doc.RootElement();
    if (!root) throw std::runtime_error("invalid dax: root element is null: " + dax_path);
    if (std::string(local_name(root->Name())) != "adag") {
        std::ostringstream oss;
        oss << "invalid dax: root is not <adag>, got <" << local_name(root->Name()) << ">";
        throw std::runtime_error(oss.str());
    }


    struct RawId { int id_num = -1; };
    std::vector<RawId> raws;
    raws.reserve(1024);

    for (const XMLElement* e = root->FirstChildElement(); e; e = e->NextSiblingElement()) {
        if (!is_elem(e, "job")) continue;
        RawId r;
        r.id_num = readID_like_xy(get_str_attr(e, "id"));
        raws.push_back(r);
    }
    if (raws.empty()) throw std::runtime_error("no jobs in dax");

    std::sort(raws.begin(), raws.end(),
              [](const RawId& a, const RawId& b){ return a.id_num < b.id_num; });

    const int n = (int)raws.size();
    std::unordered_map<int,int> idnum_to_oldidx;
    idnum_to_oldidx.reserve((size_t)n * 2);
    for (int i = 0; i < n; ++i) idnum_to_oldidx[raws[i].id_num] = i;


    std::vector<std::vector<int>> parents_old(n);
    std::vector<std::vector<int>> children_old(n);

    for (const XMLElement* child = root->FirstChildElement(); child; child = child->NextSiblingElement()) {
        if (!is_elem(child, "child")) continue;

        const int child_idnum = readID_like_xy(get_str_attr(child, "ref"));
        auto itc = idnum_to_oldidx.find(child_idnum);
        if (itc == idnum_to_oldidx.end()) continue;
        const int c = itc->second;

        for (const XMLElement* parent = child->FirstChildElement(); parent; parent = parent->NextSiblingElement()) {
            if (!is_elem(parent, "parent")) continue;

            const int parent_idnum = readID_like_xy(get_str_attr(parent, "ref"));
            auto itp = idnum_to_oldidx.find(parent_idnum);
            if (itp == idnum_to_oldidx.end()) continue;
            const int p = itp->second;

            parents_old[c].push_back(p);
            children_old[p].push_back(c);
        }
    }


    std::vector<int> indeg(n, 0);
    for (int i = 0; i < n; ++i) indeg[i] = (int)parents_old[i].size();

    std::queue<int> q;
    for (int i = 0; i < n; ++i) if (indeg[i] == 0) q.push(i);

    std::vector<int> topo_old;
    topo_old.reserve(n);
    while (!q.empty()) {
        const int u = q.front(); q.pop();
        topo_old.push_back(u);
        for (int v : children_old[u]) {
            if (--indeg[v] == 0) q.push(v);
        }
    }
    if ((int)topo_old.size() != n) throw std::runtime_error("graph is not DAG");

    std::vector<int> old_to_new(n, -1);
    for (int new_id = 0; new_id < n; ++new_id) old_to_new[topo_old[new_id]] = new_id;

    // ========= 4) RNG & 分布 =========
    std::mt19937_64 rng;
    if (seed == 0) {
        std::random_device rd;
        rng.seed(((uint64_t)rd() << 32) ^ (uint64_t)rd());
    } else {
        rng.seed(seed);
    }

    std::uniform_real_distribution<double> dist_rt(runtime_low, runtime_high);

    std::uniform_real_distribution<double> dist_comm_time(random_edge_min, random_edge_max);

    auto gen_bytes_from_time = [&](double t_sec) -> double {
        // bytes = time * avg_bandwidth
        const double b = t_sec * bandwidth_average;

        if (!std::isfinite(b) || b < 1.0) return 1.0;
        return b;
    };


    Workflow wf;
    wf.resize((size_t)n);

    // 5.1 workload + parents
    for (int old = 0; old < n; ++old) {
        const int jid = old_to_new[old];
        Job& job = wf.jobs[(size_t)jid];

        const double runtime_sec = std::max(1e-6, dist_rt(rng));
        job.workload = runtime_sec * pa_average;

        job.parents.clear();
        job.parents.reserve(parents_old[old].size());
        for (int p_old : parents_old[old]) {
            job.parents.push_back((JobId)old_to_new[p_old]);
        }
    }
    wf.build_children_from_parents();


    for (int old = 0; old < n; ++old) {
        const int jid = old_to_new[old];
        Job& job = wf.jobs[(size_t)jid];


        job.in_from_parent.clear();
        for (JobId pid : job.parents) {
            const double t_sec = dist_comm_time(rng);
            job.in_from_parent[pid] = gen_bytes_from_time(t_sec);
        }


        job.data_up   = gen_bytes_from_time(dist_comm_time(rng));
        job.data_down = gen_bytes_from_time(dist_comm_time(rng));
    }

    return wf;
}


} // namespace qhh
