#include "config.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;

namespace dq {

namespace {

std::string require_string(const nlohmann::json& j, const char* key) {
  if (!j.contains(key) || !j.at(key).is_string()) {
    throw std::runtime_error(std::string("config: missing string key '") +
                             key + "'");
  }
  return j.at(key).get<std::string>();
}

std::string resolve_path(const fs::path& base, const std::string& p) {
  const fs::path fp(p);
  if (fp.is_absolute()) {
    return fp.lexically_normal().string();
  }
  return (base / fp).lexically_normal().string();
}

}  // namespace

std::string Config::intrinsics_path() const {
  return (fs::path(param_dir) / intrinsics_file).string();
}

std::string Config::world_points_path() const {
  return (fs::path(param_dir) / world_points_file).string();
}

std::string Config::image_points_path(int idx) const {
  return (fs::path(data_dir) / std::to_string(idx) / image_points_file)
      .string();
}

Config load_config(const std::string& path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("config: cannot open " + path);
  }
  std::stringstream ss;
  ss << f.rdbuf();

  nlohmann::json j;
  try {
    j = nlohmann::json::parse(ss.str());
  } catch (const nlohmann::json::exception& e) {
    throw std::runtime_error("config: invalid JSON in " + path + ": " +
                             e.what());
  }
  if (!j.contains("data") || !j.contains("pipeline")) {
    throw std::runtime_error("config: need 'data' and 'pipeline' sections");
  }
  const nlohmann::json& d = j.at("data");
  const nlohmann::json& p = j.at("pipeline");
  if (!p.contains("num_images") || !p.at("num_images").is_number_integer()) {
    throw std::runtime_error("config: missing integer key 'num_images'");
  }

  const fs::path base = fs::absolute(path).parent_path();

  Config cfg;
  cfg.param_dir = resolve_path(base, require_string(d, "param_dir"));
  cfg.data_dir = resolve_path(base, require_string(d, "data_dir"));
  cfg.intrinsics_file = require_string(d, "intrinsics_file");
  cfg.world_points_file = require_string(d, "world_points_file");
  cfg.image_points_file = require_string(d, "image_points_file");
  cfg.result_txt = resolve_path(base, require_string(d, "result_txt"));
  cfg.x0_dqt_all_txt = resolve_path(base, require_string(d, "x0_dqt_all_txt"));
  cfg.num_images = p.at("num_images").get<int>();
  return cfg;
}

std::string find_config_file() {
  fs::path dir = fs::current_path();
  for (int depth = 0; depth < 10; ++depth) {
    const fs::path candidate = dir / "config.json";
    if (fs::exists(candidate)) {
      return candidate.string();
    }
    if (!dir.has_parent_path() || dir.parent_path() == dir) {
      break;
    }
    dir = dir.parent_path();
  }
  throw std::runtime_error(
      "config: config.json not found in current directory or any parent");
}

std::string resolve_config_path(int argc, char** argv) {
  if (argc >= 2) {
    return argv[1];
  }
  return find_config_file();
}

}  // namespace dq
