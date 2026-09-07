#pragma once

#include <string>

namespace dq {

// Resolved configuration. All dir/file paths are absolute (relative entries
// in config.json are resolved against the config file's own directory).
struct Config {
  std::string param_dir;
  std::string data_dir;
  std::string intrinsics_file;
  std::string world_points_file;
  std::string image_points_file;
  std::string result_txt;
  std::string x0_dqt_all_txt;
  int num_images = 78;

  std::string intrinsics_path() const;
  std::string world_points_path() const;
  // Path to the 2D points file of image idx (1-based).
  std::string image_points_path(int idx) const;
};

// Load and resolve a config.json. Throws std::runtime_error on
// missing/invalid file or missing keys.
Config load_config(const std::string& path);

// Search for "config.json" starting at the current working directory and
// walking up parent directories (covers running from repo root, cpp/,
// cpp/build/, Python/, ...). Throws std::runtime_error if not found.
std::string find_config_file();

// argv convenience: explicit path if argc >= 2, else find_config_file().
std::string resolve_config_path(int argc, char** argv);

}  // namespace dq
