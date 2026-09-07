// Port of Python/main.py -- dual quaternion camera pose estimation on the
// calibration image set. All data paths come from config.json (shared with
// the Python implementation). Usage: dq_main [config_json]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "config.h"
#include "data_io.h"
#include "geometry_utils.h"

namespace {

void process_image(const dq::Config& cfg, int idx, const Eigen::Matrix3d& As,
                   const Eigen::MatrixXd& w3d_all, double& reproj_err,
                   double& c1, double& c2, double& runtime_s) {
  Eigen::MatrixXd uv_raw = {};
  Eigen::MatrixXd w = {};
  Eigen::MatrixXd uv = {};
  if (!load_matrix(cfg.image_points_path(idx), uv_raw)) {
    throw std::runtime_error("cannot load " + cfg.image_points_path(idx));
  }
  match_points(w3d_all, uv_raw, w, uv);
  if (w.rows() == 0) {
    throw std::runtime_error("no matched points for image " +
                             std::to_string(idx));
  }

  const auto t0 = std::chrono::steady_clock::now();
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(w, uv, As, x0, init_err);
  const dq::LmOutput res = dq::optimize_dual_quaternions(x0, As, uv, w);
  const auto t1 = std::chrono::steady_clock::now();

  reproj_err = res.reproj_mean_err;
  c1 = res.c_err(0);
  c2 = res.c_err(1);
  runtime_s = std::chrono::duration<double>(t1 - t0).count();
  (void)init_err;
}

}  // namespace

int run(int argc, char** argv) {
  const dq::Config cfg = dq::load_config(dq::resolve_config_path(argc, argv));
  const int N = cfg.num_images;

  Eigen::MatrixXd As_m = {};
  Eigen::MatrixXd w3d = {};
  if (!load_matrix(cfg.intrinsics_path(), As_m) || As_m.rows() != 3 ||
      As_m.cols() != 3) {
    throw std::runtime_error("cannot load " + cfg.intrinsics_path());
  }
  if (!load_matrix(cfg.world_points_path(), w3d)) {
    throw std::runtime_error("cannot load " + cfg.world_points_path());
  }
  const Eigen::Matrix3d As = As_m.topLeftCorner(3, 3);

  std::map<int, std::pair<double, double>> ref;
  if (!load_result_txt(cfg.result_txt, ref)) {
    throw std::runtime_error("cannot load " + cfg.result_txt);
  }

  std::vector<double> err_collect(N), time_collect(N);

  const auto t_total0 = std::chrono::steady_clock::now();
  for (int idx = 1; idx <= N; ++idx) {
    std::printf("Image %d\n", idx);
    double reproj_err = 0.0;
    double c1 = 0.0;
    double c2 = 0.0;
    double tm = 0.0;
    process_image(cfg, idx, As, w3d, reproj_err, c1, c2, tm);
    std::printf(
        "reproject mean error %.3fpx, constrain error [ %e, %e ], runtime "
        "%.3fs\n\n",
        reproj_err, c1, c2, tm);
    err_collect[idx - 1] = reproj_err;
    time_collect[idx - 1] = tm;
  }
  const double dt =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0)
          .count();

  std::printf("\n%-5s  %-12s  %-10s\n", "index", "error_pix", "runtime_s");
  std::printf("%s\n", std::string(32, '-').c_str());
  for (int i = 0; i < N; ++i) {
    std::printf("%5d  %12.6f  %10.6f\n", i + 1, err_collect[i],
                time_collect[i]);
  }
  std::printf("\ntotal runtime: %.4fs\n", dt);

  std::printf("\n%s\n", std::string(55, '=').c_str());
  std::printf("Compare with MATLAB result.txt\n");
  std::printf("%s\n", std::string(55, '=').c_str());
  std::printf("%3s  %10s  %10s  %10s  %s\n", "idx", "cpp_err", "mat_err",
              "diff", "status");
  std::printf("%s\n", std::string(55, '-').c_str());

  double max_diff = 0.0;
  bool all_pass = true;
  for (int i = 0; i < N; ++i) {
    const int idx = i + 1;
    const double cpp_err = err_collect[i];
    const auto it = ref.find(idx);
    if (it == ref.end()) {
      throw std::runtime_error("missing reference for image " +
                               std::to_string(idx));
    }
    const double mat_err = it->second.first;
    const double diff = std::fabs(cpp_err - mat_err);
    max_diff = std::max(max_diff, diff);
    const bool ok = diff < 1e-3;
    if (!ok) {
      all_pass = false;
    }
    std::printf("%3d  %10.6f  %10.6f  %10.2e  %s\n", idx, cpp_err, mat_err,
                diff, ok ? "OK" : "FAIL");
  }
  std::printf("%s\n", std::string(55, '-').c_str());
  std::printf("Max diff: %.2e\n", max_diff);
  if (all_pass) {
    std::printf("PASS -- all reprojection errors match MATLAB (< 1e-3)\n");
  } else {
    std::printf("FAIL -- some errors diverge\n");
  }
  return all_pass ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("ERROR: %s\n", e.what());
    return 1;
  }
}
