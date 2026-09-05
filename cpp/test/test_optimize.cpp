// C++ port of Python/test_optimize.py -- runs the full pipeline (DLT init + LM
// optimize) for all 78 images and compares reprojection errors with the MATLAB
// result.txt.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "data_io.h"
#include "geometry_utils.h"

int run(int argc, char** argv) {
  std::string param_dir =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/cali_09/param";
  std::string data_dir =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/cali_09";
  std::string result_path =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/result.txt";
  if (argc >= 4) {
    param_dir = argv[1];
    data_dir = argv[2];
    result_path = argv[3];
  }

  const int N = 78;

  Eigen::MatrixXd As_m = {};
  Eigen::MatrixXd w3d = {};
  if (!load_matrix(param_dir + "/As_k3r_new.txt", As_m)) {
    throw std::runtime_error("cannot load As_k3r_new.txt");
  }
  if (!load_matrix(param_dir + "/w3d_bazi_mean.txt", w3d)) {
    throw std::runtime_error("cannot load w3d_bazi_mean.txt");
  }
  const Eigen::Matrix3d As = As_m.topLeftCorner(3, 3);

  std::map<int, std::pair<double, double>> ref;
  if (!load_result_txt(result_path, ref)) {
    throw std::runtime_error("cannot load " + result_path);
  }

  std::printf("%3s  %10s  %10s  %10s  %5s\n", "idx", "cpp_err", "mat_err",
              "diff", "status");
  std::printf("%s\n", std::string(50, '-').c_str());

  double max_err_diff = 0.0;
  bool all_pass = true;

  for (int idx = 1; idx <= N; ++idx) {
    Eigen::MatrixXd uv_raw = {};
    Eigen::MatrixXd w = {};
    Eigen::MatrixXd uv = {};
    const std::string path =
        data_dir + "/" + std::to_string(idx) + "/uv_without_distortion.txt";
    if (!load_matrix(path, uv_raw)) {
      throw std::runtime_error("cannot load " + path);
    }
    match_points(w3d, uv_raw, w, uv);

    const auto t0 = std::chrono::steady_clock::now();
    dq::Vec8 x0 = {};
    double init_err = 0.0;
    dq::get_dual_quaternions_init_val(w, uv, As, x0, init_err);
    const dq::LmOutput res = dq::optimize_dual_quaternions(x0, As, uv, w);
    const auto t1 = std::chrono::steady_clock::now();
    (void)init_err;

    const auto it = ref.find(idx);
    if (it == ref.end()) {
      throw std::runtime_error("missing reference for image " +
                               std::to_string(idx));
    }
    const double mat_err = it->second.first;
    const double diff = std::fabs(res.reproj_mean_err - mat_err);
    max_err_diff = std::max(max_err_diff, diff);
    const bool ok = diff < 1e-3;
    if (!ok) {
      all_pass = false;
    }
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    std::printf("%3d  %10.6f  %10.6f  %10.2e  %5s\n", idx, res.reproj_mean_err,
                mat_err, diff, ok ? "OK" : "FAIL");
    std::fflush(stdout);
    (void)elapsed;
  }

  std::printf("\nMax error diff: %.2e\n", max_err_diff);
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
