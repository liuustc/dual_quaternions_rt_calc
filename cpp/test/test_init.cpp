// C++ port of Python/test_init.py -- verifies DLT init matches the MATLAB
// reference (x0_dqt_all.txt) by rotation-matrix distance and reprojection RMSE.
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "data_io.h"
#include "geometry_utils.h"

namespace {

double frob3(const Eigen::Matrix3d& A) {
  double s = 0.0;
  for (int i = 0; i < 9; ++i) {
    const double v = A.data()[i];
    s += v * v;
  }
  return std::sqrt(s);
}

}  // namespace

int run(int argc, char** argv) {
  std::string param_dir =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/cali_09/param";
  std::string data_dir =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/cali_09";
  std::string ref_path =
      "D:/20200102/to_liuhui_20200330/dual_quaternions_rt_calc/x0_dqt_all.txt";
  if (argc >= 4) {
    param_dir = argv[1];
    data_dir = argv[2];
    ref_path = argv[3];
  }

  const int N = 78;

  Eigen::MatrixXd As_m = {};
  Eigen::MatrixXd w3d = {};
  Eigen::MatrixXd ref = {};
  if (!load_matrix(param_dir + "/As_k3r_new.txt", As_m)) {
    throw std::runtime_error("cannot load As_k3r_new.txt");
  }
  if (!load_matrix(param_dir + "/w3d_bazi_mean.txt", w3d)) {
    throw std::runtime_error("cannot load w3d_bazi_mean.txt");
  }
  if (!load_matrix(ref_path, ref) || ref.rows() != N || ref.cols() != 8) {
    throw std::runtime_error("cannot load reference " + ref_path);
  }
  const Eigen::Matrix3d As = As_m.topLeftCorner(3, 3);

  double max_r_diff = 0.0;
  double max_reproj = 0.0;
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

    dq::Vec8 x0 = {};
    double init_err = 0.0;
    dq::get_dual_quaternions_init_val(w, uv, As, x0, init_err);
    const Eigen::Matrix<double, 3, 4> my_rt = dq::get_rt(x0);

    dq::Vec8 xref = {};
    for (int j = 0; j < 8; ++j) {
      xref[j] = ref(idx - 1, j);
    }
    const Eigen::Matrix<double, 3, 4> ref_rt = dq::get_rt(xref);

    const double r_diff =
        std::min(frob3(my_rt.leftCols<3>() - ref_rt.leftCols<3>()),
                 frob3(my_rt.leftCols<3>() + ref_rt.leftCols<3>()));
    const Eigen::VectorXd re = dq::get_reprojection_error(As, my_rt, uv, w);
    const double reproj_rmse = std::sqrt(re.squaredNorm() / re.size());

    max_r_diff = std::max(max_r_diff, r_diff);
    max_reproj = std::max(max_reproj, reproj_rmse);
    const bool ok = r_diff < 1e-3 && reproj_rmse < 5.0;
    if (!ok) {
      all_pass = false;
    }
    std::printf("[%2d] R_diff=%.1e  reproj=%.3fpx  %s\n", idx, r_diff,
                reproj_rmse, ok ? "OK" : "FAIL");
  }

  std::printf("\nMax R diff: %.1e\n", max_r_diff);
  std::printf("Max reprojection RMSE: %.3fpx\n", max_reproj);
  if (all_pass) {
    std::printf(
        "PASS -- rotation matches reference, reprojection < 5px for "
        "all images\n");
  } else {
    std::printf("FAIL\n");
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
