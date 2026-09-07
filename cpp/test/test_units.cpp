// Unit tests for the dq library public API (get_rt, get_reprojection_error,
// constrain_error, get_dual_quaternions_init_val, optimize_dual_quaternions,
// config/data_io). Self-contained on synthetic data; no calibration files
// needed (the config-loader test writes its own temp config).
// Internal helpers (normalize/dlt/shepperd internals) are covered by the
// Python unit tests (Python/test_units.py).
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "config.h"
#include "data_io.h"
#include "geometry_utils.h"
#include "geometry_utils_detail.h"

namespace {

int g_fail = 0;

// Deterministic pseudo-random source (LCG), uniform in [-0.5, 0.5).
struct Lcg {
  unsigned long long state;
  explicit Lcg(unsigned long long seed) : state(seed) {}
  double next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>((state >> 11) & ((1ULL << 52) - 1)) /
               static_cast<double>(1ULL << 52) -
           0.5;
  }
  Eigen::Vector3d vec3() { return Eigen::Vector3d(next(), next(), next()); }
};

void check(bool ok, const std::string& name, const std::string& detail = "") {
  if (ok) {
    std::printf("PASS  %s\n", name.c_str());
  } else {
    ++g_fail;
    std::printf("FAIL  %s  %s\n", name.c_str(), detail.c_str());
  }
}

double frob(const Eigen::Matrix3d& A) { return std::sqrt(A.squaredNorm()); }

// Rotation distance, sign-ambiguity aware.
double r_diff(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
  return std::min(frob(a - b), frob(a + b));
}

Eigen::Matrix3d axis_angle_to_R(const Eigen::Vector3d& axis_in, double angle) {
  const Eigen::Vector3d k = axis_in.normalized();
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  const double C = 1.0 - c;
  const double x = k(0);
  const double y = k(1);
  const double z = k(2);
  Eigen::Matrix3d R = {};
  R << c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s,
      c + y * y * C, y * z * C - x * s, z * x * C - y * s, z * y * C + x * s,
      c + z * z * C;
  return R;
}

// Unit quaternion [q0 q1 q2 q3] -> 3x3 rotation matrix.
Eigen::Matrix3d quat_to_R(const double q[4]) {
  const double q0 = q[0];
  const double q1 = q[1];
  const double q2 = q[2];
  const double q3 = q[3];
  Eigen::Matrix3d R = {};
  R << q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3),
      2 * (q0 * q2 + q1 * q3), 2 * (q0 * q3 + q1 * q2),
      q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1),
      2 * (q1 * q3 - q0 * q2), 2 * (q0 * q1 + q2 * q3),
      q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
  return R;
}

struct Scene {
  Eigen::Matrix3d As = {};
  Eigen::Matrix<double, 3, 4> rt_gt = {};
  Eigen::MatrixXd w = {};   // Nx4
  Eigen::MatrixXd uv = {};  // Nx3
};

Scene make_scene(int n, unsigned seed, double noise) {
  Scene sc;
  sc.As << 2000.0, 0.0, 800.0, 0.0, 2010.0, 600.0, 0.0, 0.0, 1.0;
  const Eigen::Matrix3d R = axis_angle_to_R({0.3, -0.5, 0.8}, 0.35);
  sc.rt_gt.leftCols<3>() = R;
  sc.rt_gt.col(3) = Eigen::Vector3d(120.0, -80.0, 950.0);

  // Deterministic pseudo-random points (LCG, no <random> dependence)
  unsigned long long state = seed;
  auto next = [&state]() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>((state >> 11) & ((1ULL << 52) - 1)) /
               static_cast<double>(1ULL << 52) -
           0.5;
  };
  sc.w = Eigen::MatrixXd(n, 4);
  for (int i = 0; i < n; ++i) {
    sc.w(i, 0) = next() * 600.0;
    sc.w(i, 1) = next() * 600.0;
    sc.w(i, 2) = next() * 300.0;
    sc.w(i, 3) = 1.0;
  }
  const Eigen::Matrix<double, 3, 4> P = sc.As * sc.rt_gt;
  sc.uv = Eigen::MatrixXd(n, 3);
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector4d X = sc.w.row(i).transpose();
    const Eigen::Vector3d pr = P * X;
    const double nu = (noise > 0.0) ? noise * next() * 2.0 : 0.0;
    const double nv = (noise > 0.0) ? noise * next() * 2.0 : 0.0;
    sc.uv(i, 0) = pr(0) / pr(2) + nu;
    sc.uv(i, 1) = pr(1) / pr(2) + nv;
    sc.uv(i, 2) = 1.0;
  }
  return sc;
}

// ---------------------------------------------------------------- get_rt

void test_get_rt_identity() {
  dq::Vec8 x = {};
  x << 1, 0, 0, 0, 0, 0, 0, 0;
  const auto Rt = dq::get_rt(x);
  check((Rt.leftCols<3>() - Eigen::Matrix3d::Identity()).squaredNorm() < 1e-24 &&
            Rt.col(3).squaredNorm() < 1e-24,
        "get_rt_identity");
}

void test_get_rt_known_rotation() {
  // 90 deg about z: q = [cos45, 0, 0, sin45]
  const double s = std::sqrt(0.5);
  dq::Vec8 x = {};
  x << s, 0, 0, s, 0, 0, 0, 0;
  Eigen::Matrix3d R_expected = {};
  R_expected << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  check(frob(dq::get_rt(x).leftCols<3>() - R_expected) < 1e-12,
        "get_rt_known_rotation");
}

void test_get_rt_translation_column() {
  // p = 0.5 * [0,t] * q_conj (quaternion product) must reproduce t
  const double q0 = 0.5, q1 = 0.5, q2 = 0.5, q3 = 0.5;
  const Eigen::Vector3d t(3.0, -7.0, 11.0);
  const double p0 = 0.5 * (-t(0) * q1 - t(1) * q2 - t(2) * q3);
  const double px = 0.5 * (t(0) * q0 + t(1) * q3 - t(2) * q2);
  const double py = 0.5 * (-t(0) * q3 + t(1) * q0 + t(2) * q1);
  const double pz = 0.5 * (t(0) * q2 - t(1) * q1 + t(2) * q0);
  dq::Vec8 x = {};
  x << q0, q1, q2, q3, p0, px, py, pz;
  check((dq::get_rt(x).col(3) - t).norm() < 1e-12, "get_rt_translation_column");
}

// ---------------------------------------------------------------- reprojection

void test_reprojection_zero_and_layout() {
  const Scene sc = make_scene(5, 3, 0.0);
  const Eigen::VectorXd err =
      dq::get_reprojection_error(sc.As, sc.rt_gt, sc.uv, sc.w);
  check(err.size() == 10 && err.cwiseAbs().maxCoeff() < 1e-8,
        "reprojection_zero_and_layout");

  Eigen::MatrixXd uv_bad = sc.uv;
  uv_bad(2, 0) += 4.0;  // u of point 2
  uv_bad(4, 1) -= 2.0;  // v of point 4
  const Eigen::VectorXd e2 =
      dq::get_reprojection_error(sc.As, sc.rt_gt, uv_bad, sc.w);
  const bool layout_ok = std::fabs(e2(2) - 4.0) < 1e-9 &&
                         std::fabs(e2(5 + 4) + 2.0) < 1e-9 &&
                         std::fabs(e2(0)) < 1e-9 && std::fabs(e2(5)) < 1e-9;
  check(layout_ok, "reprojection_layout_u_then_v");
}

// ---------------------------------------------------------------- init value

void test_init_recovers_pose_noise_free() {
  const Scene sc = make_scene(25, 42, 0.0);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const auto Rt = dq::get_rt(x0);
  const Eigen::Vector2d c = dq::constrain_error(x0);
  check(r_diff(Rt.leftCols<3>(), sc.rt_gt.leftCols<3>()) < 1e-6 &&
            (Rt.col(3) - sc.rt_gt.col(3)).norm() < 1e-4 && init_err < 1e-6 &&
            std::fabs(c(0)) < 1e-8 && std::fabs(c(1)) < 1e-6,
        "init_recovers_pose_noise_free");
}

void test_init_tolerates_noise() {
  const Scene sc = make_scene(40, 5, 0.5);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const auto Rt = dq::get_rt(x0);
  check(r_diff(Rt.leftCols<3>(), sc.rt_gt.leftCols<3>()) < 0.02 &&
            init_err < 2.0,
        "init_tolerates_noise");
}

void test_init_reconstruction_check_throws() {
  // N >= 6 but grossly inconsistent correspondences (random uv): DLT then
  // SVD projection still yields a valid rotation, so instead verify the
  // documented failure mode with too few points (dlt needs >= 6).
  const Scene sc = make_scene(5, 9, 0.0);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  bool threw = false;
  try {
    dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "init_throws_on_too_few_points");
}

// ---------------------------------------------------------------- constraints

void test_constrain_error_values() {
  dq::Vec8 x = {};
  x << 2.0, 0, 0, 0, 1.0, 0, 0, 0;  // |q|^2 = 4, q.p = 2
  const Eigen::Vector2d c = dq::constrain_error(x);
  check(std::fabs(c(0) - 3.0) < 1e-15 && std::fabs(c(1) - 2.0) < 1e-15,
        "constrain_error_values");
}

void test_constrain_error_zero_on_valid_dq() {
  const Scene sc = make_scene(10, 13, 0.0);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const Eigen::Vector2d c = dq::constrain_error(x0);
  check(std::fabs(c(0)) < 1e-10 && std::fabs(c(1)) < 1e-8,
        "constrain_error_zero_on_valid_dq");
}

// ---------------------------------------------------------------- LM

void test_lm_converges_noisy_scene() {
  const Scene sc = make_scene(40, 33, 0.5);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const dq::LmOutput res =
      dq::optimize_dual_quaternions(x0, sc.As, sc.uv, sc.w);
  check(res.reproj_mean_err < 1.0 && std::fabs(res.c_err(0)) < 1e-6 &&
            r_diff(res.rt.leftCols<3>(), sc.rt_gt.leftCols<3>()) < 0.01 &&
            (res.rt.col(3) - sc.rt_gt.col(3)).norm() /
                    sc.rt_gt.col(3).norm() <
                0.01,
        "lm_converges_noisy_scene");
}

void test_lm_noise_free_exact() {
  const Scene sc = make_scene(30, 77, 0.0);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const dq::LmOutput res =
      dq::optimize_dual_quaternions(x0, sc.As, sc.uv, sc.w);
  check(res.reproj_mean_err < 1e-6 &&
            r_diff(res.rt.leftCols<3>(), sc.rt_gt.leftCols<3>()) < 1e-6,
        "lm_noise_free_exact");
}

void test_lm_idempotent_at_optimum() {
  const Scene sc = make_scene(30, 55, 0.3);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  const dq::LmOutput r1 =
      dq::optimize_dual_quaternions(x0, sc.As, sc.uv, sc.w);
  const dq::LmOutput r2 =
      dq::optimize_dual_quaternions(r1.x, sc.As, sc.uv, sc.w);
  check(r2.reproj_mean_err <= r1.reproj_mean_err + 1e-9 &&
            (r1.x - r2.x).cwiseAbs().maxCoeff() < 1e-6,
        "lm_idempotent_at_optimum");
}

// ---------------------------------------------------------------- data_io

void test_match_points_basic() {
  Eigen::MatrixXd w3d(3, 4);
  w3d << 1, 2, 3, 100, 4, 5, 6, 200, 7, 8, 9, 300;
  Eigen::MatrixXd uv(2, 3);
  uv << 10, 20, 300, 30, 40, 100;  // ids 300 and 100, reversed order
  Eigen::MatrixXd w = {};
  Eigen::MatrixXd uvm = {};
  match_points(w3d, uv, w, uvm);
  // matches sorted ascending by id: 100 -> w3d row 0 / uv row 1, then 300
  const bool ok = w.rows() == 2 && uvm.rows() == 2 && w(0, 0) == 1 &&
                  w(1, 0) == 7 && uvm(0, 0) == 30 && uvm(1, 0) == 10 &&
                  w(0, 3) == 1.0 && uvm(0, 2) == 1.0;
  check(ok, "match_points_basic");
}

void test_load_result_txt_skips_header() {
  namespace fs = std::filesystem;
  const fs::path tmp =
      fs::temp_directory_path() / "dq_test_result_header.txt";
  {
    std::ofstream f(tmp);
    f << "idx err time\n"
      << "--------------------------------\n"
      << " 1 0.076 0.31\n"
      << " 2 0.055 0.03\n";
  }
  std::map<int, std::pair<double, double>> ref;
  const bool ok_load = load_result_txt(tmp.string(), ref);
  check(ok_load && ref.size() == 2 && std::fabs(ref[1].first - 0.076) < 1e-12 &&
            std::fabs(ref[2].second - 0.03) < 1e-12,
        "load_result_txt_skips_header");
  fs::remove(tmp);
}

// ---------------------------------------------------------------- config

void test_config_load_and_resolve() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "dq_cfg_test";
  fs::create_directories(dir);
  const fs::path cfg_path = dir / "config.json";
  {
    std::ofstream f(cfg_path);
    f << R"({"data": {"param_dir": "p", "data_dir": "d",
       "intrinsics_file": "a.txt", "world_points_file": "w.txt",
       "image_points_file": "u.txt", "result_txt": "r.txt",
       "x0_dqt_all_txt": "x.txt"}, "pipeline": {"num_images": 9}})";
  }
  const dq::Config cfg = dq::load_config(cfg_path.string());
  const std::string expect_param = (dir / "p").string();
  const std::string expect_uv = (dir / "d" / "2" / "u.txt").string();
  check(cfg.num_images == 9 && cfg.param_dir == expect_param &&
            cfg.image_points_path(2) == expect_uv &&
            cfg.intrinsics_path() == (dir / "p" / "a.txt").string(),
        "config_load_and_resolve");
  fs::remove_all(dir);
}

void test_config_missing_file_throws() {
  bool threw = false;
  try {
    dq::load_config("nonexistent_config.json");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "config_missing_file_throws");
}

void test_config_invalid_json_throws() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "dq_cfg_invalid.json";
  {
    std::ofstream f(tmp);
    f << "{ not json !!!";
  }
  bool threw = false;
  try {
    dq::load_config(tmp.string());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "config_invalid_json_throws");
  fs::remove(tmp);
}

void test_find_config_file_from_repo() {
  // ctest runs with the build dir as CWD (cpp/build): the repo-root
  // config.json must be found by walking up.
  bool ok = false;
  try {
    const std::string p = dq::find_config_file();
    const dq::Config cfg = dq::load_config(p);
    ok = cfg.num_images > 0;
  } catch (const std::exception&) {
    ok = false;
  }
  check(ok, "find_config_file_from_repo");
}

// ---------------------------------------------------------------- detail:
// normalize

void test_normalize_2d_properties() {
  Lcg rng(1);
  Eigen::MatrixXd pts(40, 3);
  for (int i = 0; i < 40; ++i) {
    pts(i, 0) = 500.0 + 400.0 * rng.next();
    pts(i, 1) = 400.0 + 300.0 * rng.next();
    pts(i, 2) = 1.0;
  }
  Eigen::MatrixXd normed = {};
  Eigen::MatrixXd T = {};
  dq::detail::normalize_points(pts, normed, T);
  const double cx = normed.col(0).mean();
  const double cy = normed.col(1).mean();
  double d = 0.0;
  for (int i = 0; i < 40; ++i) {
    d += std::sqrt(normed(i, 0) * normed(i, 0) + normed(i, 1) * normed(i, 1));
  }
  d /= 40.0;
  // T must reproduce the normalization: normed = (T * pts^T)^T
  const Eigen::MatrixXd via_T = (T * pts.transpose()).transpose();
  check(std::fabs(cx) < 1e-10 && std::fabs(cy) < 1e-10 &&
            std::fabs(d - std::sqrt(2.0)) < 1e-10 &&
            (via_T - normed).cwiseAbs().maxCoeff() < 1e-10,
        "normalize_2d_properties");
}

void test_normalize_3d_properties() {
  Lcg rng(2);
  Eigen::MatrixXd pts(50, 4);
  for (int i = 0; i < 50; ++i) {
    pts(i, 0) = 1000.0 * rng.next();
    pts(i, 1) = 600.0 * rng.next();
    pts(i, 2) = 1600.0 * rng.next();
    pts(i, 3) = 1.0;
  }
  Eigen::MatrixXd normed = {};
  Eigen::MatrixXd T = {};
  dq::detail::normalize_points(pts, normed, T);
  double d = 0.0;
  for (int i = 0; i < 50; ++i) {
    d += std::sqrt(normed(i, 0) * normed(i, 0) + normed(i, 1) * normed(i, 1) +
                   normed(i, 2) * normed(i, 2));
  }
  d /= 50.0;
  const Eigen::MatrixXd via_T = (T * pts.transpose()).transpose();
  check(normed.leftCols(3).colwise().mean().norm() < 1e-10 &&
            std::fabs(d - std::sqrt(2.0)) < 1e-10 &&
            (via_T - normed).cwiseAbs().maxCoeff() < 1e-10,
        "normalize_3d_properties");
}

// ---------------------------------------------------------------- detail:
// dlt

void test_dlt_recovers_projection_matrix() {
  const Scene sc = make_scene(20, 42, 0.0);
  const Eigen::Matrix<double, 3, 4> P_gt = sc.As * sc.rt_gt;
  const Eigen::Matrix<double, 3, 4> P = dq::detail::dlt(sc.w, sc.uv);
  // DLT is defined up to scale: align then compare
  double num = 0.0;
  double den = 0.0;
  for (int i = 0; i < 12; ++i) {
    num += P_gt.data()[i] * P.data()[i];
    den += P.data()[i] * P.data()[i];
  }
  const double scale = num / den;
  double max_diff = 0.0;
  for (int i = 0; i < 12; ++i) {
    max_diff = std::max(max_diff, std::fabs(P.data()[i] * scale - P_gt.data()[i]));
  }
  check(max_diff < 1e-6, "dlt_recovers_projection_matrix");
}

void test_dlt_throws_on_too_few_points() {
  const Scene sc = make_scene(5, 9, 0.0);
  bool threw = false;
  try {
    dq::detail::dlt(sc.w, sc.uv);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  check(threw, "dlt_throws_on_too_few_points");
}

void test_dlt_minimum_six_points_ok() {
  const Scene sc = make_scene(6, 9, 0.0);
  bool ok = true;
  try {
    dq::detail::dlt(sc.w, sc.uv);
  } catch (const std::exception&) {
    ok = false;
  }
  check(ok, "dlt_minimum_six_points_ok");
}

// ---------------------------------------------------------------- detail:
// shepperd

void test_shepperd_random_rotations() {
  Lcg rng(7);
  bool ok = true;
  for (int k = 0; k < 50; ++k) {
    const Eigen::Vector3d axis = rng.vec3();
    const double angle = rng.next() * 2.0 * 3.14159265358979323846;
    const Eigen::Matrix3d R = axis_angle_to_R(axis, angle);
    double q[4] = {0.0, 0.0, 0.0, 0.0};
    dq::detail::rotm_to_quat_shepperd(R, q);
    const double n =
        std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int i = 0; i < 4; ++i) {
      q[i] /= n;
    }
    if (r_diff(quat_to_R(q), R) >= 1e-12) {
      ok = false;
      break;
    }
  }
  check(ok, "shepperd_random_rotations");
}

void test_shepperd_180_degree_about_each_axis() {
  const double pi = 3.14159265358979323846;
  bool ok = true;
  for (int a = 0; a < 3; ++a) {
    Eigen::Vector3d axis = Eigen::Vector3d::Zero();
    axis(a) = 1.0;
    const Eigen::Matrix3d R = axis_angle_to_R(axis, pi);
    double q[4] = {0.0, 0.0, 0.0, 0.0};
    dq::detail::rotm_to_quat_shepperd(R, q);
    if (r_diff(quat_to_R(q), R) >= 1e-12) {
      ok = false;
    }
  }
  check(ok, "shepperd_180_degree_about_each_axis");
}

void test_shepperd_clamp_on_nonorthonormal_input() {
  const Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * 1.0001;
  double q[4] = {0.0, 0.0, 0.0, 0.0};
  dq::detail::rotm_to_quat_shepperd(R, q);
  const bool finite = std::isfinite(q[0]) && std::isfinite(q[1]) &&
                      std::isfinite(q[2]) && std::isfinite(q[3]);
  check(finite, "shepperd_clamp_on_nonorthonormal_input");
}

// ---------------------------------------------------------------- detail:
// solve_dual_part

void test_solve_dual_part_orthogonality_and_reconstruction() {
  Lcg rng(11);
  const Eigen::Matrix3d R = axis_angle_to_R({0.2, 0.6, -0.4}, 0.7);
  Eigen::Matrix<double, 3, 4> Rt = {};
  Rt.leftCols<3>() = R;
  Rt.col(3) = rng.vec3() * 200.0;
  double q[4] = {0.0, 0.0, 0.0, 0.0};
  dq::detail::rotm_to_quat_shepperd(R, q);
  if (q[0] < 0) {
    for (int i = 0; i < 4; ++i) {
      q[i] = -q[i];
    }
  }
  const Eigen::Vector4d p = dq::detail::solve_dual_part(Rt, q);
  const Eigen::Vector4d qv(q[0], q[1], q[2], q[3]);
  dq::Vec8 x = {};
  x << qv, p;
  const auto Rt2 = dq::get_rt(x);
  check(std::fabs(qv.dot(p)) < 1e-10 && frob(Rt2.leftCols<3>() - R) < 1e-10 &&
            (Rt2.col(3) - Rt.col(3)).norm() < 1e-10,
        "solve_dual_part_orthogonality_and_reconstruction");
}

// ---------------------------------------------------------------- detail:
// cost / jacobian

void test_cost_layout_6n() {
  const Scene sc = make_scene(8, 21, 0.0);
  dq::Vec8 x0 = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x0, init_err);
  dq::Vec8 x = x0;
  x[0] += 0.01;  // break c1
  x[4] += 0.02;  // break c2
  const dq::detail::CostContext ctx{sc.As, sc.uv, sc.w, 8};
  const Eigen::VectorXd r = dq::detail::cost(x, ctx);
  const Eigen::Vector2d c = dq::constrain_error(x);
  const Eigen::VectorXd re =
      dq::get_reprojection_error(sc.As, dq::get_rt(x), sc.uv, sc.w);
  bool ok = r.size() == 48;
  ok = ok && (r.head(16) - re).cwiseAbs().maxCoeff() < 1e-12;
  ok = ok && (r.segment(16, 16).array() - c(0)).abs().maxCoeff() < 1e-15;
  ok = ok && (r.segment(32, 16).array() - c(1)).abs().maxCoeff() < 1e-15;
  check(ok, "cost_layout_6n");
}

void test_jacobian_constraint_derivatives() {
  const Scene sc = make_scene(8, 23, 0.0);
  dq::Vec8 x = {};
  double init_err = 0.0;
  dq::get_dual_quaternions_init_val(sc.w, sc.uv, sc.As, x, init_err);
  const dq::detail::CostContext ctx{sc.As, sc.uv, sc.w, 8};
  const Eigen::MatrixXd J = dq::detail::jacobian(x, ctx);
  bool ok = J.rows() == 48 && J.cols() == 8;
  // c1 rows (16..31): dc1/dq_i = 2*q_i, dc1/dp_i = 0
  for (int i = 0; i < 4; ++i) {
    ok = ok && std::fabs(J(16, i) - 2.0 * x[i]) < 1e-5;
    ok = ok && std::fabs(J(16, 4 + i)) < 1e-5;
  }
  // c2 rows (32..47): dc2/dq_i = p_i, dc2/dp_i = q_i
  for (int i = 0; i < 4; ++i) {
    ok = ok && std::fabs(J(32, i) - x[4 + i]) < 1e-5;
    ok = ok && std::fabs(J(32, 4 + i) - x[i]) < 1e-5;
  }
  check(ok, "jacobian_constraint_derivatives");
}

}  // namespace

int main() {
  try {
    test_get_rt_identity();
    test_get_rt_known_rotation();
    test_get_rt_translation_column();
    test_reprojection_zero_and_layout();
    test_init_recovers_pose_noise_free();
    test_init_tolerates_noise();
    test_init_reconstruction_check_throws();
    test_constrain_error_values();
    test_constrain_error_zero_on_valid_dq();
    test_lm_converges_noisy_scene();
    test_lm_noise_free_exact();
    test_lm_idempotent_at_optimum();
    test_match_points_basic();
    test_load_result_txt_skips_header();
    test_config_load_and_resolve();
    test_config_missing_file_throws();
    test_config_invalid_json_throws();
    test_find_config_file_from_repo();
    test_normalize_2d_properties();
    test_normalize_3d_properties();
    test_dlt_recovers_projection_matrix();
    test_dlt_throws_on_too_few_points();
    test_dlt_minimum_six_points_ok();
    test_shepperd_random_rotations();
    test_shepperd_180_degree_about_each_axis();
    test_shepperd_clamp_on_nonorthonormal_input();
    test_solve_dual_part_orthogonality_and_reconstruction();
    test_cost_layout_6n();
    test_jacobian_constraint_derivatives();
  } catch (const std::exception& e) {
    std::printf("ERROR: unexpected exception: %s\n", e.what());
    return 1;
  }
  std::printf("--------------------------------------------------\n");
  std::printf("%s\n", g_fail == 0 ? "ALL UNIT TESTS PASSED" : "SOME TESTS FAILED");
  return g_fail == 0 ? 0 : 1;
}
