#pragma once

#include <Eigen/Dense>

namespace dq {

using Vec8 = Eigen::Matrix<double, 8, 1>;

// 3x4 [R|t] from dual quaternion state x = [q0 q1 q2 q3 p0 px py pz]
Eigen::Matrix<double, 3, 4> get_rt(const Vec8& x0);

// Reprojection residual vector, length 2N: [u_err(N); v_err(N)]
// As: 3x3 intrinsics; Rt: 3x4 [R|t]; uv: Nx3 homogeneous; w3d: Nx4 homogeneous
Eigen::VectorXd get_reprojection_error(const Eigen::Matrix3d& As,
                                       const Eigen::Matrix<double, 3, 4>& Rt,
                                       const Eigen::MatrixXd& uv,
                                       const Eigen::MatrixXd& w3d);

// Constraint errors: c1 = |q|^2 - 1, c2 = q . p  (2 scalars, not a 2x2 matrix)
Eigen::Vector2d constrain_error(const Vec8& x0);

// DLT initialization + Shepperd quaternion extraction
// (mirrors Python get_dual_quaternions_init_val, method='shepperd')
void get_dual_quaternions_init_val(const Eigen::MatrixXd& w3d,
                                   const Eigen::MatrixXd& uv,
                                   const Eigen::Matrix3d& As, Vec8& x0,
                                   double& init_err);

struct LmOutput {
  Vec8 x = {};
  Eigen::Matrix<double, 3, 4> rt = {};
  double reproj_mean_err = 0.0;
  Eigen::Vector2d c_err = {};
  long n_iter = 0;
};

// Levenberg-Marquardt optimization (mirrors Python optimize_dual_quaternions)
LmOutput optimize_dual_quaternions(const Vec8& x0, const Eigen::Matrix3d& As,
                                   const Eigen::MatrixXd& uv,
                                   const Eigen::MatrixXd& w3d);

}  // namespace dq
