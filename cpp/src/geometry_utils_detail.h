#pragma once

// Internal building blocks of the dq pipeline. These are implementation
// details of geometry_utils.cpp, exposed (instead of an anonymous namespace)
// so that unit tests can cover them directly. Production code should use the
// public API in geometry_utils.h.

#include <Eigen/Dense>

#include "geometry_utils.h"

namespace dq {
namespace detail {

// Isotropic normalization: centroid to origin, scale mean distance to sqrt(2).
// pos: Nx3 (2D homogeneous) or Nx4 (3D homogeneous).
// Outputs normalized points and the transformation T (3x3 or 4x4).
void normalize_points(const Eigen::MatrixXd& pos, Eigen::MatrixXd& out,
                      Eigen::MatrixXd& T);

// Direct Linear Transformation: 3x4 projection matrix P such that uv ~ P*XYZ.
// XYZ: Nx4 homogeneous, uv: Nx3 homogeneous. Throws if N < 6.
Eigen::Matrix<double, 3, 4> dlt(const Eigen::MatrixXd& XYZ,
                                const Eigen::MatrixXd& uv);

// Shepperd's method: numerically stable rotation matrix -> quaternion q[4].
void rotm_to_quat_shepperd(const Eigen::Matrix3d& R, double q[4]);

// Solve translation dual part p from [R|t] and rotation quaternion q:
// minimum-norm solution of A*p = t + null-space projection enforcing q.p = 0.
Eigen::Vector4d solve_dual_part(const Eigen::Matrix<double, 3, 4>& Rt,
                                const double q[4]);

// Shared context for the LM residual/Jacobian evaluation.
struct CostContext {
  Eigen::Matrix3d As = {};
  Eigen::MatrixXd uv = {};   // Nx3
  Eigen::MatrixXd w3d = {};  // Nx4
  int N = 0;
};

// Residual vector (length 6N): [reproj(2N); c1 x 2N; c2 x 2N].
Eigen::VectorXd cost(const Vec8& x, const CostContext& ctx);

// Forward-difference Jacobian of cost, size 6N x 8.
Eigen::MatrixXd jacobian(const Vec8& x, const CostContext& ctx);

}  // namespace detail
}  // namespace dq
