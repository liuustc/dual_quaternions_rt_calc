#include "geometry_utils.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace dq {

namespace {

// Isotropic normalization: centroid to origin, scale mean distance to sqrt(2).
// pos: Nx3 (2D homogeneous) or Nx4 (3D homogeneous).
// Returns normalized points and the transformation T (3x3 or 4x4).
void normalize_points(const Eigen::MatrixXd& pos, Eigen::MatrixXd& out,
                      Eigen::MatrixXd& T) {
  const int N = pos.rows();
  const int D = pos.cols();
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double dis = 0.0;
  if (D == 3) {
    tx = -pos.col(0).mean();
    ty = -pos.col(1).mean();
    for (int i = 0; i < N; ++i) {
      const double a = pos(i, 0) + tx;
      const double b = pos(i, 1) + ty;
      dis += std::sqrt(a * a + b * b);
    }
    const double v = std::sqrt(2.0) / (dis / N);
    tx *= v;
    ty *= v;
    T = Eigen::Matrix3d::Zero();
    T(0, 0) = v;
    T(1, 1) = v;
    T(2, 2) = 1.0;
    T(0, 2) = tx;
    T(1, 2) = ty;
    out = pos;
    for (int i = 0; i < N; ++i) {
      out(i, 0) = v * pos(i, 0) + tx;
      out(i, 1) = v * pos(i, 1) + ty;
    }
  } else {  // D == 4
    tx = -pos.col(0).mean();
    ty = -pos.col(1).mean();
    tz = -pos.col(2).mean();
    for (int i = 0; i < N; ++i) {
      const double a = pos(i, 0) + tx;
      const double b = pos(i, 1) + ty;
      const double c = pos(i, 2) + tz;
      dis += std::sqrt(a * a + b * b + c * c);
    }
    const double v = std::sqrt(2.0) / (dis / N);
    tx *= v;
    ty *= v;
    tz *= v;
    T = Eigen::Matrix4d::Zero();
    T(0, 0) = v;
    T(1, 1) = v;
    T(2, 2) = v;
    T(3, 3) = 1.0;
    T(0, 3) = tx;
    T(1, 3) = ty;
    T(2, 3) = tz;
    out = pos;
    for (int i = 0; i < N; ++i) {
      out(i, 0) = v * pos(i, 0) + tx;
      out(i, 1) = v * pos(i, 1) + ty;
      out(i, 2) = v * pos(i, 2) + tz;
    }
  }
}

// Direct Linear Transformation: 3x4 projection matrix P such that uv ~ P * XYZ.
// XYZ: Nx4 homogeneous, uv: Nx3 homogeneous.
Eigen::Matrix<double, 3, 4> dlt(const Eigen::MatrixXd& XYZ,
                                const Eigen::MatrixXd& uv) {
  Eigen::MatrixXd uvn = {};
  Eigen::MatrixXd T = {};
  Eigen::MatrixXd XYZn = {};
  Eigen::MatrixXd U = {};
  normalize_points(uv, uvn, T);
  normalize_points(XYZ, XYZn, U);

  const int N = XYZ.rows();
  if (N < 6) {
    throw std::runtime_error(
        "dlt: need at least 6 point pairs for a 3x4 projection, got " +
        std::to_string(N));
  }
  Eigen::MatrixXd A(2 * N, 12);
  for (int i = 0; i < N; ++i) {
    const double X = XYZn(i, 0);
    const double Y = XYZn(i, 1);
    const double Z = XYZn(i, 2);
    const double W = XYZn(i, 3);
    const double u = uvn(i, 0);
    const double v = uvn(i, 1);
    // row 2i:    [0 0 0 0 | -X -Y -Z -W | v*X v*Y v*Z v*W]
    A(2 * i, 0) = 0.0;
    A(2 * i, 1) = 0.0;
    A(2 * i, 2) = 0.0;
    A(2 * i, 3) = 0.0;
    A(2 * i, 4) = -X;
    A(2 * i, 5) = -Y;
    A(2 * i, 6) = -Z;
    A(2 * i, 7) = -W;
    A(2 * i, 8) = v * X;
    A(2 * i, 9) = v * Y;
    A(2 * i, 10) = v * Z;
    A(2 * i, 11) = v * W;
    // row 2i+1: [X Y Z W | 0 0 0 0 | -u*X -u*Y -u*Z -u*W]
    A(2 * i + 1, 0) = X;
    A(2 * i + 1, 1) = Y;
    A(2 * i + 1, 2) = Z;
    A(2 * i + 1, 3) = W;
    A(2 * i + 1, 4) = 0.0;
    A(2 * i + 1, 5) = 0.0;
    A(2 * i + 1, 6) = 0.0;
    A(2 * i + 1, 7) = 0.0;
    A(2 * i + 1, 8) = -u * X;
    A(2 * i + 1, 9) = -u * Y;
    A(2 * i + 1, 10) = -u * Z;
    A(2 * i + 1, 11) = -u * W;
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      A, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix<double, 12, 1> p =
      svd.matrixV().col(11);  // last right singular vector

  Eigen::Matrix<double, 3, 4> P = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      P(i, j) = p[4 * i + j];
    }
  }
  return T.inverse() * P * U;
}

// Shepperd's method (mirrors Python _rotm_to_quat_shepperd).
void rotm_to_quat_shepperd(const Eigen::Matrix3d& R, double q[4]) {
  const double* r =
      R.data();  // column-major: r[0]=R00 r[1]=R10 r[2]=R20 ... r[8]=R22
  const double q0sq = 0.25 * (1.0 + r[0] + r[4] + r[8]);
  const double q1sq = 0.25 * (1.0 + r[0] - r[4] - r[8]);
  const double q2sq = 0.25 * (1.0 - r[0] + r[4] - r[8]);
  const double q3sq = 0.25 * (1.0 - r[0] - r[4] + r[8]);
  if (q0sq >= q1sq && q0sq >= q2sq && q0sq >= q3sq) {
    q[0] = std::sqrt(std::max(0.0, q0sq));
    const double d = 4.0 * q[0];
    q[1] = (r[5] - r[7]) / d;
    q[2] = (r[6] - r[2]) / d;
    q[3] = (r[1] - r[3]) / d;
  } else if (q1sq >= q2sq && q1sq >= q3sq) {
    q[1] = std::sqrt(std::max(0.0, q1sq));
    const double d = 4.0 * q[1];
    q[0] = (r[5] - r[7]) / d;
    q[2] = (r[1] + r[3]) / d;
    q[3] = (r[6] + r[2]) / d;
  } else if (q2sq >= q3sq) {
    q[2] = std::sqrt(std::max(0.0, q2sq));
    const double d = 4.0 * q[2];
    q[0] = (r[6] - r[2]) / d;
    q[1] = (r[1] + r[3]) / d;
    q[3] = (r[5] + r[7]) / d;
  } else {
    q[3] = std::sqrt(std::max(0.0, q3sq));
    const double d = 4.0 * q[3];
    q[0] = (r[1] - r[3]) / d;
    q[1] = (r[6] + r[2]) / d;
    q[2] = (r[5] + r[7]) / d;
  }
}

// Solve translation dual part p from [R|t] and rotation quaternion q.
// A * p = t, minimum-norm solution + null-space projection to enforce q . p = 0
// (mirrors Python _solve_dual_part).
Eigen::Vector4d solve_dual_part(const Eigen::Matrix<double, 3, 4>& Rt,
                                const double q[4]) {
  Eigen::Matrix<double, 3, 4> A = {};
  A << -2 * q[1], 2 * q[0], -2 * q[3], 2 * q[2], -2 * q[2], 2 * q[3], 2 * q[0],
      -2 * q[1], -2 * q[3], -2 * q[2], 2 * q[1], 2 * q[0];
  const Eigen::Vector3d t = Rt.col(3).head<3>();
  // Full-row-rank pseudoinverse: A^T (A A^T)^{-1}
  const Eigen::Matrix3d AAt = A * A.transpose();
  const Eigen::Vector4d p_particular = A.transpose() * AAt.inverse() * t;
  const Eigen::Vector4d qv(q[0], q[1], q[2], q[3]);
  const double lam = -qv.dot(p_particular) / qv.dot(qv);
  return p_particular + lam * qv;
}

struct CostContext {
  Eigen::Matrix3d As = {};
  Eigen::MatrixXd uv = {};   // Nx3
  Eigen::MatrixXd w3d = {};  // Nx4
  int N = 0;
};

// Residual vector (length 6N, same layout as the Python and MATLAB reference
// implementations):
//   [reproj(2N); c1 * ones(2N); c2 * ones(2N)]
Eigen::VectorXd cost(const Vec8& x, const CostContext& ctx) {
  const int N = ctx.N;
  const Eigen::Matrix<double, 3, 4> Rt = get_rt(x);
  const Eigen::VectorXd re =
      get_reprojection_error(ctx.As, Rt, ctx.uv, ctx.w3d);
  const Eigen::Matrix2d c = constrain_error(x);
  Eigen::VectorXd r(6 * N);
  r.head(2 * N) = re;
  r.segment(2 * N, 2 * N).setConstant(c(0));
  r.segment(4 * N, 2 * N).setConstant(c(1));
  return r;
}

Eigen::MatrixXd jacobian(const Vec8& x, const CostContext& ctx) {
  const double eps = 1.4907119716075984e-08;  // sqrt(machine epsilon)
  const Eigen::VectorXd base = cost(x, ctx);
  Eigen::MatrixXd J(6 * ctx.N, 8);
  for (int j = 0; j < 8; ++j) {
    Vec8 xp = x;
    const double h = eps * std::max(1.0, std::fabs(x[j]));
    xp[j] += h;
    J.col(j) = (cost(xp, ctx) - base) / h;
  }
  return J;
}

}  // namespace

Eigen::Matrix<double, 3, 4> get_rt(const Vec8& x0) {
  const double q0 = x0[0];
  const double q1 = x0[1];
  const double q2 = x0[2];
  const double q3 = x0[3];
  const double p0 = x0[4];
  const double px = x0[5];
  const double py = x0[6];
  const double pz = x0[7];
  Eigen::Matrix<double, 3, 4> Rt = {};
  Rt(0, 0) = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3;
  Rt(0, 1) = 2 * (q1 * q2 - q0 * q3);
  Rt(0, 2) = 2 * (q0 * q2 + q1 * q3);
  Rt(0, 3) = 2 * q0 * px - 2 * q1 * p0 + 2 * q2 * pz - 2 * q3 * py;
  Rt(1, 0) = 2 * (q0 * q3 + q1 * q2);
  Rt(1, 1) = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3;
  Rt(1, 2) = 2 * (q2 * q3 - q0 * q1);
  Rt(1, 3) = 2 * q0 * py - 2 * q1 * pz - 2 * q2 * p0 + 2 * q3 * px;
  Rt(2, 0) = 2 * (q1 * q3 - q0 * q2);
  Rt(2, 1) = 2 * (q0 * q1 + q2 * q3);
  Rt(2, 2) = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3;
  Rt(2, 3) = 2 * q0 * pz + 2 * q1 * py - 2 * q2 * px - 2 * q3 * p0;
  return Rt;
}

Eigen::VectorXd get_reprojection_error(const Eigen::Matrix3d& As,
                                       const Eigen::Matrix<double, 3, 4>& Rt,
                                       const Eigen::MatrixXd& uv,
                                       const Eigen::MatrixXd& w3d) {
  const int N = uv.rows();
  if (w3d.rows() != N) {
    throw std::runtime_error("point count mismatch");
  }
  const Eigen::Matrix<double, 3, 4> MM = As * Rt;
  Eigen::VectorXd err(2 * N);
  for (int i = 0; i < N; ++i) {
    const double w0 = w3d(i, 0);
    const double w1 = w3d(i, 1);
    const double w2 = w3d(i, 2);
    const double w3 = (w3d.cols() > 3) ? w3d(i, 3) : 1.0;
    const double u = uv(i, 0);
    const double v = uv(i, 1);
    const double wden =
        MM(2, 0) * w0 + MM(2, 1) * w1 + MM(2, 2) * w2 + MM(2, 3) * w3;
    const double ru =
        (MM(0, 0) * w0 + MM(0, 1) * w1 + MM(0, 2) * w2 + MM(0, 3) * w3) / wden;
    const double rv =
        (MM(1, 0) * w0 + MM(1, 1) * w1 + MM(1, 2) * w2 + MM(1, 3) * w3) / wden;
    err(i) = u - ru;
    err(N + i) = v - rv;
  }
  return err;
}

Eigen::Matrix2d constrain_error(const Vec8& x0) {
  Eigen::Matrix2d c = {};
  c(0) = x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2] + x0[3] * x0[3] - 1.0;
  c(1) = x0[0] * x0[4] + x0[1] * x0[5] + x0[2] * x0[6] + x0[3] * x0[7];
  return c;
}

void get_dual_quaternions_init_val(const Eigen::MatrixXd& w3d,
                                   const Eigen::MatrixXd& uv,
                                   const Eigen::Matrix3d& As, Vec8& x0,
                                   double& init_err) {
  const Eigen::Matrix<double, 3, 4> P = dlt(w3d, uv);
  const Eigen::Matrix<double, 3, 4> Rt0 = As.inverse() * P;

  const Eigen::Matrix3d M = Rt0.leftCols<3>();
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const double scale = 1.0 / svd.singularValues().maxCoeff();
  const Eigen::Matrix3d R_cand = svd.matrixU() * svd.matrixV().transpose();

  Eigen::Matrix<double, 3, 4> Rt = {};
  if (R_cand.determinant() < 0) {
    Rt.leftCols<3>() = -R_cand;
    Rt.col(3) = -scale * Rt0.col(3);
  } else {
    Rt.leftCols<3>() = R_cand;
    Rt.col(3) = scale * Rt0.col(3);
  }

  const Eigen::VectorXd re = get_reprojection_error(As, Rt, uv, w3d);
  init_err = std::sqrt(re.squaredNorm() / re.size());

  double q[4] = {0.0, 0.0, 0.0, 0.0};
  rotm_to_quat_shepperd(Rt.leftCols<3>(), q);
  if (q[0] < 0) {  // sign convention: q0 > 0
    q[0] = -q[0];
    q[1] = -q[1];
    q[2] = -q[2];
    q[3] = -q[3];
  }
  const Eigen::Vector4d p = solve_dual_part(Rt, q);

  x0 << q[0], q[1], q[2], q[3], p(0), p(1), p(2), p(3);

  // Reconstruction check (mirrors Python assert)
  const Eigen::Matrix<double, 3, 4> Rt_check = get_rt(x0);
  const double err = std::sqrt((Rt_check - Rt).squaredNorm());
  if (err >= 1e-7) {
    throw std::runtime_error("dual quaternion reconstruction error " +
                             std::to_string(err) + " >= 1e-7");
  }
}

// Optimizes the dual quaternion x = [q0 q1 q2 q3 p0 px py pz] (8 parameters)
// that minimizes the camera-pose reprojection error, using a hand-written
// Levenberg-Marquardt (MINPACK) solver -- the C++ equivalent of
// scipy.optimize.least_squares(method="lm") / MATLAB lsqnonlin.
//
// Problem setup
//   The 8-parameter state x is a dual quaternion. Its real part
//   q = [q0 q1 q2 q3] encodes the rotation R (unit quaternion, expanded in
//   get_rt), and its dual part p = [p0 px py pz] encodes the translation t.
//   For each of the N matched 2D-3D point pairs, get_rt(x) yields the 3x4
//   [R|t] matrix, and the observed pixel (u_i, v_i) is compared with the
//   projection of the world point w_i through As * [R|t] (As = intrinsics).
//
// Residual vector r(x) -- length 6N (exact layout of the Python and MATLAB
// reference implementations):
//   r[0 : 2N)   = reprojection error (u_i - ru_i, v_i - rv_i for i = 0..N-1)
//   r[2N : 4N)  = c1 replicated 2N times,  c1 = ||q||^2 - 1  (unit quaternion)
//   r[4N : 6N)  = c2 replicated 2N times,  c2 = q . p        (dual
//   orthogonality)
// Each constraint scalar is replicated len(reproj_err) = 2N times, exactly as
// in the references (Python np.full(len(reproj_err), c), MATLAB
// ones(size(reproj_err)) * c), so the constraints carry the same weight there.
// Do not "shrink" this to N-length segments: that halves the constraint
// weight and the optimum stops matching the reference on tighter/noisier data.
//
// LM iteration (MINPACK lmdif1 scheme):
//   1. J = finite-difference Jacobian of r,  h_j = sqrt(eps) * max(1, |x_j|)
//      where eps is the double machine epsilon (sqrt(eps) ~= 1.49e-8)
//   2. g = J^T r  (gradient of 1/2*||r||^2);  H = J^T J
//   3. Damped Gauss-Newton step, solved with LDLT:
//          (H + lambda * diag(H)) dx = -g
//   4. Step accepted if ||r(x+dx)|| < ||r(x)||:  x += dx,  lambda /= 3
//      rejected otherwise:                       lambda *= 3
//
// Convergence (scipy least_squares "lm" semantics):
//   - gradient norm:   max|g_i| <= gtol * (1 + ftol * ||r||)   gtol = 1e-8
//   - step size:       ||dx||_inf <= xtol * max(1, ||x||_inf)  xtol = 1e-15
//   - relative reduction: (||r_old||^2 - ||r_new||^2) / ||r_old||^2 < ftol
//     where ftol = 1e-15; lambda starts at 1e-4 and if it exceeds 1e100
//     without a successful step the problem is declared non-reducible and
//     an exception is thrown.
//
// Inputs:
//   x0  -- DLT initial value from get_dual_quaternions_init_val
//   As  -- 3x3 intrinsics; uv -- N x 3 [u v id]; w3d -- N x 4 [x y z w]
// Returns:
//   optimized dual quaternion (x), the reconstructed 3x4 [R|t], the mean
//   per-point reprojection error, and the final constraint values c1, c2.
LmOutput optimize_dual_quaternions(const Vec8& x0, const Eigen::Matrix3d& As,
                                   const Eigen::MatrixXd& uv,
                                   const Eigen::MatrixXd& w3d) {
  const CostContext ctx{As, uv, w3d, static_cast<int>(uv.rows())};
  const double gtol = 1e-8;
  const double ftol = 1e-15;
  const double xtol = 1e-15;
  const long max_iter = 1000000;

  Vec8 x = x0;
  Eigen::VectorXd fvec = cost(x, ctx);
  double fvecnorm = std::sqrt(fvec.squaredNorm());

  LmOutput out;
  out.n_iter = 0;

  Eigen::MatrixXd J = jacobian(x, ctx);
  Eigen::VectorXd gdiag = (J.transpose() * J).diagonal();
  for (int i = 0; i < 8; ++i) {
    if (gdiag[i] <= 0.0) {
      gdiag[i] = 1.0;
    }
  }
  double lambda = 1e-4;

  for (long iter = 1; iter <= max_iter; ++iter) {
    out.n_iter = iter;
    const Eigen::VectorXd grad = J.transpose() * fvec;
    const double gnorm = grad.cwiseAbs().maxCoeff();
    if (gnorm <= gtol * (1.0 + ftol * fvecnorm)) {
      break;
    }

    Eigen::Matrix<double, 8, 8> H = J.transpose() * J;
    for (int i = 0; i < 8; ++i) {
      H(i, i) += lambda * gdiag[i];
    }
    Eigen::LDLT<Eigen::Matrix<double, 8, 8>> ldlt(H);
    if (ldlt.info() != Eigen::Success) {  // H + lambda * diag is singular
      lambda *= 3.0;
      if (lambda > 1e100) {
        throw std::runtime_error(
            "LM: cannot reduce residual (lambda overflow)");
      }
      continue;
    }
    const Vec8 dx = ldlt.solve(-grad);

    const double xnorm = x.lpNorm<Eigen::Infinity>();
    if (dx.lpNorm<Eigen::Infinity>() < xtol * std::max(1.0, xnorm)) {
      break;
    }

    const Vec8 xt = x + dx;
    const Eigen::VectorXd fnew = cost(xt, ctx);
    const double fnewnorm = std::sqrt(fnew.squaredNorm());

    if (fnewnorm < fvecnorm) {
      const double rel_red =
          (fvecnorm * fvecnorm - fnewnorm * fnewnorm) / (fvecnorm * fvecnorm);
      x = xt;
      fvec = fnew;
      fvecnorm = fnewnorm;
      lambda = lambda / 3.0;
      J = jacobian(x, ctx);
      for (int i = 0; i < 8; ++i) {
        const double g = J.col(i).squaredNorm();  // diag(J^T J) per column
        if (g > 0.0) {
          gdiag[i] = g;
        }
      }
      if (rel_red < ftol) {
        break;
      }
    } else {
      lambda *= 3.0;
      if (lambda > 1e100) {
        throw std::runtime_error(
            "LM: cannot reduce residual (lambda overflow)");
      }
    }
  }

  out.x = x;
  out.rt = get_rt(x);
  const Eigen::VectorXd re = get_reprojection_error(As, out.rt, uv, w3d);
  const int N = static_cast<int>(uv.rows());
  double s = 0.0;
  for (int i = 0; i < N; ++i) {
    s += std::sqrt(re(i) * re(i) + re(N + i) * re(N + i));
  }
  out.reproj_mean_err = s / N;
  out.c_err = constrain_error(x);
  return out;
}

}  // namespace dq
