"""
Geometry utilities for dual-quaternion camera pose estimation.
Python translation of: get_dual_quaternions_init_val.m, optimize_dual_quaternions.m
"""
import numpy as np
from scipy.optimize import least_squares


def get_rt(x0):
    """Convert 8-element dual quaternion state to 3x4 [R|t] matrix."""
    q0, q1, q2, q3, p0, px, py, pz = x0
    return np.array([
        [q0**2 + q1**2 - q2**2 - q3**2,  2*(q1*q2 - q0*q3),           2*(q0*q2 + q1*q3),           2*q0*px - 2*q1*p0 + 2*q2*pz - 2*q3*py],
        [2*(q0*q3 + q1*q2),               q0**2 - q1**2 + q2**2 - q3**2, 2*(q2*q3 - q0*q1),          2*q0*py - 2*q1*pz - 2*q2*p0 + 2*q3*px],
        [2*(q1*q3 - q0*q2),               2*(q0*q1 + q2*q3),           q0**2 - q1**2 - q2**2 + q3**2, 2*q0*pz + 2*q1*py - 2*q2*px - 2*q3*p0],
    ], dtype=np.float64)


def get_reprojection_error(As, Rt, uv, w3d):
    """Compute reprojection error vector.

    Args:
        As: 3x3 camera intrinsic matrix
        Rt: 3x4 [R|t] matrix
        uv: Nx2 or Nx3 array of 2D image points (last col is ones/homogeneous)
        w3d: Nx3 or Nx4 array of 3D world points (last col is ones/homogeneous)
    Returns:
        err: (2*N,) vector of [u_err; v_err] stacked
    """
    # Ensure row-major: rows = points. Decide orientation by column count,
    # NOT by rows<cols (that misjudges small inputs, e.g. N=3 -> 3x4 w3d).
    w3d = np.atleast_2d(w3d).copy()
    uv = np.atleast_2d(uv).copy()
    if w3d.shape[1] not in (3, 4) and w3d.shape[0] in (3, 4):
        w3d = w3d.T
    if uv.shape[1] not in (2, 3) and uv.shape[0] in (2, 3):
        uv = uv.T
    N = w3d.shape[0]
    assert uv.shape[0] == N

    # Ensure homogeneous (4xN and 3xN)
    uv_h = np.column_stack([uv[:, :2], np.ones(N)]).T      # 3xN
    w3d_h = np.column_stack([w3d[:, :3], np.ones(N)]).T    # 4xN

    reproj = As @ Rt[:, :4] @ w3d_h  # 3xN
    reproj[0, :] /= reproj[2, :]
    reproj[1, :] /= reproj[2, :]

    err = uv_h[:2, :] - reproj[:2, :]
    return np.concatenate([err[0, :], err[1, :]])


def normalize(pos):
    """Isotropic normalization: center at centroid, scale avg distance to sqrt(2).

    Args:
        pos: Nx3 (2D points with homogeneous) or Nx4 (3D points with homogeneous)
    Returns:
        pos: normalized points (same shape as input)
        T: transformation matrix (3x3 for 2D, 4x4 for 3D)
    """
    n_cols = pos.shape[1]

    if n_cols == 3:
        # 2D points: [u, v, 1]
        uv = pos.copy()
        tx = -np.mean(uv[:, 0])
        ty = -np.mean(uv[:, 1])
        uv[:, 0] += tx
        uv[:, 1] += ty
        dis = np.sum(np.sqrt(uv[:, 0]**2 + uv[:, 1]**2))
        v = np.sqrt(2.0) / (dis / uv.shape[0])
        tx *= v
        ty *= v
        T = np.array([
            [v,  0,  tx],
            [0,  v,  ty],
            [0,  0,  1.0],
        ])
        pos = (T @ pos.T).T  # (3x3) @ (3xN) -> (3xN) -> Nx3
    elif n_cols == 4:
        # 3D points: [X, Y, Z, 1]
        xyz = pos.copy()
        tx = -np.mean(xyz[:, 0])
        ty = -np.mean(xyz[:, 1])
        tz = -np.mean(xyz[:, 2])
        xyz[:, 0] += tx
        xyz[:, 1] += ty
        xyz[:, 2] += tz
        dis = np.sum(np.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2 + xyz[:, 2]**2))
        v = np.sqrt(2.0) / (dis / xyz.shape[0])
        tx *= v
        ty *= v
        tz *= v
        T = np.array([
            [v,  0,  0,  tx],
            [0,  v,  0,  ty],
            [0,  0,  v,  tz],
            [0,  0,  0,  1.0],
        ])
        pos = (T @ pos.T).T
    else:
        raise ValueError(f"Expected 3 or 4 columns, got {n_cols}")

    return pos, T


def dlt(XYZ, uv):
    """Direct Linear Transformation: compute 3x4 projection matrix P.

    Args:
        XYZ: Nx4 homogeneous 3D points
        uv: Nx3 homogeneous 2D points
    Returns:
        P: 3x4 projection matrix such that uv ~ P @ XYZ
    """
    uv, T = normalize(uv)
    XYZ, U = normalize(XYZ)

    N = XYZ.shape[0]
    # Same check as the C++ port: 11 unknowns need >= 6 point pairs.
    if N < 6:
        raise ValueError(
            f"dlt: need at least 6 point pairs for a 3x4 projection, got {N}"
        )
    A1 = np.vstack([np.zeros((N, 4)), XYZ])
    A2 = np.vstack([-XYZ, np.zeros((N, 4))])
    A3 = np.vstack([
        np.column_stack([uv[:, 1]*XYZ[:, 0], uv[:, 1]*XYZ[:, 1],
                         uv[:, 1]*XYZ[:, 2], uv[:, 1]*XYZ[:, 3]]),
        np.column_stack([-uv[:, 0]*XYZ[:, 0], -uv[:, 0]*XYZ[:, 1],
                         -uv[:, 0]*XYZ[:, 2], -uv[:, 0]*XYZ[:, 3]]),
    ])
    A = np.hstack([A1, A2, A3])  # 2N x 12

    _, _, Vt = np.linalg.svd(A)
    p = Vt[-1, :]  # last row of Vt = last column of V
    P = p.reshape(3, 4, order='C')  # reshape row-major like MATLAB's column-major P(:)
    # MATLAB: P = [P(1:4)';P(5:8)';P(9:12)']  — fills row by row
    # Our p is [p1..p12], reshape(3,4) gives [[p1..p4],[p5..p8],[p9..p12]]
    P = np.linalg.inv(T) @ P @ U
    return P


def _solve_dual_part(Rt, q0, q1, q2, q3):
    """Solve translation dual part [p0,px,py,pz] from [R|t] and rotation quaternion.

    Uses pseudoinverse + null-space projection to enforce q·p = 0.
    """
    A = np.array([
        [-2*q1,  2*q0, -2*q3,  2*q2],
        [-2*q2,  2*q3,  2*q0, -2*q1],
        [-2*q3, -2*q2,  2*q1,  2*q0],
    ], dtype=np.float64)
    t = Rt[:3, 3]
    Ap_pinv = np.linalg.pinv(A)
    p_particular = Ap_pinv @ t
    q_vec = np.array([q0, q1, q2, q3])
    lam = -np.dot(q_vec, p_particular) / np.dot(q_vec, q_vec)
    return p_particular + lam * q_vec


def _rotm_to_quat_shepperd(R):
    """Shepperd's method — numerically stable rotation matrix to quaternion.

    Selects the largest quaternion component as anchor to avoid division
    by small numbers. Denominator is always 4*max(|q_i|) >= 2.
    Squares are clamped at 0 (mirrors the C++ port) so a slightly
    non-orthonormal R degrades gracefully instead of producing NaN.
    """
    r = R.flatten(order='F')  # column-major: r[0]=r11, r[1]=r21, ...

    q0sq = 0.25 * (1 + r[0] + r[4] + r[8])
    q1sq = 0.25 * (1 + r[0] - r[4] - r[8])
    q2sq = 0.25 * (1 - r[0] + r[4] - r[8])
    q3sq = 0.25 * (1 - r[0] - r[4] + r[8])

    if q0sq >= max(q1sq, q2sq, q3sq):
        q0 = np.sqrt(max(0.0, q0sq))
        d = 4 * q0
        q1 = (r[5] - r[7]) / d   # R_{32} - R_{23} = 4q0q1
        q2 = (r[6] - r[2]) / d   # R_{13} - R_{31} = 4q0q2
        q3 = (r[1] - r[3]) / d   # R_{21} - R_{12} = 4q0q3
    elif q1sq >= max(q2sq, q3sq):
        q1 = np.sqrt(max(0.0, q1sq))
        d = 4 * q1
        q0 = (r[5] - r[7]) / d
        q2 = (r[1] + r[3]) / d   # R_{21} + R_{12}
        q3 = (r[6] + r[2]) / d   # R_{13} + R_{31}
    elif q2sq >= q3sq:
        q2 = np.sqrt(max(0.0, q2sq))
        d = 4 * q2
        q0 = (r[6] - r[2]) / d
        q1 = (r[1] + r[3]) / d
        q3 = (r[5] + r[7]) / d   # R_{32} + R_{23}
    else:
        q3 = np.sqrt(max(0.0, q3sq))
        d = 4 * q3
        q0 = (r[1] - r[3]) / d
        q1 = (r[6] + r[2]) / d
        q2 = (r[5] + r[7]) / d

    return q0, q1, q2, q3


def get_init_val(Rt, method='shepperd'):
    """Extract dual quaternion [q0,q1,q2,q3,p0,px,py,pz] from 3x4 [R|t].

    Args:
        Rt: 3x4 [R|t] matrix
        method: 'shepperd' (default, numerically stable) or 'chain' (original)
    Returns:
        init_val: (8,) array [q0, q1, q2, q3, p0, px, py, pz]
    """
    if method == 'shepperd':
        q0, q1, q2, q3 = _rotm_to_quat_shepperd(Rt[:3, :3])
    elif method == 'chain':
        q0, q1, q2, q3 = _rotm_to_quat_chain(Rt[:3, :3])
    else:
        raise ValueError(f"Unknown method: {method!r}")

    # Align sign convention: ensure q0 > 0.
    # Both q and -q represent the same rotation, but the dual part depends on
    # q's sign, so we must pick a consistent convention before solving for p.
    if q0 < 0:
        q0, q1, q2, q3 = -q0, -q1, -q2, -q3

    rs = _solve_dual_part(Rt, q0, q1, q2, q3)
    p0, px, py, pz = rs

    RTs = get_rt(np.array([q0, q1, q2, q3, p0, px, py, pz]))
    err = np.linalg.norm(RTs - Rt)
    # Explicit raise (not assert): asserts vanish under `python -O`,
    # and the C++ port throws here as well.
    if err >= 1e-7:
        raise ValueError(f"dual quaternion reconstruction error {err} >= 1e-7")

    return np.array([q0, q1, q2, q3, p0, px, py, pz], dtype=np.float64)


def _rotm_to_quat_chain(R):
    """Original chain-division method (from MATLAB). Fast but NOT robust:
    it divides by (a[1]+a[3]) = 4*q1*q2, (a[2]+a[6]) = 4*q1*q3 and
    (a[5]+a[7]) = 4*q2*q3, so any rotation where two of q1,q2,q3 are zero
    (identity, single-axis rotations, ...) hits division by zero.
    Kept only for MATLAB parity — prefer method='shepperd'."""
    R_t = R.T
    a = R_t.flatten(order='F')

    den = [a[1] + a[3], a[2] + a[6], a[5] + a[7]]
    if min(abs(den[0]), abs(den[1]), abs(den[2])) < 1e-12:
        raise ValueError(
            "chain method hits a (near-)zero divisor for this rotation; "
            "use method='shepperd' instead"
        )

    qz2 = (a[2] + a[6]) * (a[5] + a[7]) / (4.0 * (a[1] + a[3]))
    assert qz2 >= 0, f"qz2={qz2} < 0"
    q3 = np.sqrt(qz2)
    q2 = (a[1] + a[3]) / (a[2] + a[6]) * q3
    q1 = (a[2] + a[6]) / (a[5] + a[7]) * q2
    q02 = a[0] - (q1**2 - q2**2 - q3**2)
    assert q02 >= 0, f"q02={q02} < 0"
    q0 = np.sqrt(q02)

    q0q3 = (a[3] - a[1]) / 4.0
    if q0q3 * q0 * q3 < 0:
        q0 = -q0

    if abs(a[1] - 2*(q1*q2 - q0*q3)) > 1e-5:
        q3 = -q3
        q2 = -q2
        q1 = -q1
        if q0q3 * q0 * q3 < 0:
            q0 = -q0

    return q0, q1, q2, q3


def get_dual_quaternions_init_val(w3d, uv, As, method='shepperd'):
    """Compute initial dual quaternion from 2D-3D correspondences via DLT.

    Args:
        w3d: Nx3 or Nx4 array of 3D world coordinates
        uv:  Nx2 or Nx3 array of 2D image coordinates
        As:  3x3 camera intrinsic matrix
        method: 'shepperd' (default, numerically stable) or 'chain' (original)
    Returns:
        x0_dqt: (8,) initial dual quaternion [q0,q1,q2,q3,p0,px,py,pz]
        init_err: initial reprojection RMS error
    """
    w3d = np.atleast_2d(w3d).copy()
    uv = np.atleast_2d(uv).copy()
    # Same orientation rule as get_reprojection_error: by column count.
    if w3d.shape[1] not in (3, 4) and w3d.shape[0] in (3, 4):
        w3d = w3d.T
    if uv.shape[1] not in (2, 3) and uv.shape[0] in (2, 3):
        uv = uv.T
    assert w3d.shape[0] == uv.shape[0]

    N = w3d.shape[0]
    w = np.column_stack([w3d[:, :3], np.ones(N)])
    uv_h = np.column_stack([uv[:, :2], np.ones(N)])

    Pa = dlt(w, uv_h)
    Rt0 = np.linalg.solve(As, Pa)  # As \ Pa

    # SVD to enforce det(R)=1
    U_svd, S_svd, Vt_svd = np.linalg.svd(Rt0[:3, :3])
    scale = 1.0 / np.max(S_svd)  # MATLAB norm(s) = 2-norm = max singular value

    R_candidate = U_svd @ Vt_svd
    if np.linalg.det(R_candidate) < 0:
        Rt = np.column_stack([-R_candidate, -scale * Rt0[:, 3]])
    else:
        Rt = np.column_stack([R_candidate, scale * Rt0[:, 3]])

    reproj_err = get_reprojection_error(As, Rt, uv_h, w)
    init_err = np.sqrt(np.dot(reproj_err, reproj_err) / len(reproj_err))
    x0_dqt = get_init_val(Rt, method=method)

    return x0_dqt, init_err


def constrain_error(x0):
    """Compute dual quaternion constraint errors.

    c1 = q0^2 + q1^2 + q2^2 + q3^2 - 1  (unit quaternion)
    c2 = q0*p0 + q1*px + q2*py + q3*pz   (orthogonality)
    """
    q0, q1, q2, q3, p0, px, py, pz = x0
    c1 = q0**2 + q1**2 + q2**2 + q3**2 - 1
    c2 = q0*p0 + q1*px + q2*py + q3*pz
    return np.array([c1, c2])


def _cost_function(x0, As, uv, w):
    """Cost function for LM optimizer: reprojection + soft constraints.

    Returns residual vector of length 6N: [reproj(2N); c1*ones(2N); c2*ones(2N)]
    """
    Rt = get_rt(x0)
    reproj_err = get_reprojection_error(As, Rt, uv, w)
    c = constrain_error(x0)
    c1 = np.full(len(reproj_err), c[0])
    c2 = np.full(len(reproj_err), c[1])
    return np.concatenate([reproj_err, c1, c2])


def optimize_dual_quaternions(x0_init, As, uv, w):
    """Optimize dual quaternion via Levenberg-Marquardt.

    Args:
        x0_init: (8,) initial dual quaternion [q0,q1,q2,q3,p0,px,py,pz]
        As: 3x3 camera intrinsic matrix
        uv: Nx3 homogeneous 2D image points
        w:  Nx4 homogeneous 3D world points
    Returns:
        optimized_dual_quaternions: (8,) optimized state
        Rt_optimized: 3x4 [R|t] matrix
        optimized_reproject_error: mean reprojection error in pixels
        constrain_err: (2,) constraint errors [c1, c2]
    """
    result = least_squares(
        _cost_function, x0_init, args=(As, uv, w),
        method='lm',
        ftol=1e-15, xtol=1e-15, max_nfev=1000000,
    )
    optimized_dual_quaternions = result.x

    Rt_optimized = get_rt(optimized_dual_quaternions)
    reproj_err = get_reprojection_error(As, Rt_optimized, uv, w)
    N = len(reproj_err) // 2
    uerr = reproj_err[:N]
    verr = reproj_err[N:]
    optimized_reproject_error = np.mean(np.sqrt(uerr**2 + verr**2))
    constrain_err = constrain_error(optimized_dual_quaternions)

    return optimized_dual_quaternions, Rt_optimized, optimized_reproject_error, constrain_err


if __name__ == "__main__":
    print("geometry_utils loaded OK")
