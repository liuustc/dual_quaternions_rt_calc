"""
Unit tests for geometry_utils.py and config_loader.py.

Self-contained (synthetic data, no calibration files needed except the
config-loader test). Usage: python test_units.py
Exit code 0 if all tests pass, 1 otherwise.
"""
import os, sys, tempfile, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry_utils as gu
from config_loader import load_config, DEFAULT_CONFIG_PATH


# ---------------------------------------------------------------- helpers

def axis_angle_to_R(axis, angle):
    """Rodrigues' formula -> 3x3 rotation matrix."""
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    return np.array([
        [c + x*x*C,   x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ])


def quat_to_R(q):
    """Unit quaternion [q0,q1,q2,q3] -> 3x3 rotation matrix."""
    q0, q1, q2, q3 = q
    return np.array([
        [q0**2+q1**2-q2**2-q3**2, 2*(q1*q2-q0*q3),     2*(q0*q2+q1*q3)],
        [2*(q0*q3+q1*q2),         q0**2-q1**2+q2**2-q3**2, 2*(q2*q3-q0*q1)],
        [2*(q1*q3-q0*q2),         2*(q0*q1+q2*q3),     q0**2-q1**2-q2**2+q3**2],
    ])


def R_diff(Ra, Rb):
    """Rotation distance, sign-ambiguity aware."""
    return min(np.linalg.norm(Ra - Rb), np.linalg.norm(Ra + Rb))


def make_scene(n=30, seed=42, noise=0.0):
    """Synthetic camera scene.

    Returns As, Rt_gt (3x4), w (Nx4), uv (Nx3, exact or noisy projections).
    """
    rng = np.random.default_rng(seed)
    As = np.array([[2000.0, 0.0, 800.0],
                   [0.0, 2010.0, 600.0],
                   [0.0, 0.0, 1.0]])
    R = axis_angle_to_R([0.3, -0.5, 0.8], 0.35)
    t = np.array([120.0, -80.0, 950.0])
    Rt_gt = np.column_stack([R, t])
    pts = rng.uniform([-300, -300, -150], [300, 300, 150], size=(n, 3))
    w = np.column_stack([pts, np.ones(n)])
    proj = (As @ Rt_gt @ w.T).T  # Nx3
    uv = proj[:, :2] / proj[:, 2:3]
    if noise > 0:
        uv = uv + rng.normal(0.0, noise, size=uv.shape)
    return As, Rt_gt, w, np.column_stack([uv, np.ones(n)])


def assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as e:  # wrong exception type
        raise AssertionError(f"expected {exc_type.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


# ---------------------------------------------------------------- get_rt

def test_get_rt_identity():
    Rt = gu.get_rt(np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=float))
    np.testing.assert_allclose(Rt, np.column_stack([np.eye(3), np.zeros(3)]), atol=1e-15)


def test_get_rt_known_rotation():
    # 90 deg about z: q = [cos45, 0, 0, sin45]
    s = np.sqrt(0.5)
    Rt = gu.get_rt(np.array([s, 0, 0, s, 0, 0, 0, 0]))
    np.testing.assert_allclose(Rt[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_get_rt_translation_column():
    # p = 0.5 * t_quat * q_conj => t = [tx,ty,tz]; verify against formula
    q = np.array([0.5, 0.5, 0.5, 0.5])
    t = np.array([3.0, -7.0, 11.0])
    # dual part for translation: p = 0.5 * [0, t] * q_conj  (quaternion product)
    q0, q1, q2, q3 = q
    p0 = 0.5 * (-t[0]*q1 - t[1]*q2 - t[2]*q3)
    px = 0.5 * ( t[0]*q0 + t[1]*q3 - t[2]*q2)
    py = 0.5 * (-t[0]*q3 + t[1]*q0 + t[2]*q1)
    pz = 0.5 * ( t[0]*q2 - t[1]*q1 + t[2]*q0)
    Rt = gu.get_rt(np.concatenate([q, [p0, px, py, pz]]))
    np.testing.assert_allclose(Rt[:3, 3], t, atol=1e-12)


# ---------------------------------------------------------------- reprojection

def test_reprojection_error_zero_on_exact_projection():
    As, Rt, w, uv = make_scene(n=10, noise=0.0)
    err = gu.get_reprojection_error(As, Rt, uv, w)
    assert err.shape == (20,)
    assert np.max(np.abs(err)) < 1e-8, np.max(np.abs(err))


def test_reprojection_error_layout_u_then_v():
    As, Rt, w, uv = make_scene(n=5, noise=0.0)
    uv_bad = uv.copy()
    uv_bad[2, 0] += 4.0   # u of point 2
    uv_bad[4, 1] -= 2.0   # v of point 4
    err = gu.get_reprojection_error(As, Rt, uv_bad, w)
    np.testing.assert_allclose(err[:5], [0, 0, 4.0, 0, 0], atol=1e-8)
    np.testing.assert_allclose(err[5:], [0, 0, 0, 0, -2.0], atol=1e-8)


def test_reprojection_error_small_point_set_orientation():
    # N=3 with 3x4 w3d must NOT be mis-transposed (regression test)
    As, Rt, w, uv = make_scene(n=3, noise=0.0)
    err = gu.get_reprojection_error(As, Rt, uv, w)
    assert err.shape == (6,)
    assert np.max(np.abs(err)) < 1e-8


def test_reprojection_error_transposed_input_accepted():
    As, Rt, w, uv = make_scene(n=10, noise=0.0)
    err_row = gu.get_reprojection_error(As, Rt, uv, w)
    err_col = gu.get_reprojection_error(As, Rt, uv.T, w.T)  # 3xN / 4xN
    np.testing.assert_allclose(err_row, err_col, atol=1e-10)


# ---------------------------------------------------------------- normalize

def test_normalize_2d_properties():
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.normal(500, 200, 40), rng.normal(400, 150, 40), np.ones(40)])
    normed, T = gu.normalize(pts)
    c = normed[:, :2].mean(axis=0)
    assert np.linalg.norm(c) < 1e-10, c
    d = np.linalg.norm(normed[:, :2], axis=1).mean()
    assert abs(d - np.sqrt(2)) < 1e-10, d
    # T must reproduce the normalization
    np.testing.assert_allclose((T @ pts.T).T, normed, atol=1e-10)


def test_normalize_3d_properties():
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.normal(0, 500, 50), rng.normal(0, 300, 50),
                           rng.normal(0, 800, 50), np.ones(50)])
    normed, T = gu.normalize(pts)
    c = normed[:, :3].mean(axis=0)
    assert np.linalg.norm(c) < 1e-10, c
    d = np.linalg.norm(normed[:, :3], axis=1).mean()
    assert abs(d - np.sqrt(2)) < 1e-10, d
    np.testing.assert_allclose((T @ pts.T).T, normed, atol=1e-10)


# ---------------------------------------------------------------- DLT

def test_dlt_recovers_projection_matrix():
    As, Rt, w, uv = make_scene(n=20, noise=0.0)
    P_gt = As @ Rt
    P = gu.dlt(w, uv)
    # DLT is only defined up to scale: align then compare
    P_aligned = P * (np.sum(P_gt * P) / np.sum(P * P))
    np.testing.assert_allclose(P_aligned, P_gt, atol=1e-6)


def test_dlt_raises_on_too_few_points():
    As, Rt, w, uv = make_scene(n=5, noise=0.0)
    assert_raises(ValueError, gu.dlt, w, uv)


def test_dlt_minimum_six_points_ok():
    As, Rt, w, uv = make_scene(n=6, noise=0.0)
    P = gu.dlt(w, uv)  # must not raise
    assert P.shape == (3, 4)


# ---------------------------------------------------------------- quaternion extraction

def test_shepperd_random_rotations():
    rng = np.random.default_rng(7)
    for _ in range(50):
        axis = rng.normal(size=3)
        angle = rng.uniform(-np.pi, np.pi)
        R = axis_angle_to_R(axis, angle)
        q = gu._rotm_to_quat_shepperd(R)
        q = np.array(q)
        q /= np.linalg.norm(q)
        assert R_diff(quat_to_R(q), R) < 1e-12


def test_shepperd_180_degree_about_each_axis():
    # Worst case: q0 = 0, one vector component = 1 -> exercises every branch
    for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
        R = axis_angle_to_R(axis, np.pi)
        q = np.array(gu._rotm_to_quat_shepperd(R))
        q /= np.linalg.norm(q)
        assert R_diff(quat_to_R(q), R) < 1e-12, axis


def test_shepperd_clamp_on_nonorthonormal_input():
    R = np.eye(3) * 1.0001  # slightly non-orthonormal: must not NaN
    q = gu._rotm_to_quat_shepperd(R)
    assert all(np.isfinite(q)), q


def test_chain_raises_on_zero_divisor():
    # identity rotation: q1=q2=q3=0 -> all chain divisors are zero
    assert_raises(ValueError, gu._rotm_to_quat_chain, np.eye(3))


def test_chain_matches_shepperd_on_generic_rotation():
    R = axis_angle_to_R([0.4, 0.5, 0.75], 0.9)  # all q_i nonzero
    qs = np.array(gu._rotm_to_quat_shepperd(R))
    qc = np.array(gu._rotm_to_quat_chain(R))
    assert R_diff(quat_to_R(qs / np.linalg.norm(qs)),
                  quat_to_R(qc / np.linalg.norm(qc))) < 1e-8


# ---------------------------------------------------------------- dual part / init value

def test_solve_dual_part_orthogonality_and_reconstruction():
    rng = np.random.default_rng(11)
    R = axis_angle_to_R([0.2, 0.6, -0.4], 0.7)
    t = rng.normal(0, 100, 3)
    Rt = np.column_stack([R, t])
    q = np.array(gu._rotm_to_quat_shepperd(R))
    if q[0] < 0:
        q = -q
    p = gu._solve_dual_part(Rt, *q)
    assert abs(np.dot(q, p)) < 1e-10, np.dot(q, p)  # q . p == 0
    x = np.concatenate([q, p])
    np.testing.assert_allclose(gu.get_rt(x), Rt, atol=1e-10)


def test_get_init_val_roundtrip():
    rng = np.random.default_rng(13)
    for _ in range(20):
        R = axis_angle_to_R(rng.normal(size=3), rng.uniform(-np.pi, np.pi))
        t = rng.normal(0, 500, 3)
        Rt = np.column_stack([R, t])
        x = gu.get_init_val(Rt)
        np.testing.assert_allclose(gu.get_rt(x), Rt, atol=1e-10)
        c = gu.constrain_error(x)
        assert abs(c[0]) < 1e-10 and abs(c[1]) < 1e-8, c


def test_get_init_val_sign_convention_q0_positive():
    R = axis_angle_to_R([0.3, 0.9, 0.1], 2.5)
    x = gu.get_init_val(np.column_stack([R, [1, 2, 3]]))
    assert x[0] > 0, x[0]


def test_get_init_val_raises_on_reflection():
    # det(R) = -1 cannot be represented: reconstruction check must fire
    R = np.diag([1.0, 1.0, -1.0])
    assert_raises(ValueError, gu.get_init_val, np.column_stack([R, [0, 0, 0]]))


def test_get_dual_quaternions_init_val_recovers_pose():
    As, Rt_gt, w, uv = make_scene(n=25, noise=0.0)
    x0, init_err = gu.get_dual_quaternions_init_val(w, uv, As)
    Rt = gu.get_rt(x0)
    assert R_diff(Rt[:3, :3], Rt_gt[:3, :3]) < 1e-6
    np.testing.assert_allclose(Rt[:3, 3], Rt_gt[:3, 3], atol=1e-4)
    assert init_err < 1e-6, init_err
    c = gu.constrain_error(x0)
    assert abs(c[0]) < 1e-8 and abs(c[1]) < 1e-6, c


def test_get_dual_quaternions_init_val_tolerates_noise():
    As, Rt_gt, w, uv = make_scene(n=40, seed=5, noise=0.5)
    x0, init_err = gu.get_dual_quaternions_init_val(w, uv, As)
    Rt = gu.get_rt(x0)
    assert R_diff(Rt[:3, :3], Rt_gt[:3, :3]) < 0.02
    np.testing.assert_allclose(Rt[:3, 3], Rt_gt[:3, 3], rtol=0.02)
    assert init_err < 2.0, init_err  # ~noise level, generous bound


# ---------------------------------------------------------------- constraints & cost

def test_constrain_error_zero_on_valid_dual_quaternion():
    R = axis_angle_to_R([1, 2, 3], 0.8)
    x = gu.get_init_val(np.column_stack([R, [10, -5, 30]]))
    c = gu.constrain_error(x)
    assert abs(c[0]) < 1e-12, c
    assert abs(c[1]) < 1e-10, c


def test_constrain_error_expected_values():
    x = np.array([2.0, 0, 0, 0, 1.0, 0, 0, 0])  # |q|^2=4, q.p=2
    c = gu.constrain_error(x)
    np.testing.assert_allclose(c, [3.0, 2.0], atol=1e-15)


def test_cost_function_layout_and_length():
    As, Rt, w, uv = make_scene(n=8, noise=0.0)
    x = gu.get_init_val(Rt)
    # break the constraints deliberately
    x[0] += 0.01
    x[4] += 0.02
    r = gu._cost_function(x, As, uv, w)
    N = 8
    assert r.shape == (6 * N,), r.shape
    c = gu.constrain_error(x)
    np.testing.assert_allclose(r[2*N:4*N], c[0], atol=1e-15)
    np.testing.assert_allclose(r[4*N:6*N], c[1], atol=1e-15)
    # reprojection segment matches the standalone residual
    np.testing.assert_allclose(r[:2*N], gu.get_reprojection_error(As, gu.get_rt(x), uv, w), atol=1e-12)


# ---------------------------------------------------------------- LM optimizer

def test_lm_from_perturbed_ground_truth():
    As, Rt_gt, w, uv = make_scene(n=30, seed=21, noise=0.3)
    x_gt = gu.get_init_val(Rt_gt)
    x_init = x_gt + np.array([0.02, -0.02, 0.02, -0.02, 5.0, -5.0, 5.0, -5.0])
    x_opt, Rt_opt, mean_err, c_err = gu.optimize_dual_quaternions(x_init, As, uv, w)
    assert mean_err < 0.6, mean_err          # near noise level (0.3px)
    assert abs(c_err[0]) < 1e-6, c_err
    assert abs(c_err[1]) < 1e-4, c_err
    assert R_diff(Rt_opt[:3, :3], Rt_gt[:3, :3]) < 0.01
    np.testing.assert_allclose(Rt_opt[:3, 3], Rt_gt[:3, 3], rtol=0.01)


def test_lm_full_pipeline_on_noisy_scene():
    # DLT init + LM must land at noise level and near ground-truth pose
    As, Rt_gt, w, uv = make_scene(n=40, seed=33, noise=0.5)
    x0, _ = gu.get_dual_quaternions_init_val(w, uv, As)
    _, Rt_opt, mean_err, c_err = gu.optimize_dual_quaternions(x0, As, uv, w)
    assert mean_err < 1.0, mean_err
    assert abs(c_err[0]) < 1e-6, c_err
    assert R_diff(Rt_opt[:3, :3], Rt_gt[:3, :3]) < 0.01
    np.testing.assert_allclose(Rt_opt[:3, 3], Rt_gt[:3, 3], rtol=0.01)


def test_lm_is_idempotent_at_optimum():
    # starting from an already-optimized state must not move it
    As, Rt_gt, w, uv = make_scene(n=30, seed=55, noise=0.3)
    x0, _ = gu.get_dual_quaternions_init_val(w, uv, As)
    x1, _, e1, _ = gu.optimize_dual_quaternions(x0, As, uv, w)
    x2, _, e2, _ = gu.optimize_dual_quaternions(x1, As, uv, w)
    assert e2 <= e1 + 1e-9, (e1, e2)
    np.testing.assert_allclose(x1, x2, atol=1e-6)


def test_lm_noise_free_recovers_exact_pose():
    As, Rt_gt, w, uv = make_scene(n=30, seed=77, noise=0.0)
    x0, _ = gu.get_dual_quaternions_init_val(w, uv, As)
    _, Rt_opt, mean_err, _ = gu.optimize_dual_quaternions(x0, As, uv, w)
    assert mean_err < 1e-6, mean_err
    assert R_diff(Rt_opt[:3, :3], Rt_gt[:3, :3]) < 1e-6
    np.testing.assert_allclose(Rt_opt[:3, 3], Rt_gt[:3, 3], atol=1e-3)


# ---------------------------------------------------------------- config loader

def test_config_loader_repo_config():
    cfg = load_config()
    assert cfg.num_images == 78
    for p in (cfg.param_dir, cfg.data_dir, cfg.result_txt, cfg.x0_dqt_all_txt,
              cfg.intrinsics_path, cfg.world_points_path):
        assert os.path.isabs(p), p
    assert cfg.image_points_path(3).endswith(
        os.path.join("3", cfg.image_points_file))
    # referenced files actually exist in this repo
    assert os.path.isfile(cfg.intrinsics_path)
    assert os.path.isfile(cfg.world_points_path)
    assert os.path.isfile(cfg.result_txt)


def test_config_loader_relative_resolution():
    # relative paths must resolve against the config file's directory
    with tempfile.TemporaryDirectory() as tmp:
        sub = os.path.join(tmp, "cfg")
        os.makedirs(sub)
        path = os.path.join(sub, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"data": {"param_dir": "p", "data_dir": "d",'
                    ' "intrinsics_file": "a.txt", "world_points_file": "w.txt",'
                    ' "image_points_file": "u.txt", "result_txt": "r.txt",'
                    ' "x0_dqt_all_txt": "x.txt"}, "pipeline": {"num_images": 9}}')
        cfg = load_config(path)
        assert cfg.param_dir == os.path.join(sub, "p")
        assert cfg.num_images == 9
        assert cfg.image_points_path(2) == os.path.join(sub, "d", "2", "u.txt")


def test_config_loader_missing_file_raises():
    assert_raises(FileNotFoundError, load_config, "nonexistent_config.json")


# ---------------------------------------------------------------- runner

def main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    n_fail = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception:
            n_fail += 1
            print(f"FAIL  {name}")
            traceback.print_exc(limit=2)
    print("-" * 50)
    print(f"{len(tests) - n_fail}/{len(tests)} passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
