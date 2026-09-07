"""
Test: run full pipeline (init + LM optimize) for all calibration images,
compare reprojection errors with result.txt.
Usage: python test_optimize.py [config_json]
"""
import os, sys, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_loader import load_config
from geometry_utils import (
    get_dual_quaternions_init_val, optimize_dual_quaternions,
    get_rt, get_reprojection_error,
)


def load_result_txt(path):
    """Parse result.txt -> dict idx -> (reproj_err, runtime_s)"""
    ref = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    idx = int(parts[0])
                    err = float(parts[1])
                    t = float(parts[2])
                    ref[idx] = (err, t)
                except ValueError:
                    continue
    return ref


def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)

    As = np.loadtxt(cfg.intrinsics_path)
    w3d = np.loadtxt(cfg.world_points_path)
    ref = load_result_txt(cfg.result_txt)

    N = cfg.num_images
    max_err_diff = 0.0
    all_pass = True

    print(f"{'idx':>3}  {'py_err':>10}  {'mat_err':>10}  {'diff':>10}  {'status':>5}")
    print("-" * 50)

    for idx in range(1, N + 1):
        uv_raw = np.loadtxt(cfg.image_points_path(idx))
        _, ia, ib = np.intersect1d(uv_raw[:, -1], w3d[:, -1], return_indices=True)
        w = np.column_stack([w3d[ib, :3], np.ones(len(ib))])
        uv = np.column_stack([uv_raw[ia, :2], np.ones(len(ia))])

        t0 = time.time()
        x0_dqt, init_err = get_dual_quaternions_init_val(w, uv, As)
        _, _, py_err, c_err = optimize_dual_quaternions(x0_dqt, As, uv, w)
        elapsed = time.time() - t0

        mat_err = ref[idx][0]
        diff = abs(py_err - mat_err)
        max_err_diff = max(max_err_diff, diff)

        ok = diff < 1e-3
        if not ok:
            all_pass = False
        status = "OK" if ok else "FAIL"
        print(f"{idx:3d}  {py_err:10.6f}  {mat_err:10.6f}  {diff:10.2e}  {status:5}")

    print(f"\nMax error diff: {max_err_diff:.2e}")
    if all_pass:
        print("PASS — all reprojection errors match MATLAB (< 1e-3)")
    else:
        print("FAIL — some errors diverge")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
