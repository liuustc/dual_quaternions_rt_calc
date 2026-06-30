"""
Test: run full pipeline (init + LM optimize) for all 78 images,
compare reprojection errors with result.txt.
"""
import os, sys, time, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Python"))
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
            if not line or line.startswith("序号") or line.startswith("-"):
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
    base = os.path.dirname(os.path.abspath(__file__))
    param_dir = os.path.join(base, "cali_09", "\u53c2\u6570")
    data_dir = os.path.join(base, "cali_09")
    result_path = os.path.join(base, "result.txt")

    As = np.loadtxt(os.path.join(param_dir, "As_k3r_new.txt"))
    w3d = np.loadtxt(os.path.join(param_dir, "w3d_bazi_mean.txt"))
    ref = load_result_txt(result_path)

    N = 78
    max_err_diff = 0.0
    all_pass = True

    print(f"{'idx':>3}  {'py_err':>10}  {'mat_err':>10}  {'diff':>10}  {'status':>5}")
    print("-" * 50)

    for idx in range(1, N + 1):
        uv_raw = np.loadtxt(os.path.join(data_dir, str(idx), "uv_without_distortion.txt"))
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


if __name__ == "__main__":
    main()
