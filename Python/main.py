"""
Python port of main.m — dual quaternion camera pose estimation.
Runs DLT init + LM optimization on 78 calibration images, prints reprojection error.
"""
import os, sys, time, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry_utils import (
    get_dual_quaternions_init_val, optimize_dual_quaternions,
)


def load_result_txt(path):
    """Parse result.txt -> dict idx -> (reproj_err, runtime_s)"""
    ref = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    idx = int(parts[0])
                    ref[idx] = (float(parts[1]), float(parts[2]))
                except ValueError:
                    continue
    return ref


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    param_dir = os.path.join(base, "..", "cali_09", "\u53c2\u6570")
    data_dir = os.path.join(base, "..", "cali_09")
    result_path = os.path.join(base, "..", "result.txt")

    As = np.loadtxt(os.path.join(param_dir, "As_k3r_new.txt"))
    w3d = np.loadtxt(os.path.join(param_dir, "w3d_bazi_mean.txt"))
    ref = load_result_txt(result_path)

    N = 78
    error_collect = np.zeros((N, 3))
    t_total = time.time()

    for idx in range(1, N + 1):
        uv_raw = np.loadtxt(os.path.join(data_dir, str(idx), "uv_without_distortion.txt"))
        _, ia, ib = np.intersect1d(uv_raw[:, -1], w3d[:, -1], return_indices=True)
        w = np.column_stack([w3d[ib, :3], np.ones(len(ib))])
        uv = np.column_stack([uv_raw[ia, :2], np.ones(len(ia))])

        t0 = time.time()
        x0_dqt, _ = get_dual_quaternions_init_val(w, uv, As)
        _, _, reproj_err, c_err = optimize_dual_quaternions(x0_dqt, As, uv, w)
        elapsed = time.time() - t0

        print(f"reproject mean error {reproj_err:.3f}px, constrain error [ {c_err[0]:e}, {c_err[1]:e} ], runtime {elapsed:.3f}s")
        error_collect[idx - 1, :] = [idx, reproj_err, elapsed]

    dt = time.time() - t_total

    index = error_collect[:, 0].astype(int)
    error_pix = error_collect[:, 1]
    runtime_s = error_collect[:, 2]

    print(f"\n{'index':>5}  {'error_pix':>12}  {'runtime_s':>10}")
    print("-" * 32)
    for i in range(N):
        print(f"{index[i]:5d}  {error_pix[i]:12.6f}  {runtime_s[i]:10.6f}")

    print(f"\ntotal runtime: {dt:.4f}s")

    # Compare with MATLAB result.txt
    print(f"\n{'='*55}")
    print(f"Compare with MATLAB result.txt")
    print(f"{'='*55}")
    print(f"{'idx':>3}  {'py_err':>10}  {'mat_err':>10}  {'diff':>10}  {'status'}")
    print("-" * 55)
    max_diff = 0.0
    all_pass = True
    for i in range(N):
        idx = int(error_collect[i, 0])
        py_err = error_collect[i, 1]
        mat_err = ref[idx][0]
        diff = abs(py_err - mat_err)
        max_diff = max(max_diff, diff)
        ok = diff < 1e-3
        if not ok:
            all_pass = False
        print(f"{idx:3d}  {py_err:10.6f}  {mat_err:10.6f}  {diff:10.2e}  {'OK' if ok else 'FAIL'}")

    print("-" * 55)
    print(f"Max diff: {max_diff:.2e}")
    if all_pass:
        print("PASS — all reprojection errors match MATLAB (< 1e-3)")
    else:
        print("FAIL — some errors diverge")


if __name__ == "__main__":
    main()
