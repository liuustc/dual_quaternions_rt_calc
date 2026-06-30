"""
Test: verify Python init matches MATLAB by comparing Rt geometry and reprojection.
The reference x0_dqt_all.txt uses a different dual quaternion parametrization
(pz≈0, no q·p=0 constraint), so we compare Rt matrices and reprojection errors
instead of raw parameters.
"""
import os, sys, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "Python"))
from geometry_utils import get_dual_quaternions_init_val, get_rt, get_reprojection_error


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    param_dir = os.path.join(base, "cali_09", "\u53c2\u6570")
    data_dir = os.path.join(base, "cali_09")

    As = np.loadtxt(os.path.join(param_dir, "As_k3r_new.txt"))
    w3d = np.loadtxt(os.path.join(param_dir, "w3d_bazi_mean.txt"))
    ref = np.loadtxt(os.path.join(base, "x0_dqt_all.txt"), delimiter="\t")

    N = 78
    max_R_diff = 0.0
    max_reproj = 0.0
    all_pass = True

    for idx in range(1, N + 1):
        uv_raw = np.loadtxt(os.path.join(data_dir, str(idx), "uv_without_distortion.txt"))
        _, ia, ib = np.intersect1d(uv_raw[:, -1], w3d[:, -1], return_indices=True)
        w = np.column_stack([w3d[ib, :3], np.ones(len(ib))])
        uv = np.column_stack([uv_raw[ia, :2], np.ones(len(ia))])

        x0_dqt, init_err = get_dual_quaternions_init_val(w, uv, As)
        my_Rt = get_rt(x0_dqt)
        ref_Rt = get_rt(ref[idx - 1, :])

        R_diff = min(np.linalg.norm(my_Rt[:3, :3] - ref_Rt[:3, :3]),
                     np.linalg.norm(my_Rt[:3, :3] + ref_Rt[:3, :3]))
        reproj_rmse = np.sqrt(np.mean(get_reprojection_error(As, my_Rt, uv, w)**2))

        max_R_diff = max(max_R_diff, R_diff)
        max_reproj = max(max_reproj, reproj_rmse)

        ok = R_diff < 1e-3 and reproj_rmse < 5.0
        if not ok:
            all_pass = False
        status = "OK" if ok else "FAIL"
        print(f"[{idx:2d}] R_diff={R_diff:.1e}  reproj={reproj_rmse:.3f}px  {status}")

    print(f"\nMax R diff: {max_R_diff:.1e}")
    print(f"Max reprojection RMSE: {max_reproj:.3f}px")
    if all_pass:
        print("PASS — rotation matches reference, reprojection < 5px for all images")
    else:
        print("FAIL")


if __name__ == "__main__":
    main()
