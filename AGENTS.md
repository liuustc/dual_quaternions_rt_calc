# AGENTS.md

## Project Overview

Monocular camera pose (R, t) estimation via dual quaternions: DLT initialization +
Levenberg-Marquardt optimization. Three implementations of the same algorithm:
MATLAB (original), Python (verified port), C++ (CMake + Eigen port).

## Repository Structure

- `MATLAB/` — original MATLAB implementation
  - `main.m` — entry point; runs pose estimation on 78 calibration images
  - `get_dual_quaternions_init_val.m` — DLT-based initialization + quaternion extraction
  - `optimize_dual_quaternions.m` — LM optimization with dual quaternion constraints
  - `to_liuhui_20200611.m` — standalone test/utility script
- `Python/` — verified Python port
  - `geometry_utils.py` — core algorithm (normalize, DLT, Shepperd/chain, LM, cost, jacobian)
  - `main.py` — main pipeline (equivalent to MATLAB/main.m)
  - `test_init.py`, `test_optimize.py` — verification against MATLAB references
- `cpp/` — C++ port (CMake + Eigen, hand-written MINPACK-style LM)
  - `CMakeLists.txt`, `src/` (data_io, geometry_utils, main), `test/` (test_init, test_optimize)
  - `build/` — build artifacts (git-ignored)
- `cali_09/` — calibration dataset (78 image folders + shared params)
  - `param/` (English) and `参数/` (Chinese) hold identical files; C++ uses `param/`, MATLAB uses `参数/`
- `result.txt`, `x0_dqt_all.txt` — MATLAB reference outputs used by the tests

## Build & Test (C++)

```bash
cmake -S cpp -B cpp/build -G "MinGW Makefiles" \
      -DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe \
      -DCMAKE_MAKE_PROGRAM=C:/mingw64/bin/mingw32-make.exe
cmake --build cpp/build
ctest --test-dir cpp/build   # both tests must pass (exit 0)
```

## Critical Gotchas

- **Hardcoded paths**: `cpp/src/main.cpp`, `cpp/test/*.cpp` and `MATLAB/main.m` contain
  absolute paths pointing to this repository's location. If the repo moves, update them.
- **Eigen**: `CMakeLists.txt` points to `D:/20200102/to_liuhui_20200330/eigen-3.4.1`.
  Do NOT use the old `D:\20200102\eigen3` (corrupted 3.3.90 copy: broken typedefs and a bad
  `Transpositions.h` patch).
- **Residual vector layout** (length 4N): `[reproj(2N); c1×N; c2×N]` — each constraint term is
  replicated N times (once per point), NOT 2N. An out-of-bounds `segment(4N, 2N)` here silently
  corrupts the heap under `NDEBUG` (Release) and aborts under debug asserts.
- **Rt is 3×4 everywhere** (Python `get_rt` returns 3x4); the DLT projection matrix is 3×4.
- Eigen 3.4 has no `Eigen::SVD`/`FullSVD` (use `Eigen::JacobiSVD`) and no `Vector12d`/`Matrix8d`
  typedefs (use explicit `Eigen::Matrix<double,N,1>`).
- **Chinese-named data folder** `cali_09/参数/`: MATLAB loads from it; keep the encoding intact
  (edit that path byte-safely, e.g. via ISO-8859-1 round-trip).

## Verification

Expected reprojection error: ~0.05–0.08 px per image.
Tests compare against `x0_dqt_all.txt` (init) and `result.txt` (optimized), tolerance 1e-3 px.
