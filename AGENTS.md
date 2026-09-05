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
  - `CMakeLists.txt`, `build.ps1` (one-click MinGW build), `src/` (data_io, geometry_utils, main),
    `test/` (test_init, test_optimize)
  - `build/` — build artifacts (git-ignored)
- `cali_09/` — calibration dataset (78 image folders + shared params)
  - `param/` (English) and `参数/` (Chinese) hold identical files; C++ uses `param/`, MATLAB uses `参数/`
- `result.txt`, `x0_dqt_all.txt` — MATLAB reference outputs used by the tests

## Build & Test (C++)

One-click (MinGW Makefiles, Release; auto-wipes `cpp/build` if it was configured with a
different generator, e.g. Visual Studio):

```powershell
cpp\build.ps1 -Test
```

Manual equivalent:

```bash
cmake -S cpp -B cpp/build -G "MinGW Makefiles" \
      -DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe \
      -DCMAKE_MAKE_PROGRAM=C:/mingw64/bin/mingw32-make.exe
cmake --build cpp/build
ctest --test-dir cpp/build   # both tests must pass (exit 0)
```

## Coding Conventions (C++)

- Google style via the repo-root `.clang-format` (run `clang-format -i` on
  `cpp/src/*.h` and `cpp/src/*.cpp`, `cpp/test/*.cpp`).
- Always use braces for if/for/while/else, even single-statement bodies; the
  body statement goes on its own line (no `if (...) { break; }`).
- One declaration per statement (no `int a, b, c;`).
- No uninitialized objects: initialize matrices/arrays
  (`Eigen::Matrix<double, 3, 4> Rt = {};`).
- These three extra rules are not enforceable by clang-format; the notes above
  `BasedOnStyle` in `.clang-format` document them.

## Critical Gotchas

- **Hardcoded paths**: `cpp/src/main.cpp`, `cpp/test/*.cpp` and `MATLAB/main.m` contain
  absolute paths pointing to this repository's location. If the repo moves, update them.
- **Eigen**: `CMakeLists.txt` points to `D:/20200102/to_liuhui_20200330/eigen-3.4.1`.
  Do NOT use the old `D:\20200102\eigen3` (corrupted 3.3.90 copy: broken typedefs and a bad
  `Transpositions.h` patch).
- **Residual vector layout** (length 6N): `[reproj(2N); c1×2N; c2×2N]` — each constraint scalar
  is replicated 2N times (the length of the reprojection residual), exactly matching the Python
  (`np.full(len(reproj_err), c)`) and MATLAB (`ones(size(reproj_err))*c`) references. Do not
  "shrink" it to N-length segments: that halves the constraint weight and the optimum stops
  matching the reference on tighter/noisier data.
- **Rt is 3×4 everywhere** (Python `get_rt` returns 3x4); the DLT projection matrix is 3×4.
- Eigen 3.4 has no `Eigen::SVD`/`FullSVD` (use `Eigen::JacobiSVD`) and no `Vector12d`/`Matrix8d`
  typedefs (use explicit `Eigen::Matrix<double,N,1>`).
- **Chinese-named data folder** `cali_09/参数/`: MATLAB loads from it; keep the encoding intact
  (edit that path byte-safely, e.g. via ISO-8859-1 round-trip).

## Verification

Expected reprojection error: ~0.05–0.08 px per image.
Tests compare against `x0_dqt_all.txt` (init) and `result.txt` (optimized), tolerance 1e-3 px.
