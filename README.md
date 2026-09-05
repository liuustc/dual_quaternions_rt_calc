# Dual Quaternion Monocular Camera Pose Estimation

基于对偶四元数的单目相机位姿（R, t）求解。使用 DLT 初始化 + Levenberg-Marquardt 优化，从 2D-3D 点对应关系估计相机外参。

## 目录结构

```
├── MATLAB/                          # 原始 MATLAB 实现
│   ├── main.m                       # 主流程
│   ├── get_dual_quaternions_init_val.m  # DLT 初值计算
│   ├── optimize_dual_quaternions.m  # LM 优化
│   └── to_liuhui_20200611.m         # 独立测试脚本
├── Python/                          # Python 移植
│   ├── geometry_utils.py            # 核心算法库
│   ├── main.py                      # 主流程（等价于 MATLAB/main.m）
│   ├── test_init.py                 # 验证 DLT 初值（旋转矩阵匹配度）
│   └── test_optimize.py             # 验证 LM 优化（反投误差匹配度）
├── cpp/                             # C++ 移植（CMake + Eigen）
│   ├── CMakeLists.txt
│   ├── src/                         # data_io / geometry_utils / main
│   └── test/                        # test_init / test_optimize
├── cali_09/                         # 标定数据集（78 张图像）
│   ├── param/                       # 共享参数（C++ 使用）
│   ├── 参数/                        # 共享参数（MATLAB 使用，与 param/ 内容相同）
│   │   ├── As_k3r_new.txt           # 相机内参矩阵 3×3
│   │   ├── k3r_new.txt              # 畸变系数（未使用，输入已去畸变）
│   │   └── w3d_bazi_mean.txt        # 世界坐标系 3D 点
│   └── 1/ ~ 78/                     # 每张图像的数据
│       ├── uv_without_distortion.txt # 去畸变后的 2D 像素坐标
│       └── CoorCode_ins.txt         # 辅助元数据
├── x0_dqt_all.txt                   # MATLAB 输出的初值参考
└── result.txt                       # MATLAB 输出的优化结果参考
```

## 算法流程

### 1. DLT 初始化

对每张标定图像：

1. 通过 point_id 匹配 2D 像素点与 3D 世界点
2. 对 2D/3D 点做各向同性归一化（质心平移 + 缩放至平均距离 √2）
3. 构建 DLT 矩阵 A（2N×12），SVD 求解投影矩阵 P（3×4）
4. 分解 Rt0 = As⁻¹·P，SVD 提取旋转矩阵 R（强制 det(R)=1），缩放平移 t
5. 从 R 提取四元数 [q0,q1,q2,q3]，求解对偶部分 [p0,px,py,pz]

### 2. LM 优化

状态向量：`x = [q0, q1, q2, q3, p0, px, py, pz]`（8 参数）

代价函数（`lsqnonlin` / `scipy.optimize.least_squares(method='lm')`）：

- 反投残差：`u_obs - u_proj`, `v_obs - v_proj`（每个点 2 个残差）
- 约束惩罚（软约束，追加到残差向量）：
  - `c1 = q0² + q1² + q2² + q3² - 1 = 0`（单位四元数）
  - `c2 = q0·p0 + q1·px + q2·py + q3·pz = 0`（对偶正交性）

### 3. 从对偶四元数重建 [R|t]

```
R = [q0²+q1²-q2²-q3²    2(q1q2-q0q3)        2(q0q2+q1q3)
     2(q0q3+q1q2)        q0²-q1²+q2²-q3²     2(q2q3-q0q1)
     2(q1q3-q0q2)        2(q0q1+q2q3)        q0²-q1²-q2²+q3²]

t = [2q0px - 2q1p0 + 2q2pz - 2q3py
     2q0py - 2q1pz - 2q2p0 + 2q3px
     2q0pz + 2q1py - 2q2px - 2q3p0]
```

## 运行

### Python

```bash
# 需要 numpy, scipy
python Python/main.py
```

输出：每张图像的反投误差、约束误差、耗时，以及与 MATLAB result.txt 的比对。

### C++

```bash
cmake -S cpp -B cpp/build -G "MinGW Makefiles" \
      -DCMAKE_CXX_COMPILER=C:/mingw64/bin/g++.exe \
      -DCMAKE_MAKE_PROGRAM=C:/mingw64/bin/mingw32-make.exe
cmake --build cpp/build
ctest --test-dir cpp/build
cpp/build/dq_main.exe          # 主流程（等价于 MATLAB/main.m）
```

依赖 Eigen 3.4（`CMakeLists.txt` 中 `EIGEN3_INCLUDE_DIR` 指向本地路径，可按需修改）。

### MATLAB

在 MATLAB 中打开 `MATLAB/main.m` 运行（路径已指向本仓库 `cali_09/`）。需要 Optimization Toolbox（`lsqnonlin`）。

## 数据格式

| 文件 | 格式 | 说明 |
|------|------|------|
| `As_k3r_new.txt` | 3×3 矩阵 | 内参矩阵 K（fx, fy, s, cx, cy） |
| `w3d_bazi_mean.txt` | 103×4 | 3D 世界坐标 [x, y, z, point_id] |
| `uv_without_distortion.txt` | N×3 | 2D 像素坐标 [u, v, point_id]（已去畸变） |
| `k3r_new.txt` | 1×3 | 畸变系数（输入已去畸变，实际未使用） |

point_id 用于 2D-3D 点匹配，`np.intersect1d` 取交集。

## 验证结果

78 张标定图像全部通过（与 MATLAB 输出比对）：

| 测试 | 验证内容 | 最大误差 |
|------|----------|----------|
| `Python/test_init.py`、`cpp/test/test_init.cpp` | 旋转矩阵 R 匹配 | 1.1e-10 |
| `Python/test_optimize.py`、`cpp/test/test_optimize.cpp` | 反投误差匹配 | 8.5e-09 px |

预期反投误差：0.05–0.08 px/图像。

## R→四元数提取方法

`geometry_utils.py` 提供两种方法（默认 Shepperd）：

- **Shepperd**（`method='shepperd'`）：先选最大分量做锚点，分母 ≥ 2，数值稳定
- **Chain**（`method='chain'`）：MATLAB 原始方法，链式除法，对当前数据集有效但对一般旋转不鲁棒

## 依赖

- Python ≥ 3.8
- numpy
- scipy（`scipy.optimize.least_squares`）
- MATLAB（原始实现，需 Optimization Toolbox）
