# rl_motion

基于 C++17 + MuJoCo + ONNX Runtime 的 Unitree Go2 四足机器人仿真与策略推理项目。

- 用 **MuJoCo** 加载 `mujoco_menagerie` 中的 Go2 模型进行物理仿真
- 用 **ONNX Runtime** 在 C++ 中加载并运行 PyTorch 导出的策略网络
- 用 **Eigen** 处理状态向量、矩阵运算
- 用 **CTest** 做单元测试
- 提供 Python 脚本导出测试 ONNX 模型、绘制仿真曲线

## 目录结构

```
.
├── CMakeLists.txt
├── include/
│   ├── policy_runner.hpp    # PolicyRunner：ONNX 模型加载与推理
│   └── robot_types.hpp      # 关节维度常量、RobotState、ErrorCode
├── src/
│   ├── main_inspect.cpp     # Go2 模型加载、仿真并输出 CSV
│   └── policy_runner.cpp    # PolicyRunner 实现
├── tests/
│   └── test_policy_runner.cpp  # PolicyRunner 单元测试
├── scripts/
│   ├── export_dummy_onnx.py # 用 PyTorch 生成测试用 ONNX 模型与参考输出
│   └── plot_mjdata.py       # 读取 CSV 并绘制 time 曲线图
└── mujoco_menagerie/        # 第三方模型库（不入 git，需单独 clone）
```

## 依赖

| 依赖 | 版本（开发环境） | 说明 |
|---|---|---|
| C++ 编译器 | GCC 13.3 | 需要 C++17 |
| CMake | ≥ 3.16（开发环境 3.28） | |
| Eigen3 | 3.4.0 | `sudo apt install libeigen3-dev`，头文件在 `/usr/include/eigen3` |
| MuJoCo | 4.2.0 | 官方预编译包，默认放在 `~/.mujoco/mujoco-4.2.0` |
| ONNX Runtime | 1.32.0（CPU） | 官方预编译包，默认放在 `~/onnxruntime/onnxruntime-linux-x64-1.32.0` |
| Python | 3.12 | 可选，仅用于脚本（torch / numpy / matplotlib） |

### 准备 MuJoCo

从 [MuJoCo releases](https://github.com/google-deepmind/mujoco/releases) 下载 `mujoco-4.2.0-linux-x86_64.tar.gz` 并解压到 `~/.mujoco/`：

```bash
mkdir -p ~/.mujoco && cd ~/.mujoco
# 下载并解压后应存在 ~/.mujoco/mujoco-4.2.0/lib/cmake/mujoco
```

### 准备 ONNX Runtime

从 [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) 下载 CPU 版 `onnxruntime-linux-x64-1.32.0.tgz` 并解压到 `~/onnxruntime/`。

> 1.32.0 官方包的 CMake config 期望 `lib64/` 与 `include/onnxruntime/`，但压缩包实际是 `lib/` 和 `include/`，需要建两个兼容软链接：
>
> ```bash
> cd ~/onnxruntime/onnxruntime-linux-x64-1.32.0
> ln -sfn lib lib64
> ln -sfn . include/onnxruntime
> ```

### 准备 Go2 模型

`mujoco_menagerie/` 被 `.gitignore` 忽略，需要自行拉取 `unitree_go2` 目录：

```bash
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
cd mujoco_menagerie
git sparse-checkout set unitree_go2
```

完成后应存在 `mujoco_menagerie/unitree_go2/scene.xml`、`go2.xml`、`assets/`。

## 构建

```bash
cmake -S . -B build
cmake --build build -j
```

依赖路径可通过缓存变量覆盖：

```bash
cmake -S . -B build \
  -DMUJOCO_HOME=/path/to/mujoco \
  -DONNXRUNTIME_HOME=/path/to/onnxruntime
```

产物在 `build/` 下：

- `librl_motion.a`：策略推理库
- `main_inspect`：Go2 模型检查 / 仿真程序
- `test_policy_runner`：单元测试程序
- `compile_commands.json`：供 IDE 使用的编译数据库

## 运行

### 模型检查与仿真 (`main_inspect`)

在项目根目录运行（模型路径是相对路径）：

```bash
./build/main_inspect
```

程序会：

1. 加载 `mujoco_menagerie/unitree_go2/scene.xml`
2. 打印 Go2 的关节表（名称、类型、`qpos_adr`、`dof_adr`、限位等）
3. 仿真 10 秒，每步把 `time`、全部 `qpos`、全部 `qvel` 写入 CSV（默认 `build/sim_data.csv`，可通过第一个命令行参数指定路径）
4. 每 50 步向终端打印一次基座位置 / 速度

Go2 模型维度：`nq = 19`（7 自由基座 + 12 关节），`nv = 18`，`nu = 12`。

### 测试

先生成测试用的 ONNX 模型和参考输入输出（见下文 Python 环境），再运行 CTest：

```bash
source .venv/bin/activate
python scripts/export_dummy_onnx.py     # 生成到 build/test_assets/

ctest --test-dir build --output-on-failure
```

`test_policy_runner` 覆盖：未初始化推理、模型加载失败、输入输出维度不匹配、非法输入（维度错 / NaN / Inf）、以及输出与 PyTorch 参考结果的最大误差 `< 1e-5`。

## Python 脚本

### 虚拟环境

```bash
source .venv/bin/activate
# 或直接使用 .venv/bin/python
```

依赖：`torch`（CPU 版）、`onnxscript`、`onnx`、`numpy`、`matplotlib`。

### `scripts/export_dummy_onnx.py`

用 PyTorch 定义一个 45 维输入 / 12 维输出的 MLP，导出 `build/test_assets/dummy_policy.onnx`，并保存 `ref_obs.txt`、`ref_action.txt` 作为 C++ 测试的参考输出：

```bash
python scripts/export_dummy_onnx.py
```

### `scripts/plot_mjdata.py`

读取 `main_inspect` 写出的 CSV，绘制以 time 为横轴的曲线图：

```bash
# 默认：画 qpos[0:3] 和 qvel[0:3] 到 build/sim_plot.png
python scripts/plot_mjdata.py

# 指定字段与输出
python scripts/plot_mjdata.py --fields "qpos[7:19],qvel[6:18]" --out build/joints.png

# 指定其他 CSV
python scripts/plot_mjdata.py --csv build/sim_data.csv
```

支持 `--fields` 写法：`qpos`、`qpos[0:3]`、`qvel[0]` 等，列名对应 CSV 中的 `qpos_0`、`qvel_0`……

## 代码说明

### `PolicyRunner`

```cpp
PolicyRunner runner;
rl_motion::ErrorCode err = runner.Load("build/test_assets/dummy_policy.onnx", 45, 12);
Eigen::VectorXf obs = Eigen::VectorXf::Random(45);
Eigen::VectorXf action;
err = runner.Infer(obs, action);
```

- `Load()`：创建 ONNX Runtime session，记录输入/输出名称，并校验模型输入输出形状是否为 `[1, obs_dim]` / `[1, act_dim]`
- `Infer()`：检查 session 与输入合法性（维度、有限值），创建张量并执行推理；异常或非有限输出通过 `ErrorCode` 返回

### `robot_types.hpp`

- 常量：`kNumLegs = 4`、`kJointsPerLeg = 3`、`kNumJoints = 12`、`Leg` 枚举及 `JointIndex()`
- 类型：`JointPos`、`JointVel`、`Action`、`BasePos` 等 Eigen 固定大小向量
- 结构体：`RobotState`（time、基座位姿、速度、关节角等）
- 枚举：`ErrorCode` 与 `ErrorCodeName()`

## 常见问题

- **`find_package(mujoco/onnxruntime)` 失败**：确认安装路径与默认 `MUJOCO_HOME` / `ONNXRUNTIME_HOME` 一致，或通过 `-D` 覆盖；ONNX Runtime 1.32.0 记得建软链接。
- **VS Code 报找不到头文件**：重新执行 `cmake -S . -B build` 更新 `build/compile_commands.json`，必要时执行 “C/C++: Reset IntelliSense Database”。
- **`main_inspect` 找不到场景文件**：需在项目根目录运行。
- **CTest 报缺少 `build/test_assets`**：先运行 `scripts/export_dummy_onnx.py`。
