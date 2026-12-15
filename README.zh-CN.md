# TerraSense

[English](README.md) · [命令行与 Python SDK](docs/07_sdk_cli.md) · [数据集轨迹](src/TerraSense/examples/datasets/README.md)

TerraSense 使用 MuJoCo 模拟下肢外骨骼的穿戴式感知。沿同一条轨迹走过平地、坡道和楼梯，改变光照、材质或传感器安装位置，即可比较不同条件下的观测。每条 HDF5 记录可追溯到路线、人体、传感器标定和仿真时间。

![八段路线与腰膝 RGB-D、ToF 和腰部与双腿 IMU 同步回放](media/workbench.gif)

## 快速开始

x86-64 · Python 3.11（含 venv）或 uv · [依赖版本](manifests/environment.freeze.txt)

### Linux（OpenGL/EGL）

```bash
./install.sh
export PATH="$PWD/env/bin:$PATH"
mkdir -p ~/terrasense-task
cd ~/terrasense-task
```

### Windows PowerShell

```powershell
./install.ps1
$env:Path = "$PWD\env\Scripts;$env:Path"
New-Item -ItemType Directory -Force ~/terrasense-task | Out-Null
Set-Location ~/terrasense-task
```

### 录制数据

```sh
terrasense new
terrasense record
terrasense render-frame 1001 --only waist.rgb,imu.waist
```

`new` 创建四份带注释的 JSONC 配置和一份录制清单。`record` 生成或复用轨迹，将整段数据写入工程根目录的 `output/<批次>/<任务ID>/episode.h5`。工作台和命令行都显示当前阶段、进度、预计剩余时间和[输出路径](docs/07_sdk_cli.md#输出与进度)。

最后一条命令单独保存腰部 RGB 和腰部 IMU 的单帧 HDF5。1001 ms 到相邻物理步等距，取较早的 1000 ms。

执行 `terrasense run` 打开工作台，在主窗下方选择「录制数据」。批量处理可先用 `terrasense solve` 求解，再用 `terrasense render` 录制。用 `terrasense examples` 查看 70 条数据集轨迹，或用 `terrasense run gait120-stable terrain_S081_flat` 直接回放一条。

## 从路线到观测

![轨迹规划、求解、验收与复用流程](docs/images/trajectory-generation.png)

1. 输入[地形](docs/01_terrain.md)、[人体](docs/02_human_model.md)和[运动偏好](docs/03_motion_preference.md)。步速用 m/s，步频用步/min，基础步长为 `60 × 步速 / 步频`。规划器将足印布置在可落脚表面。
2. 求解器将步态先验对齐触地时刻，在接触和关节约束下优化全身姿态。每 2 ms 检查足地接触和净空，通过后将姿态、足底目标和时间写入 [NPZ](docs/06_trajectory_generation_and_cache_protocol.md)。
3. 调整[传感器安装](docs/04_sensor_configuration.md)、墙、围栏、材质或灯光时复用轨迹。各路按自身时钟采样，坐标系、单位与地形标签见 [HDF5 协议](docs/05_recording_data_protocol.md)。

| 默认通道 | 频率 | 输出 |
| --- | ---: | --- |
| 腰、右膝 RGB 与深度 | 30 Hz | 640 × 480 彩色图与光轴深度（米） |
| 腰、右膝 ToF | 50 Hz | 沿射线的距离（米） |
| 腰部、双侧大腿、小腿和足部 IMU | 100 Hz | 比力、角速度和姿态 |

默认录制 13 路。腰部 IMU 与腰部 RGB 共用光心和光学坐标轴，独立采样。

## 实测指标

根据 [Gait120 与 Baetens 的 45 组试次参数](src/TerraSense/examples/datasets/README.md)生成轨迹，每类地形 9 条。按参与者、试次和地形配对，以相邻两次右脚触地为一个步态周期。仿真取目标路段中间的完整周期。将实测和仿真关节角分别线性插值到 101 个等距相位点，逐试次计算均方根误差（RMSE）。髋屈伸、膝屈伸和踝背屈的中位数分别为 **7.36°、11.84°、8.40°**。

![五类地形右腿关节角，蓝色实线为实测，橙色虚线为仿真](media/joint-angles.png)

各图显示同一地形的逐相位角度中位数和 9 个试次的 RMSE 中位数。膝屈伸误差最大的两类地形是上楼和下坡，中位数分别为 17.22° 和 16.26°。

按 2 ms 间隔检查足地接触，604 个计划触地全部匹配，鞋底最大穿入 0.669 mm，支撑锚点最大误差 0.564 mm。

[八段路线](src/TerraSense/examples/terrains/example.json)的仿真时长为 23.42 s。按默认频率录制 [example.npz](src/TerraSense/examples/trajectories/example.npz)，腰、膝各得到 703 帧 RGB、703 帧深度和 1,171 个 ToF 样本，七路 IMU 各得到 2,342 个样本。随包还提供 [5 m 平地轨迹](src/TerraSense/examples/trajectories/level-ground.npz)。

## 预览

主窗显示路线与人体。副窗的左右按钮分别切换大腿、小腿、足部和关闭，腰部按钮独立开关。

![主视窗](docs/images/workbench-scene.png)
![传感器副视窗](docs/images/workbench-sensors.png)

[软件引用](CITATION.cff) · [版本记录](CHANGELOG.md) · [MIT 许可](LICENSE) · [第三方来源](THIRD_PARTY_NOTICES.md)
