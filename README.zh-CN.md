# TerraSense

[English](README.md) · [命令行与 Python SDK](docs/07_sdk_cli.md) · [数据集轨迹](src/TerraSense/examples/datasets/README.md)

**TerraSense** 是面向下肢外骨骼与智能穿戴设备的开源仿真平台。它基于 MuJoCo 生成人体行走轨迹，为地形识别、场景识别和可穿戴感知研究提供带标签的多模态数据。

沿同一条轨迹走过平地、坡道和楼梯，改变光照、材质或传感器安装位置，即可比较不同条件下的观测。每条 HDF5 记录按统一的仿真时钟保存 RGB-D 图像、单维 ToF 测距、IMU 数据和地形标签。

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

图中用 Baetens 参与者 Subj11 的上楼条件生成动作，八项个人特征来自另一次上楼记录。虚线表示求解前的姿态参考，实线表示全身求解结果。右脚前掌接触第一级台阶时，右膝屈曲角从参考的 57.5° 调整到 70.2°。

1. 输入[地形](docs/01_terrain.md)、[人体](docs/02_human_model.md)和[运动偏好](docs/03_motion_preference.md)。步速用 m/s，步频用步/min，基础步长为 `60 × 步速 / 步频`。规划器将足印布置在可落脚表面。
2. 求解器将步态先验对齐触地时刻，在接触和关节约束下优化全身姿态。每 2 ms 检查足地接触和净空，通过后将姿态、足底目标和时间写入 [NPZ](docs/06_trajectory_generation_and_cache_protocol.md)。
3. 调整[传感器安装](docs/04_sensor_configuration.md)、墙、围栏、材质或灯光时复用轨迹。各路按自身时钟采样，坐标系、单位与地形标签见 [HDF5 协议](docs/05_recording_data_protocol.md)。

| 默认通道 | 频率 | 输出 |
| --- | ---: | --- |
| 腰、右膝 RGB 与深度 | 30 Hz | 640 × 480 彩色图与光轴深度（米） |
| 腰、右膝 ToF | 50 Hz | 沿射线的距离（米） |
| 腰部、双侧大腿、小腿和足部 IMU | 100 Hz | 比力、角速度和姿态 |

默认录制 13 路。腰部 IMU 与腰部 RGB 共用光心和光学坐标轴，独立采样。

## 设置个人步态

所有配置的 `step_width_m` 均为左右后跟的横向间距。后端根据足长和足尖角换算足心位置。可直接使用各地形的共享步态，也可在[运动偏好](docs/03_motion_preference.md)中填写髋、膝、踝与骨盆的八项个人特征，逐项覆盖共享值。双支撑比例和速率上限可单独设置。

随包提供 [5 m 平地](src/TerraSense/examples/trajectories/level-ground.npz)和 [23.42 s 八段路线](src/TerraSense/examples/trajectories/example.npz)。70 条数据集示例保留原有轨迹，按清单显式回放。自动缓存仅复用当前方法生成且有效参数一致的轨迹。

## 与实测步态的比较

**八项个人特征让关节角误差降低了 28.6%。** 在 33 人的 108 个跨步上，使用共享曲线、相似条件下他人的特征和本人特征时，髋膝踝角平均 RMSE 分别为 8.93°、8.55° 和 6.37°。本人与共享曲线的平均差为 −2.56°（95% 置信区间 −2.99° 至 −2.12°）。这项比较从本人轨迹已通过验收的 115 个目标中，取三种设置均可评分的跨步。原始六轴误差随个人特征的变化方向因通道而异。

### 运动轨迹与时序

我们在 Baetens 和 Camargo 两个公开数据集上复核固定方法。33 人的 1,055 个目标跨步中，6 个未通过生成验收，4 个缺少完整事件窗，52 个缺少独立复测。下表汇总其余 **993 个跨步**，按人等权。两列都与目标实测记录比较。步长、后跟间距、步频和足尖角取自目标跨步，个人特征来自同人同工况的另一条记录。真人复测另用独立记录。

| 物理量 | 生成轨迹 | 真人复测 |
| --- | ---: | ---: |
| 双侧髋膝踝角平均 RMSE | 6.33° | 3.74° |
| 髋、膝、踝波形相关系数 *r* | 0.965 / 0.960 / 0.840 | 0.982 / 0.978 / 0.946 |
| 骨盆位移 RMSE | 47.72 mm | 41.27 mm |
| 后跟轨迹 RMSE | 65.21 mm | 51.07 mm |
| 同周期对侧触地 MAE | 22.05 ms | 21.23 ms |
| 同周期离地 MAE | 25.72 ms | 19.73 ms |
| 同周期双支撑时长 MAE | 23.22 ms | 18.99 ms |

原时钟下，触地时间平均绝对误差（MAE）为 16.91 ms，真人复测为 54.34 ms。生成器已知目标步频，因此表中先将两种跨步的时长缩放到目标周期，再比较周期内的事件。对侧触地误差接近复测，离地和双支撑时长误差较大。

![一个平地跨步内的左侧髋膝踝、骨盆、后跟与前足轨迹](media/joint-angles.png)

Baetens 常速平地跨步。黑线为实测，绿线为真人复测，橙线为生成。后跟和前足高度均以首次触地时的后跟高度为零点。

### 足部 IMU 原始六轴

用同次动捕的足部运动和生成轨迹分别驱动虚拟 IMU，均与目标跨步的实测 IMU 比较。安装位置、轴向和时延在独立记录中标定。Baetens 使用整条记录，Camargo 因部分记录开头的站立信号异常，事后改用同一标定记录中最长的连续行走段。保留原始带宽和采样时钟，逐轴计算后取平均。

| 物理量 | 同次动捕驱动 | 生成轨迹驱动 | 真人复测 |
| --- | ---: | ---: | ---: |
| 加速度 RMSE（m/s²） | 5.022 | 7.387 | 6.971 |
| 加速度波形 *r* | 0.694 | 0.339 | 0.436 |
| 角速度 RMSE（rad/s） | 0.795 | 1.320 | 1.325 |
| 角速度波形 *r* | 0.783 | 0.511 | 0.627 |

生成角速度的平均 RMSE 接近真人复测，波形相关性较低。保留两库整条记录标定时，生成加速度和角速度 RMSE 分别为 7.62 m/s² 和 1.37 rad/s，真人复测分别为 6.96 m/s² 和 1.33 rad/s。

## 预览

主窗显示路线与人体。副窗的左右按钮分别切换大腿、小腿、足部和关闭，腰部按钮独立开关。

![主视窗](docs/images/workbench-scene.png)
![传感器副视窗](docs/images/workbench-sensors.png)

[软件引用](CITATION.cff) · [版本记录](CHANGELOG.md) · [MIT 许可](LICENSE) · [第三方来源](THIRD_PARTY_NOTICES.md)
