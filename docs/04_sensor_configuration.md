# 04 Sensor Configuration

## 传感器配置

腰部和右膝各配一台 RGB-D 相机和一个单点 ToF。七路 IMU 分布在腰部与左右大腿、小腿、足部。[配置文件](../src/TerraSense/sensors/configs/default.json)包含三个必填字段，分别为整数版本 `schema_version: 1`、非空显示名 `label` 和 `sensors`。用 `terrasense sensors` 创建 JSONC 模板。

| 配置路径（相对 `sensors`） | 含义与单位 |
| --- | --- |
| `waist.anchor_body`、`knee.anchor_body` | 腰部固定在 `upper_body`，右膝固定在 `right_shank`。 |
| 每组的 `aim_distance_m`、`aim_lateral_m` | 初始目标从人体中线沿路线前进 0.1–5 m，横向左正右负，范围 ±1 m。随仓腰部前向 1.5 m、横向 0 m。 |
| 每组的 `rgb`、`tof` | 两个设备各自保存 `position_m`、`euler_deg`、`aim_mode` 和 `frequency_hz`。 |
| `rgb.resolution_px` | 两台相机各使用 `[640,480]`，顺序为宽、高。RGB 与光轴 Z 深度共用相机、外参和采样时钟。 |
| `imus.right_thigh`、`right_shank`、`right_foot` | 三个右侧安装点各有位置、姿态、频率和 `channels`。左侧通过矢状面镜像获得。 |
| `imus.waist` | 与腰部 RGB 相机共用光心和实际光学坐标轴（X 右、Y 下、Z 前）。独立配置 `frequency_hz`（默认 100 Hz）和 `channels`。省略本项时使用默认值。 |
| 每个 IMU 的 `channels` | `accelerometer`、`gyroscope`、`euler` 为副窗曲线开关，至少启用一项。每个选中录制的 IMU 均保存全部九列物理量。 |

`position_m` 为安装刚体局部坐标中的三轴位移，各轴范围 ±1 m。`euler_deg` 为固定轴 XYZ 的 roll、pitch、yaw，旋转矩阵为 Rz·Ry·Rx，各轴范围 ±180°。`frequency_hz` 为 1–500 Hz 的整数。默认 RGB/深度、ToF、IMU 的频率分别为 30、50、100 Hz。

`distance` 模式在初始人体姿态下按路线目标点的地形高度确定安装方向。`angle` 模式使用该设备的局部欧拉角。回放和录制中两种模式均随安装刚体运动。两种模式下腰部 IMU 都跟随 RGB 的实际朝向。腰部光学观测和测距均排除人体几何。

## Sensor configuration

Each of the waist and right knee rigs carries an RGB-D camera and a single-ray ToF. Seven IMUs cover the waist and both thighs, shanks and feet. The [sensor file](../src/TerraSense/sensors/configs/default.json) requires the integer `schema_version: 1`, a nonempty display `label` and `sensors`. Use `terrasense sensors` for a JSONC template.

| Path under `sensors` | Definition |
| --- | --- |
| `waist.anchor_body`, `knee.anchor_body` | The fixed mounts are `upper_body` and `right_shank` respectively. |
| Per-rig `aim_distance_m`, `aim_lateral_m` | Initial target offsets from the body midline. Forward distance is 0.1–5 m along the route. Lateral offset is positive to the left, within ±1 m. The shipped waist target is 1.5 m forward on the midline. |
| Per-rig `rgb`, `tof` | Each device has its own `position_m`, `euler_deg`, `aim_mode` and integer `frequency_hz` (1–500 Hz). |
| `rgb.resolution_px` | Both cameras use `[640,480]` in width, height order. RGB and optical-axis Z depth share the same camera pose and clock. |
| `imus.right_thigh`, `right_shank`, `right_foot` | Each right-side mount specifies pose, rate and display channels. Sagittal mirroring gives the three left-side mounts. |
| `imus.waist` | The waist IMU shares the RGB optical center and axes (X right, Y down, Z forward) in both aim modes. Its `frequency_hz` (default 100) and `channels` are independent. An omitted entry takes the defaults. |
| IMU `channels` | At least one of `accelerometer`, `gyroscope`, `euler` is enabled for plotting. Each recorded IMU contains all nine measurement columns. |

Mount positions use local body coordinates in meters (±1 m per axis). Fixed-axis XYZ roll, pitch and yaw are in degrees (±180°), with matrix Rz·Ry·Rx. Default rates are 30 Hz for each RGB-D camera, 50 Hz for each ToF and 100 Hz for each IMU.

In `distance` mode the initial route target uses the terrain height at the requested forward and lateral offsets. In `angle` mode the device uses its configured local angles. Both modes subsequently follow their mounting body. Waist images and range measurements exclude human geometry. Sky, out-of-range and missing observations follow the recording convention. [01 Terrain](01_terrain.md) · [05 Recording](05_recording_data_protocol.md)
