# 05 Recording Data Protocol

## 录制结构

每个 HDF5 文件保存一次行走的整段记录或单帧。`header` 保存配置和标定，`data` 按模态和安装点保存观测及标签。样本数组用 gzip 级别 1 压缩，RGB 与深度按帧分块，其余数组按样本维分块。

### HDF5

```text
/header/episode_id
/header/dataset_name
/header/length_s
/header/streams
/header/imu_label_footprint
/header/configs/terrain_json
/header/configs/human_model_json
/header/configs/motion_preference_json
/header/configs/sensor_config_json
/header/trajectory_cache_id
/header/trajectory_reuse_mode

/header/calibration/camera_intrinsics_px
/header/calibration/rgb_fovy_deg
/header/calibration/physics_step_s

/data/rgb/waist/{frame_index,time_s,image,terrain_type,segment_id,
           position_world_m,rotation_world_from_optical_camera}
/data/depth/waist/{frame_index,time_s,z_m}
/data/tof/waist/{frame_index,time_s,distance_m,terrain_type,segment_id,
           position_world_m,direction_world}

/data/rgb/knee/{frame_index,time_s,image,terrain_type,segment_id,
           position_world_m,rotation_world_from_optical_camera}
/data/depth/knee/{frame_index,time_s,z_m}
/data/tof/knee/{frame_index,time_s,distance_m,terrain_type,segment_id,
           position_world_m,direction_world}

/data/imu/left_thigh/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/left_shank/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/left_foot/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/right_thigh/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/right_shank/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/right_foot/{frame_index,time_s,values,terrain_type,segment_id}
/data/imu/waist/{frame_index,time_s,values,terrain_type,segment_id}
```

`header/dataset_name` 固定为 `TerraSense`。`header/streams` 必填，各流名唯一且与实际数据组逐一对应。段号存为 `int64`。

### 全量、选录与单帧

`render` 按各传感器时钟录制整条轨迹。默认写两组 RGB、深度、ToF 和七路 IMU，共 13 路。`--only` 指定录制范围，HDF5 只建立所选模态和安装位的组。`header/streams` 是编码为 UTF-8 字符串的 JSON 数组，列出实际流名，如 `["knee.tof","imu.left_foot"]`。同安装位 RGB 和深度都选中时，深度标签沿用对应 RGB 样本。单独选择深度时，深度组直接保存中心像素的 `terrain_type` 和 `segment_id`。

`render-frame MS` 对每条 episode 写一个单帧 HDF5。按模型的 `physics_step_s` 将请求毫秒定位至最近物理步，正好等距时取前一步，越界时取首个或最后一个有效物理步。每个选中流各写一个样本，`frame_index=0`，`time_s` 对应所取物理步，`header/length_s` 保留整条轨迹时长。单帧头部另存 `requested_time_ms`、`frame_time_ms` 与零起点的 `physics_step_index`。IMU 采用自身采样率对应的邻近姿态计算导数。

### 轨迹缓存来源

| 字段 | 类型 | 定义 |
| --- | --- | --- |
| `header/trajectory_cache_id` | UTF-8 字符串 | 本 episode 使用的不可变轨迹缓存 ID。 |
| `header/trajectory_reuse_mode` | UTF-8 字符串 | 轨迹取得方式：`exact_reuse` 或 `cold_solve`。 |

四份配置 JSON 保存本 episode 实际生效的完整内容。材质或传感器变化时复用轨迹，按新配置生成观测。

### 时长、时间轴和采样

| 字段 | 类型 | 定义 |
| --- | --- | --- |
| `header/length_s` | `float64` 标量 | episode 仿真区间的总时长，单位秒，等于结束时刻减开始时刻。 |
| 各数据组的 `time_s` | `float64[N]` | 对应样本相对 episode 起点的时间，单位秒，严格递增。 |
| 各数据组的 `frame_index` | `uint64[N]` | 对应组内样本序号，从 0 连续递增。 |

RGB 与深度共用 `frame_index` 和 `time_s`。ToF 与各路 IMU 保留原始时间轴，跨模态按 `time_s` 对齐。默认 RGB-D 30 Hz、ToF 50 Hz、IMU 100 Hz。实际频率见 [04 传感器配置](04_sensor_configuration.md)。

### 模态数据定义

下表的光学和测距字段均位于相应安装位的组内。例如腰部 RGB 命中标签保存在 `/data/rgb/waist/terrain_type` 与 `/data/rgb/waist/segment_id`。

| 数据集 | 逻辑类型与形状 | 定义 |
| --- | --- | --- |
| `rgb/image` | `uint8[N,480,640,3]` | RGB 图像，HWC 排列，像素通道顺序 RGB，左上角为图像原点。 |
| `rgb/terrain_type` | UTF-8 字符串 `[N]` | 视觉中心点所处的地形类型。 |
| `rgb/segment_id` | `int64[N]` | 对应路线段的整数 `segment_id`。 |
| `rgb/position_world_m` | `float32[N,3]` | 相机光心在仿真世界坐标中的位置，单位米。 |
| `rgb/rotation_world_from_optical_camera` | `float32[N,3,3]` | 光学相机坐标向量变换到仿真世界坐标的旋转矩阵。 |
| `depth/z_m` | `float32[N,480,640]` | 与 `rgb/image` 同帧、同分辨率、逐像素对齐的深度图。每个值为相机光轴方向的 Z 深度，单位米；无效像素写为 IEEE `NaN`。 |
| `tof/distance_m` | `float32[N]` | 单点 ToF 沿测量射线的距离，单位米；无效读数写为 IEEE `NaN`。ToF 距离表示射线长度，与 RGB-D 的光轴 Z 深度含义不同。 |
| `tof/position_world_m` | `float32[N,3]` | ToF 射线起点在世界坐标中的位置，单位米。 |
| `tof/direction_world` | `float32[N,3]` | ToF 测量方向在世界坐标中的单位向量。 |
| `tof/terrain_type` | UTF-8 字符串 `[N]` | 射线首个有效命中对象的标签，取值见下文。 |
| `tof/segment_id` | `int64[N]` | 命中对象所属段 ID 或约定值 `-1`。 |
| `imu/<安装点>/values` | `float32[N,9]` | 该 IMU 的九通道数值，列顺序见下表。 |
| `imu/<安装点>/terrain_type` | UTF-8 字符串 `[N]` | IMU 所选足印所在路段的地形类型。 |
| `imu/<安装点>/segment_id` | `int64[N]` | 该 IMU 样本对应路线段的整数 ID。 |

深度与 RGB 按 `frame_index` 配对。无效深度、ToF 超量程或无回波均写为 IEEE `NaN`。

### IMU 通道顺序

`imu/<安装点>/values` 每行通道固定为：

| 列索引 | 通道 | 单位 | 含义 |
| --- | --- | --- | --- |
| 0–2 | `ax, ay, az` | `m/s²` | IMU 传感器坐标系下的比力，按 `Rᵀ(a_world − g_world)` 计算。 |
| 3–5 | `wx, wy, wz` | `rad/s` | IMU 传感器坐标系下的角速度。 |
| 6–8 | `roll, pitch, yaw` | `deg` | 相对仿真世界坐标的内旋 Z-Y-X 欧拉角，列顺序为 roll、pitch、yaw。先绕初始 Z 轴旋转 yaw，再绕随动 Y 轴旋转 pitch，最后绕随动 X 轴旋转 roll。 |

`/data/imu/waist` 与腰部 RGB 共享光心和光学坐标轴，按自身 `time_s` 采样。同一时刻，由腰部 IMU 欧拉角还原的旋转矩阵与 RGB 的 `rotation_world_from_optical_camera` 一致。七路 IMU 均按足印标注。缺测浮点值写为 IEEE `NaN`。

### 地形标签和坐标约定

RGB 使用中心像素的可见对象，ToF 使用量程内首个可见几何，depth 沿用同索引 RGB 的标签。道路、墙、围栏使用所属路段的地形代码和整数 ID，末端 3 m 平地使用 `LG` 和自身独立的 ID。环境地面使用 `ENV/-1`，其他可见物体使用 `OTHER/-1`，无命中或无效观测使用 `NONE/-1`。

IMU 由 `src/TerraSense/recording/footprint_labels.py` 的 `IMU_LABEL_FOOTPRINT` 选择前／后足印（`front` 默认，过渡归下一地形，`rear` 归上一地形），双支撑取前／后足当前位置，单支撑取摆动脚下一足印／当前支撑足，腾空取前脚预计落点／后脚最近足印，所用规则写入 `header/imu_label_footprint`。两列始终分别保存字符串和 int64。

| `terrain_code` | 英文全称 | 含义 |
| --- | --- | --- |
| `LG` | Level Ground | 平地 |
| `RA` | Ramp Ascent | 上坡 |
| `RD` | Ramp Descent | 下坡 |
| `SA` | Stair Ascent | 上楼梯 |
| `SD` | Stair Descent | 下楼梯 |

仿真世界坐标采用右手系：X 沿路线前进方向，Y 指向路线左侧，Z 竖直向上；长度单位为米。IMU 比力和角速度按传感器坐标系表达；姿态按内旋 Z-Y-X 约定表达，正方向遵循右手定则。对应旋转矩阵为：

```text
R_world_from_sensor = Rz(yaw) · Ry(pitch) · Rx(roll)
```

RGB 图像和深度图统一采用光学相机坐标系：`+X` 向图像右侧，`+Y` 向图像下方，`+Z` 沿光轴朝向场景。像素坐标 `u` 向右递增、`v` 向下递增；`depth/z_m` 是沿光学 `+Z` 轴的正向深度。`rotation_world_from_optical_camera` 将该光学相机坐标系中的向量变换到仿真世界坐标。相机内参以像素为单位，保存为 3×3 矩阵；相机视场角和物理步长保存在 episode 校准字段中。

MuJoCo 原生相机坐标采用 `+X` 向右、`+Y` 向上、`-Z` 朝向场景。将 MuJoCo 原生相机旋转矩阵转换为本协议的光学相机旋转矩阵时，右乘固定轴变换：

```text
R_world_from_optical_camera = R_world_from_mujoco_camera · diag(1, -1, -1)
```

相机位置不随坐标轴变换。ToF 起点和射线方向按仿真世界坐标表达。

## Recording structure

Each [HDF5 file](#hdf5) holds a full episode or a single frame. The header contains source configurations and calibration. The data groups hold observations and labels by modality and mount. Sample arrays use gzip level 1 with one-frame chunks for RGB and depth and sample-axis chunks for the remaining arrays.

`header/dataset_name` is `TerraSense`. The required `header/streams` lists each recorded stream exactly once. Segment IDs use `int64`.

### Full, selective and single-frame recording

`render` records the full episode on each sensor clock. The default includes 13 streams across both RGB-D/ToF rigs and seven IMUs. With `--only`, the file contains just the selected modality and mount groups. `header/streams` stores their names as a UTF-8 JSON array, for example `["knee.tof","imu.left_foot"]`. Paired depth shares the matching RGB sample's label. A depth-only mount stores its own center-pixel `terrain_type` and `segment_id`.

`render-frame MS` writes one single-frame HDF5 per episode. The nearest physical tick is selected using `physics_step_s`. Ties select the earlier tick and out-of-range requests select the first or last valid tick. Every selected stream contains one sample at that tick's `time_s` with `frame_index=0`. `header/length_s` retains the trajectory duration. The header also stores `requested_time_ms`, `frame_time_ms` and the zero-based `physics_step_index`. IMU derivatives use neighboring poses spaced by the mount's sampling period.

### Trajectory Cache Provenance

| Field | Type | Definition |
| --- | --- | --- |
| `header/trajectory_cache_id` | UTF-8 string | ID of the immutable trajectory cache used by this episode. |
| `header/trajectory_reuse_mode` | UTF-8 string | How the trajectory was obtained: `exact_reuse` or `cold_solve`. |

The four complete configuration JSON documents record the values actually used by this episode. Changes to materials or sensors reuse the trajectory and generate new observations.

### Duration, Time Axes, and Sampling

| Field | Type | Definition |
| --- | --- | --- |
| `header/length_s` | `float64` scalar | Total duration of the episode simulation interval, in seconds; equal to the end time minus the start time. |
| `time_s` in each data group | `float64[N]` | Sample time relative to the episode start, in seconds, strictly increasing. |
| `frame_index` in each data group | `uint64[N]` | Sample index within that group, starting at 0 and increasing consecutively. |

RGB and depth share `frame_index` and `time_s`. ToF and each IMU retain their original timestamps. Align streams by `time_s`. Default rates are 30 Hz for RGB-D, 50 Hz for ToF and 100 Hz for IMUs. The header stores the [sensor settings](04_sensor_configuration.md).

### Modality Data

The optical and range fields below are relative to each mounting group. For example, waist ToF hit labels are stored in `/data/tof/waist/terrain_type` and `/data/tof/waist/segment_id`.

| Dataset | Logical type and shape | Definition |
| --- | --- | --- |
| `rgb/image` | `uint8[N,480,640,3]` | RGB image in HWC layout and RGB channel order, with the origin at the top-left. |
| `rgb/terrain_type` | UTF-8 string `[N]` | Terrain type at the visual center point. |
| `rgb/segment_id` | `int64[N]` | Integer `segment_id` of the corresponding route segment. |
| `rgb/position_world_m` | `float32[N,3]` | Camera optical-center position in simulation world coordinates, in meters. |
| `rgb/rotation_world_from_optical_camera` | `float32[N,3,3]` | Rotation matrix that transforms vectors from optical-camera coordinates to simulation world coordinates. |
| `depth/z_m` | `float32[N,480,640]` | Per-pixel depth aligned with `rgb/image` at the same frame index and resolution. Values are positive Z-depth along the camera optical axis, in meters; invalid pixels are IEEE `NaN`. |
| `tof/distance_m` | `float32[N]` | Single-point ToF distance along the measurement ray, in meters. Invalid readings are IEEE `NaN`. This is ray length, unlike the optical-axis Z-depth in RGB-D. |
| `tof/position_world_m` | `float32[N,3]` | ToF ray origin in simulation world coordinates, in meters. |
| `tof/direction_world` | `float32[N,3]` | Unit vector for the ToF measurement direction in simulation world coordinates. |
| `tof/terrain_type` | UTF-8 string `[N]` | Label of the first valid range hit, as defined below. |
| `tof/segment_id` | `int64[N]` | Owning segment ID or the reserved value `-1`. |
| `imu/<mount>/values` | `float32[N,9]` | Nine values from the IMU, in the channel order below. |
| `imu/<mount>/terrain_type` | UTF-8 string `[N]` | Terrain type of the selected footprint. |
| `imu/<mount>/segment_id` | `int64[N]` | Integer route-segment ID associated with this IMU sample. |

Depth pairs with RGB by `frame_index`. Invalid depth, out-of-range ToF and missing returns use IEEE `NaN`.

### IMU Channel Order

Each row of `imu/<mount>/values` uses the following fixed channel order:

| Column index | Channel | Unit | Meaning |
| --- | --- | --- | --- |
| 0–2 | `ax, ay, az` | `m/s²` | Specific force in the IMU sensor frame, including gravity. |
| 3–5 | `wx, wy, wz` | `rad/s` | Angular velocity in the IMU sensor frame. |
| 6–8 | `roll, pitch, yaw` | degrees | Intrinsic Z-Y-X Euler angles relative to the simulation world frame, stored in roll, pitch, yaw order. Apply yaw about the initial Z-axis, then pitch about the moving Y-axis, then roll about the moving X-axis. |

`/data/imu/waist` samples at its own timestamps at the waist RGB optical center. At a common timestamp its Euler angles reconstruct the RGB `rotation_world_from_optical_camera` matrix. All seven IMUs use footprint labels. Missing floating-point values are IEEE `NaN`.

### Terrain Labels and Coordinate Conventions

RGB uses the center pixel's visible object, depth shares its RGB label, and ToF uses its first in-range hit. Roads, walls and fences carry their owning segment's terrain code and ID. The terminal platform carries LG and its own segment ID. The environment ground carries ENV/-1, other objects OTHER/-1, and missing or invalid hits NONE/-1.

`IMU_LABEL_FOOTPRINT` in `src/TerraSense/recording/footprint_labels.py` selects the front or rear footprint (front by default, assigning transitions to the upcoming terrain): during double support use the leading or trailing foot, during single support the upcoming swing-foot landing or current support foot, and during flight the leading foot’s expected landing or trailing foot’s last footprint. The header field `imu_label_footprint` records the selection.

| `terrain_code` | English name | Meaning |
| --- | --- | --- |
| `LG` | Level Ground | Flat ground |
| `RA` | Ramp Ascent | Uphill ramp |
| `RD` | Ramp Descent | Downhill ramp |
| `SA` | Stair Ascent | Stair ascent |
| `SD` | Stair Descent | Stair descent |

The simulation world uses a right-handed coordinate system: X points forward along the route, Y points to the route’s left, and Z points upward. Lengths are in meters. Specific force `Rᵀ(a_world − g_world)` and angular velocity use the sensor frame. Attitude uses intrinsic Z-Y-X rotation with the right-hand-rule positive direction. The corresponding rotation matrix is:

```text
R_world_from_sensor = Rz(yaw) · Ry(pitch) · Rx(roll)
```

RGB images and depth maps use the optical-camera frame: `+X` points to image right, `+Y` points down, and `+Z` points along the optical axis toward the scene. Pixel coordinates `u` increase to the right and `v` increase downward. `depth/z_m` is positive depth along optical `+Z`. `rotation_world_from_optical_camera` transforms vectors from this optical-camera frame to the simulation world. Camera intrinsics are saved as a 3 × 3 matrix in pixel units; camera field of view and physics time step are stored in the episode calibration fields.

MuJoCo native camera coordinates use `+X` to the right, `+Y` upward, and `-Z` toward the scene. Convert the native camera rotation matrix to the optical-camera rotation matrix by right-multiplying by the fixed axis transform:

```text
R_world_from_optical_camera = R_world_from_mujoco_camera · diag(1, -1, -1)
```

Camera position is unchanged by the axis transform. ToF origins and ray directions use simulation world coordinates.
