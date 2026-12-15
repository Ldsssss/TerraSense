# 07 工作台、SDK 与命令行 · Workbench, SDK and CLI

## 接口与产物

一条任务（episode）由地形、人体、运动偏好和传感器四份配置组成。工作台、SDK 和命令行共用 `recorded_course_pose`、轨迹匹配和录制后端。每条成功任务产生一个 HDF5。[安装与运行环境](../README.md) · [轨迹匹配](06_trajectory_generation_and_cache_protocol.md) · [HDF5 协议](05_recording_data_protocol.md)

| 操作 | 工作台 | 短命令 | Python SDK |
| --- | --- | --- | --- |
| 编辑四份配置 | 侧栏编辑场景，底部三个面板编辑人体、行走及传感器 | `new`、`terrain`、`human`、`motion`、`sensors`、`edit` | `load_preview_config`、`read_human_config` 等读取器 |
| 生成或复用 NPZ | 生成行走、载入 NPZ | `solve` | `generate_trajectory`、`generate_trajectories` |
| 录制整段 | 主预览下的「录制数据」，勾选通道后开始 | `record` 允许求解，`render` 使用匹配的已有轨迹 | `record_episodes`，由 `allow_solve` 控制 |
| 录制单帧 | 主预览时间轴可定位回放画面 | `render-frame MS` | `record_episodes(..., frame_ms=MS, allow_solve=False)` |
| 回放与读回 | 主视窗回放场景，副视窗显示传感器 | `run` 启动工作台 | `load_trajectory`、`validate_episode_hdf5` |

### 设置运动偏好

执行 `terrasense new` 创建任务。在 `motion.jsonc` 中保留 `method_id` 和 `parameters`，按需要编辑下列两个可选对象。示例同时指定平地膝角、全程双支撑和两条速率上限。每个 `step_width_m` 都填后跟宽度。

```json
{
  "individual": {
    "defaults": {"double_support_of_next_step": 0.20},
    "terrains": {"LG": {"knee_touchdown": 8.0, "knee_peak_phase": 0.72}}
  },
  "rate_limits": {"translation_x_m_s": 2.21, "knee_flexion_rate_deg_s": 620.0}
}
```

运行 `terrasense solve recording.jsonc`。随后 `terrasense render-frame 1001 recording.jsonc` 从已有轨迹读取一帧。工作台在「个人步态与双支撑」按路段编辑，在「全路线速率上限」分轴编辑。清空单项恢复继承。完整输入和物理单位见 [03 运动偏好](03_motion_preference.md)。

### 输出与进度

工作台、CLI 和 SDK 默认写入工程根目录的 `output/<批次>/<任务ID>/episode.h5`。独立安装的 wheel 使用任务根目录（`TERRASENSE_WORKSPACE`，默认当前目录）。显式传入输出目录时，录制器新建该目录并直接在其中按任务 ID 分组。工作台将四份配置快照和 `recording.json` 保存在批次目录。

工作台在主预览下方显示进度，CLI 将进度条写入标准错误，结果路径写入标准输出。轨迹求解和录制分阶段估时，复用 NPZ 时直接进入录制。SDK 的 `progress_callback(event)` 和工作台的 `GET /api/recording` 共用以下字段。

| 字段 | 含义 |
| --- | --- |
| `episode_id`、`completed`、`total` | 当前任务 ID、批内成功数、总任务数。 |
| `phase` | `prepare` 准备、`solve` 求解、`refine` 接触调整、`record` 录制、`finalize` 写入、`complete` 已保存、`fail` 失败。 |
| `progress` | 阶段进度，范围 0–1。录制进度在文件保存后达到 1。 |
| `elapsed_s`、`remaining_s` | 本阶段已用秒数、预计剩余秒数。估算初值为 `null`。 |
| `directory`、`path` | 批次目录和目标 HDF5 的绝对路径。 |

### 从终端完成录制

```bash
terrasense new
terrasense terrain
terrasense sensors
terrasense record
```

`new` 补齐四份带行内说明的 JSONC 和 `recording.jsonc`。配置快捷命令先创建缺少的模板，再用 `EDITOR` 或 `VISUAL` 打开文件。非交互调用会打印文件位置。支持标准 JSON。编辑 JSONC 时保留字段注释，HDF5 中保存标准 JSON。

| 命令参数（省略开头的 `terrasense`） | 行为 |
| --- | --- |
| `new [类型 [文件]]` | 创建模板。类型可选 `terrain`、`human`、`motion`、`sensors`、`manifest`。 |
| `edit 文件` | 打开已有文件。四个配置快捷命令也接受文件名，单条任务会更新对应引用。 |
| `check 地形文件 [--terrain 类型] [--material 材质]` | 无窗口检查场景，输出 JSON。地形类型覆盖用于单段路线。 |
| `run --config 地形文件 [--trajectory NPZ] [--port 端口] [--no-browser]` | 直接打开地形，可指定轨迹、服务端口和浏览器行为。 |
| `examples` | 列出随包数据集的名称、任务数及清单路径。 |
| `run [清单 [任务ID]]` | 打开工作台。首次启动优先载入当前任务，空目录载入平地示例。给定多条清单时可指定任务 ID，默认第一条。 |
| `solve [清单]` | 输出每条任务的 ID 和匹配或新生成的 NPZ 路径。 |
| `render [清单 [输出目录]]` | 复用轨迹录制整程。 |
| `render-frame 毫秒 [清单 [输出目录]]` | 复用轨迹，每条任务只写单帧 HDF5。 |
| `record [清单 [输出目录]]` | 复用或求解轨迹，再渲染、录制整程。 |

```bash
terrasense solve
terrasense render
terrasense render-frame 1001
terrasense render recording.jsonc selected --only waist.rgb,imu.waist
terrasense render-frame 1001 gait120-stable stable-frames
```

默认清单为 `recording.jsonc`，也可传入 `examples` 列出的数据集名。三种录制命令默认写入 13 路，`--only` 接受逗号分隔的流名或组名，HDF5 仅保存所选组。

| 组名 | 包含的流 |
| --- | --- |
| `waist` | `waist.rgb`、`waist.depth`、`waist.tof`、`imu.waist` |
| `knee` | `knee.rgb`、`knee.depth`、`knee.tof` |
| `imu` | `imu.waist`、`imu.left_thigh`、`imu.left_shank`、`imu.left_foot` 及对应的三个 `imu.right_` 安装位 |
| `rgb`、`depth`、`tof` | 腰部和右膝对应模态 |

单帧时间匹配最近物理步，等距时选较早步，超出时长时取最近端点。HDF5 header 分别保存请求时间、实际时间和物理步序号。例如 2 ms 步长下，请求 1001 ms 命中 1000 ms。

### 任务清单与 Python

示例清单 `recording.jsonc` 与四份配置存放在同一目录。四个配置路径及可选的 `trajectory` 路径均相对于清单所在目录。`id` 在清单内唯一。批内运动条件相同的任务共用一次求解，每条任务仍按各自的场景与传感器录制。

```json
{
  "episodes": [
    {
      "id": "walk",
      "terrain": "terrain.jsonc",
      "human": "human.jsonc",
      "motion_preference": "motion.jsonc",
      "sensors": "sensors.jsonc"
    }
  ]
}
```

Python 脚本在任务目录启动，主入口负责创建求解与渲染子进程。

```python
from pathlib import Path
from TerraSense.sdk import record_episodes, validate_episode_hdf5

if __name__ == "__main__":
    output = Path("sdk-recording")
    code = record_episodes(
        Path("recording.jsonc"), output,
        only=["waist.rgb", "imu.waist"],
        solve_workers=1, render_workers=1,
        progress_callback=print,
    )
    if code == 0:
        print(validate_episode_hdf5(output / "walk" / "episode.h5"))
    raise SystemExit(code)
```

只取轨迹可使用 `generate_trajectory(EpisodeJob(id, terrain, human, motion_preference, sensors))`，路径用 `Path`。多条任务交给 `generate_trajectories(jobs)`，返回按任务 ID 索引的成功路径和错误。读取场景与观测可使用 `build_centroidal_scene`、`sensor_scene_option`、`read_tof_hit`、`render_sensor_depth` 和 `render_sensor_chart`。[SDK 导出](../src/TerraSense/sdk.py)

多个 episode 可通过 `solve_workers`、`render_workers` 分别设置进程数。命令行示例如下。

```bash
terrasense record recording.jsonc batch --solve-workers 2 --render-workers 2
```

`run.json` 记录批次结果。成功任务含 `episode.h5` 和 `episode.json`，失败任务的临时目录保留 `failure.json`。退出码 0 表示全批次成功。Linux 无显示器录制默认使用 EGL，已显式设置的 `MUJOCO_GL` 优先。

### 工作台后端

主窗显示场景。副窗可收起、浮动或固定，显示腰膝 RGB-D、ToF 和 IMU。左右按钮独立循环切换大腿、小腿、足部和关闭，初始显示双侧大腿。腰部按钮单独叠加或隐藏腰部曲线。录制范围由录制面板选择，默认包含腰部 IMU。后端按录制开始时的四份配置生成 HDF5 并返回文件路径。

| HTTP | 用途 |
| --- | --- |
| `GET /api/state` | 当前配置、轨迹、可编辑字段和修订号。 |
| `GET /api/sensors/rgb?rig=waist&mode=depth` | 当前相机 RGB 或深度的显示图像。 |
| `GET /api/sensors/tof`、`GET /api/sensors/imu` | 测距和七路 IMU 数值序列。 |
| `GET /api/sensors/chart?kind=imu&left=shank&right=foot&waist=1` | IMU 左右独立选 `thigh`、`shank`、`foot`、`off`，腰部用 `1` 或 `0`。ToF 按 `rig` 切换。 |
| `POST /api/recording` | 传入当前 `workbench_revision` 作为 `revision` 及可选 `only` 数组，提交一次整段录制。 |
| `GET /api/recording` | 录制状态、可选通道、[进度与路径](#输出与进度)及错误信息。 |

## English

TerraSense runs one fitted-prior course-pose solver (`recorded_course_pose`). The workbench, CLI and SDK share the same motion conditions, solver and recorder. Each episode references terrain, a human model, motion preferences and sensor settings. An optional `trajectory` names a saved NPZ. All input paths resolve from the manifest directory.

Run `terrasense new` in a task directory. Edit the four annotated JSONC files with `terrain`, `human`, `motion` and `sensors`, then run `terrasense record` to solve or reuse the trajectory and record all 13 streams. For separate stages, run `solve` followed by `render`. Use `render-frame 1001` for one HDF5 frame at the nearest physics tick. An exact tie selects the earlier tick. The header stores requested and actual times. All three recording commands accept `--only`, for example `--only waist.rgb,imu.waist`.

Use `terrasense check terrain.jsonc` for a headless scene check. Set `--solve-workers` and `--render-workers` on `terrasense record` to control batch concurrency.

Run `terrasense examples` to list the three dataset manifests. Use a dataset name in place of the manifest path. For example, `terrasense run gait120-stable terrain_S081_flat` opens one original trajectory with its associated inputs.

Recordings default to `output/<batch>/<id>/episode.h5` under the project root. A standalone wheel uses the task root (`TERRASENSE_WORKSPACE` or the current directory). An explicit output directory replaces the batch directory. The workbench saves the input snapshot alongside `recording.json`.

The workbench and CLI estimate remaining time separately for solving and recording. The CLI writes progress to stderr and result paths to stdout. The SDK callback `progress_callback(event)` and `GET /api/recording` report `episode_id`, successful count `completed`, batch size `total`, `phase`, stage `progress` (0–1), `elapsed_s`, `remaining_s` (initially `null`), batch `directory` and target `path`. Recording reaches 100% when the episode is saved.

The workbench records the selected streams independently of the visible plots. Left and right cycle through thigh, shank, foot and off. Waist toggles the optical-frame IMU overlay. The `waist` selector includes all four waist streams. The `imu` selector includes all seven IMUs. The SDK provides batch and single-frame recording, trajectory generation and HDF5 validation. Each successful episode contains `episode.h5` and `episode.json`. Batch status and per-episode failures are written alongside the output. [Data format](05_recording_data_protocol.md) · [Motion reuse](06_trajectory_generation_and_cache_protocol.md)
