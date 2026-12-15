# 06 轨迹生成与复用协议 · Trajectory generation and reuse

## 输入条件

工作台、SDK 与 CLI 按下表的生效值匹配 NPZ。

| 输入 | 比较内容 |
| --- | --- |
| 路线 | 世界原点，有序路段的整数 ID、地形类型、间距、尺寸及坡度、楼梯参数。省略出口平台长度按路段默认值处理。 |
| 人体 | 骨盆参考点、身体几何、关节限位、上身参数及初始站姿。 |
| 运动偏好 | 方法、生效的全局参数（包括 `swing_clearance_m`、`heel_lift_deg`），以及各路段按 03 解析的步长、步频、步宽、足外展角、步态。求解采样率固定为 80 Hz，步数由路线规划。 |
| 求解环境 | 方法版本及 MuJoCo、NumPy、SciPy、OSQP 版本。 |

墙壁和围栏的增删及参数变化，路面和边界的材质，灯光、渲染、传感器、可选环境地面和末端观测平地都复用原轨迹。原行走终点保持在用户配置的末段出口。每次录制使用当前场景和传感器重新采样。

## NPZ 与运行

`time_s[N]` 为秒，`qpos[N,nq]` 为 MuJoCo 广义位置。轨迹包含分段索引、足部目标、接触状态和足步事件。`source_configs` 保存地形、人体、行走和传感器配置，`motion_conditions` 记录生成条件，`trajectory_id` 供录制引用。

`solve` 和 `record` 对每组缺少匹配轨迹的条件求解一次。`render` 和 `render-frame` 读取已有轨迹。运行库默认位于 `.terrasense/trajectories/`，可通过 `TERRASENSE_TRAJECTORY_DIR` 指定。[通用轨迹](../src/TerraSense/examples/trajectories)参与自动匹配。

[70 条数据集示例](../src/TerraSense/examples/datasets/README.md)由配套清单显式指定。`replay_conditions` 用于核对所选示例的回放配置，`generation_provenance` 标明原始生成来源。回放保留原始姿态、时间和足部数组。更改运动条件后可通过 `solve` 或 `record` 生成新轨迹。[调用接口](07_sdk_cli.md)

## English

The workbench, SDK and batch recorder compare normalized input fields directly. The decision uses the ordered support geometry and segment IDs, human geometry, joint limits and standing pose, effective global and per-segment motion settings, the method version and numerical runtime versions. Walls, fences, materials, lights, rendering, sensors, the environment plane and the observation-only end platform all reuse the same motion. Each episode renders and samples its own observations.

The solver uses an 80 Hz grid plus contact events and plans steps from the route. A self-contained NPZ stores time, poses, segment indices, foot targets, contact events, four source configurations, generation conditions and a trajectory ID.

`solve` and `record` generate missing trajectories. `render` and `render-frame` read existing trajectories. Set `TERRASENSE_TRAJECTORY_DIR` to choose the local library. The two reference routes participate in automatic lookup. The dataset manifests explicitly select 70 examples by their `replay_conditions`. The original clocks, poses and foot arrays are preserved with their generation provenance.
