# 06 轨迹生成与复用协议 · Trajectory generation and reuse

## 从输入到轨迹

1. 读取[路线几何](01_terrain.md)、[人体与站姿](02_human_model.md)和[运动偏好](03_motion_preference.md)。后跟间距按足长与足尖角换算为足心横向位置。生成左右交替的落点、支撑面与触地时刻，楼梯按踏级规划。每一步按双支撑比例确定离地时刻，允许零时长换脚。
2. 按地形读取共享相位曲线。髋平均角与活动幅度、踝平均角、屈膝峰相位、三个膝角和骨盆俯仰用于调整相应曲线。缺省项继承地形先验。过渡处按足步相位混合相邻路段。
3. 由支撑足和下肢几何重建骨盆参考。平滑前进速度，校正侧向中心和支撑高度。对全身姿态联合求解，约束关节活动范围、速度、支撑支点和鞋底净空，惩罚足跟与前足的加速度。姿态网格为 80 Hz，接触时刻另行插入。
4. 按 2 ms 网格核对几何与实际触地、离地时序，并核对角度与速率。首次检查失败后可重建初值、细化支撑并追加迭代。两次使用相同的输入与验收阈值。通过后才发布可自动复用的 NPZ。

## 输入条件

工作台、SDK 和命令行按生效值查找轨迹。

| 条件 | 匹配内容 |
|---|---|
| 路线 | 世界原点、有序段号、地形、间距、长度、宽度、坡度、踏级和平台尺寸 |
| 人体 | 骨盆参考点、体段几何、关节限位、上身参数及中性站姿 |
| 运动 | 方法、步长、步频、后跟步宽、外展角、摆足与接触偏好、逐段解析的个人特征及双支撑、各轴速率上限 |
| 环境 | 求解器版本及 MuJoCo、NumPy、SciPy、OSQP 版本 |

传感器、灯光、材质、墙、围栏、渲染、可选环境地面和末端观测平地可单独调整，录制按当前场景重新采样。行走终点仍为用户路线末段出口。

## NPZ 与运行

`time_s[N]` 为秒，`qpos[N,nq]` 为 MuJoCo 广义位置。轨迹包含分段索引、足部目标、接触状态和足步事件。`source_configs` 保存地形、人体、行走和传感器配置，`motion_conditions` 记录生成条件，`trajectory_id` 供录制引用。

`solve` 和 `record` 对每组缺少匹配轨迹的条件求解一次。`render` 和 `render-frame` 读取已有轨迹。运行库默认位于 `.terrasense/trajectories/`，可通过 `TERRASENSE_TRAJECTORY_DIR` 指定。[通用轨迹](../src/TerraSense/examples/trajectories)参与自动匹配。

[70 条数据集示例](../src/TerraSense/examples/datasets/README.md)由配套清单显式指定。`replay_conditions` 用于核对所选示例的回放配置，`generation_provenance` 标明原始生成来源。回放保留原始姿态、时间和足部数组。更改运动条件后可通过 `solve` 或 `record` 生成新轨迹。[调用接口](07_sdk_cli.md)

## English

TerraSense resolves the ordered route, human dimensions, standing pose, joint ranges and effective gait preferences. It converts heel spacing to sole centres once, plans contacts, adjusts the terrain prior and solves for the full body. A contact-aware optimization tracks the pose, smooths heel and forefoot accelerations, and enforces joint and velocity limits. Geometry and actual contacts are checked every 2 ms. Refinement preserves the same inputs and acceptance thresholds.

The solver uses an 80 Hz grid plus contact events and plans steps from the route. A self-contained NPZ stores time, poses, segment indices, foot targets, contact events, four source configurations, generation conditions and a trajectory ID.

`solve` and `record` generate missing trajectories. `render` and `render-frame` read existing trajectories. Set `TERRASENSE_TRAJECTORY_DIR` to choose the local library. The two reference routes participate in automatic lookup. The dataset manifests explicitly select 70 examples by their `replay_conditions`. The original clocks, poses and foot arrays are preserved with their generation provenance.
