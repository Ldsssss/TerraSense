# 03 运动偏好 · Motion preferences

## 如何填写

在工作台选择「行走」和路段。步长、步宽、步频和足尖外展角控制落脚。展开「个人步态与双支撑」可按通用、同类地形或本路段填写个体值。「全路线速率上限」适用于整段运动。灰字表示继承值，清空可恢复继承。也可在 `motion.jsonc` 中编辑同样的字段。

最少提供 `method_id` 和 `parameters`。只填写已知参数，省略的步态特征使用相应地形的共享步态先验。直接给定的值逐项覆盖默认值。生成时读取参数和共享资源。人体尺寸、中性站姿和关节活动范围见 [02 人体模型](02_human_model.md)。

### JSON

全局参数的缺省值见[默认配置](../src/TerraSense/motion/configs/workbench_walk.json)。步数按路线规划，姿态求解使用 80 Hz 网格和接触时刻。

```json
{
  "method_id": "recorded_course_pose",
  "parameters": {
    "speed_mps": 0.85,
    "cadence_spm": 100.0,
    "step_width_m": 0.2,
    "swing_clearance_m": 0.045,
    "toe_out_deg": 8.0,
    "heel_lift_deg": 12.0
  },
  "segment_motion": {
    "defaults": {
      "step_length_m": 0.5,
      "cadence_spm": 100.0,
      "step_width_m": 0.16,
      "toe_out_deg": 0.0
    },
    "terrains": {
      "SA": {
        "step_length_m": 0.32,
        "cadence_spm": 90.0
      }
    },
    "segments": {
      "3": {
        "step_width_m": 0.18,
        "toe_out_deg": -1.0
      }
    }
  },
  "individual": {
    "defaults": {
      "double_support_of_next_step": 0.2
    },
    "terrains": {
      "LG": {
        "hip_mean": 12.0,
        "hip_range": 43.0,
        "ankle_mean": 6.0,
        "knee_peak_phase": 0.72,
        "knee_touchdown": 9.0,
        "knee_liftoff": 38.0,
        "stance_knee_angle": 5.0,
        "pelvis_pitch": 2.0
      }
    },
    "segments": {
      "3": {
        "pelvis_pitch": 4.0
      }
    }
  },
  "rate_limits": {
    "translation_x_m_s": 2.21,
    "knee_flexion_rate_deg_s": 620.0
  }
}
```

## 设置与覆盖顺序

`parameters` 提供全局值。`segment_motion` 接受 `step_length_m`、`cadence_spm`、`step_width_m` 和 `toe_out_deg`。`individual` 接受下表中的双支撑比例和八项个人特征。两组均按 `defaults`、`terrains`、`segments` 依次覆盖同名字段。地形代码为 LG 平地、RA 上坡、RD 下坡、SA 上楼和 SD 下楼。段号与路线中的整数 `segment_id` 对应，写成十进制字符串。缺席段号会提示并跳过。

基础水平步长等于 `60 × speed_mps / cadence_spm`。分段设置步长和步频后，预测速度等于步长乘步频再除以 60。楼梯逐级落脚，踏面间距、跨距与过渡段会改变实际步长和触地时刻。所有配置的步宽均以**后跟**为准。双足镜像外展时，内部足心宽等于后跟宽加足长乘外展角正弦。直接填写后跟间距即可。

| `parameters` | 单位 | 输入范围 | 含义 |
|---|---|---|---|
| `speed_mps` | m/s | 0.20–2.33 | 基础速度 |
| `cadence_spm` | 步/min | 51–160 | 触地步频 |
| `step_width_m` | m | −0.035–0.45 | 左减右的后跟横向间距，负值表示交叉落脚 |
| `toe_out_deg` | ° | −35–35 | 足尖外展 |
| `swing_clearance_m` | m | 0.01–0.20 | 平地及连续坡面摆足净空偏好 |
| `heel_lift_deg` | ° | 0–40 | 离地提跟幅度 |

分段步长、步频为正，运动字段均取有限数。髋活动幅度非负。角度以度表示，正方向为屈髋、屈膝和踝背屈。两侧各以本侧触地为周期起点，计算后左右等权。骨盆取旋转平均后按内禀 YXZ 分解的第一项。峰值相位和双支撑比例取 [0, 1)，例如 20% 填 `0.20`。双支撑缺省为 `0.20`，给定零时按同一时刻换脚。

## 实测参考 · Measured reference

下表来自 Baetens 和 Camargo 的 8 人、743 个跨步，收步另列在原始分析中。每人总权重相同，跨步在个人内等权。各工况合并的 P5 至 P95 为探索性参考，极值保留在末列。选择相似地形和速度下的同一组设置有助于保持各项步态特征之间的关系。所有输入仍按实际值进入求解。

| 字段 | 物理量 · Quantity | 中位数 | P5 – P95 | 最小 – 最大 |
|---|---|---:|---:|---:|
| `step_length_m` | 两脚相邻落点的水平前进距离 · Horizontal step length | 0.645 | 0.348 – 0.766 | 0.323 – 0.899 |
| `step_width_m` | 有向后跟横向间距 · Signed heel spacing | 0.109 | 0.025 – 0.184 | -0.034 – 0.326 |
| `cadence_spm` | 每分钟触地次数 · Contacts per minute | 91.95 | 65.22 – 117.65 | 51.72 – 137.93 |
| `toe_out_deg` | 左右镜像，向外为正 · Toe-out, positive outward | 3.85 | -7.05 – 18.25 | -13.41 – 31.25 |
| `double_support_of_next_step` | 对侧触地至本侧离地占下一步的时长比 · Double support / next step time | 0.195 | 0.048 – 0.323 | 0.000 – 0.553 |
| `hip_mean` | 跨步平均髋屈曲角 · Mean hip flexion | 12.96 | 0.16 – 31.57 | -3.29 – 37.92 |
| `hip_range` | 髋屈曲最大值减最小值 · Hip excursion | 45.56 | 26.62 – 70.90 | 9.79 – 88.36 |
| `ankle_mean` | 跨步平均踝背屈角 · Mean ankle dorsiflexion | 8.47 | -4.75 – 20.41 | -9.13 – 30.29 |
| `knee_peak_phase` | 最大屈膝的跨步相位 · Phase of peak knee flexion | 0.718 | 0.631 – 0.812 | 0.594 – 0.859 |
| `knee_touchdown` | 触地瞬间膝屈曲角 · Knee flexion at contact | 24.31 | -2.06 – 62.43 | -5.84 – 66.81 |
| `knee_liftoff` | 离地瞬间膝屈曲角 · Knee flexion at toe-off | 38.76 | 15.80 – 96.34 | -2.67 – 110.02 |
| `stance_knee_angle` | 跨步 24% 至 46% 的最小膝角 · Minimum knee flexion at 24–46% of stride | 9.46 | -3.90 – 40.23 | -6.32 – 62.28 |
| `pelvis_pitch` | 骨盆平均俯仰角 · Mean pelvic pitch | -0.44 | -6.63 – 8.62 | -11.32 – 14.23 |

## 速率上限 · Rate limits

`rate_limits` 是全路线共用的可选对象。留空即可使用下表默认值。调整时只需提供所需轴的正数，例如快走时在工作台修改「骨盆平移 X」，或写入 `"translation_x_m_s": 2.21`。该值限制峰速，行进节律由步长和步频给定。两腿共用同一组关节上限。

| 字段 | 轴或关节 | 默认上限 |
|---|---|---:|
| `hip_external_rate_deg_s` | 髋外旋 | 320 °/s |
| `hip_abduction_rate_deg_s` | 髋外展 | 320 °/s |
| `hip_flexion_rate_deg_s` | 髋屈曲 | 480 °/s |
| `knee_flexion_rate_deg_s` | 膝屈曲 | 580 °/s |
| `ankle_dorsiflexion_rate_deg_s` | 踝背屈 | 460 °/s |
| `ankle_inversion_rate_deg_s` | 足内翻 | 320 °/s |
| `translation_x_m_s`, `translation_y_m_s`, `translation_z_m_s` | 骨盆世界坐标 XYZ 平移 | 1.65, 0.55, 1.10 m/s |
| `rotation_x_rad_s`, `rotation_y_rad_s`, `rotation_z_rad_s` | 骨盆局部 XYZ 旋转 | 2.20, 2.20, 1.65 rad/s |

如有独立测量，可先在同人同工况的另一条记录上统计各轴相邻帧变化量的绝对峰值，角度先展开，骨盆旋转取局部相对旋转向量，各量除以实际时间间隔。可取默认上限与独立实测峰值中的较大者。只填写速度、步频和个人偏好时也可使用默认速率上限。

## English

The [JSON example](#json) uses the same keys as the workbench and SDK. The only required sections are `method_id` and `parameters`. Omitted personal features inherit the terrain prior. In both `segment_motion` and `individual`, each field follows the order defaults, terrain code, then segment ID. IDs are integer strings. The codes LG, RA, RD, SA and SD denote level ground, ramp ascent and descent, then stair ascent and descent. Clear an optional workbench field to inherit its value.

Enter heel spacing in metres for every route. The planner accounts for toe-out and foot length once. The default horizontal step length is 60 times speed divided by cadence. Stairs follow the treads. Enter angles in degrees, knee peak phase as a fraction of one stride, and double support as a fraction of the next step time, both in [0, 1). Zero indicates simultaneous support transfer. Double support defaults to 0.20. The measured ranges above are exploratory, with equal participant weights across 743 strides from eight participants.

Use the optional `rate_limits` object for positive route-wide bounds. The table gives bilateral joint speeds in degrees per second, world-frame pelvic velocities in m/s and local pelvic angular velocities in rad/s. Each omitted component keeps its default. The solver uses an 80 Hz grid supplemented by contact events. See [sensor clocks](04_sensor_configuration.md) and [trajectory reuse](06_trajectory_generation_and_cache_protocol.md).
