# 02 Human Model

## 人体模型

基础模型采用 Rajagopal 2016 的人体比例，躯干含俯仰铰链。行走场景另外装配侧倾与旋转铰链。模型使用七连杆下肢、骨盆刚体和躯干刚体；左右下肢由同一套几何和关节参数按镜像规则生成。

### JSON

```json
{
  "label": "Rajagopal 2016 比例 · 含躯干",
  "source": {
    "model": "Rajagopal2016"
  },
  "pelvis_asis_midpoint_m": [
    0.06580647,
    0.0,
    0.0965716
  ],
  "geometry": {
    "hip_spacing_m": 0.15452,
    "thigh_length_m": 0.4080495,
    "shank_length_m": 0.3964726,
    "foot_length_m": 0.265518,
    "foot_width_m": 0.094513,
    "ankle_to_sole_m": 0.054085,
    "ankle_to_heel_m": 0.05857
  },
  "joint_limits_deg": {
    "hip_external": [
      -40,
      40
    ],
    "hip_abduction": [
      -30,
      50
    ],
    "hip_flexion": [
      -30,
      120
    ],
    "knee_flexion": [
      0,
      120
    ],
    "ankle_dorsiflexion": [
      -40,
      30
    ],
    "ankle_inversion": [
      -20,
      20
    ]
  },
  "standing_pose_deg": {
    "hip_external": 0,
    "hip_abduction": 0,
    "hip_flexion": 5,
    "knee_flexion": 10,
    "ankle_dorsiflexion": 5,
    "ankle_inversion": 0
  },
  "upper_body": {
    "sacral_reference_m": [
      -0.098724,
      0.0,
      0.11349
    ],
    "c7_reference_m": [
      -0.0307,
      -0.00165426,
      0.4815
    ],
    "visual_length_m": 0.4815,
    "pitch_limits_deg": [
      -90,
      90
    ],
    "inertials": {
      "pelvis": {
        "mass_kg": 11.777,
        "com_local_m": [
          -0.014424,
          0.0,
          0.07849
        ],
        "inertia_kgm2": [
          0.1028,
          0.0579,
          0.0871,
          0.0,
          0.0,
          0.0
        ]
      },
      "left_thigh": {
        "mass_kg": 9.3876,
        "com_local_m": [
          -5.7756828156e-05,
          -2.5251395458e-05,
          -0.171942612808386
        ],
        "inertia_kgm2": [
          0.13772619751389,
          0.145039170722016,
          0.03511713501144,
          -1.477353244e-06,
          -0.000113654128101,
          -4.9689801634e-05
        ]
      },
      "left_shank": {
        "mass_kg": 3.7075,
        "com_local_m": [
          0.0,
          0.0,
          -0.1867
        ],
        "inertia_kgm2": [
          0.0504,
          0.0511,
          0.0051,
          0.0,
          0.0,
          0.0
        ]
      },
      "left_foot": {
        "mass_kg": 1.5666,
        "com_local_m": [
          0.063638681220477,
          0.005144197625431,
          -0.01478199285076
        ],
        "inertia_kgm2": [
          0.002700738206275,
          0.009054751602454,
          0.008859214947692,
          0.000308781061088,
          0.000644790934897,
          -7.0691347185e-05
        ]
      },
      "right_thigh": {
        "mass_kg": 9.3876,
        "com_local_m": [
          -5.7756828156e-05,
          2.5251395458e-05,
          -0.171942612808386
        ],
        "inertia_kgm2": [
          0.13772619751389,
          0.145039170722016,
          0.03511713501144,
          1.477353244e-06,
          -0.000113654128101,
          4.9689801634e-05
        ]
      },
      "right_shank": {
        "mass_kg": 3.7075,
        "com_local_m": [
          0.0,
          0.0,
          -0.1867
        ],
        "inertia_kgm2": [
          0.0504,
          0.0511,
          0.0051,
          0.0,
          0.0,
          0.0
        ]
      },
      "right_foot": {
        "mass_kg": 1.5666,
        "com_local_m": [
          0.063638681220477,
          -0.005144197625431,
          -0.01478199285076
        ],
        "inertia_kgm2": [
          0.002700738206275,
          0.009054751602454,
          0.008859214947692,
          -0.000308781061088,
          0.000644790934897,
          7.0691347185e-05
        ]
      },
      "upper_body": {
        "mass_kg": 34.2366,
        "com_local_m": [
          0.032106483850616,
          0.0,
          0.312658470321235
        ],
        "inertia_kgm2": [
          2.289021942243379,
          2.030872643925342,
          1.002694773007953,
          0.0,
          0.054070380372514,
          0.0
        ]
      }
    }
  }
}
```

### 顶层字段

| 字段 | 含义 |
| --- | --- |
| `label` | 工作台中显示的人体配置名称。 |
| `source` | 来源记录对象。示例记录 `Rajagopal2016`。 |
| `pelvis_asis_midpoint_m` | 骨盆 ASIS 中点相对双髋中心中点的局部坐标 `[x,y,z]`，单位米。 |
| `geometry` | 骨盆间距、下肢和足部几何。所有长度均为米且必须大于零。 |
| `joint_limits_deg` | 六个下肢关节的最小和最大角度，单位度。 |
| `standing_pose_deg` | 六个下肢关节的中性站姿角度，单位度。 |
| `upper_body` | 必需字段，包含躯干参考点、俯仰限位及各刚体惯性参数。 |

`pelvis_asis_midpoint_m` 可省略；省略时采用相对双髋中心的默认局部偏移 `[0.06580647, 0, 0.0965716]` m。`label`、`source`、`geometry`、`joint_limits_deg`、`standing_pose_deg` 和 `upper_body` 均为必需字段。

### `geometry` 字段

| 字段 | 含义 |
| --- | --- |
| `hip_spacing_m` | 左右髋关节中心间距。 |
| `thigh_length_m` | 髋关节中心至膝关节中心的大腿长度。 |
| `shank_length_m` | 膝关节中心至踝关节中心的小腿长度。 |
| `foot_length_m` | 足部模型前后方向长度。 |
| `foot_width_m` | 足部模型横向宽度。 |
| `ankle_to_sole_m` | 踝关节中心至足底下表面的高度。 |
| `ankle_to_heel_m` | 踝关节中心至脚跟后缘的纵向距离，且小于 `foot_length_m`。 |

### 关节字段

`joint_limits_deg` 与 `standing_pose_deg` 使用相同的六个关节键：`hip_external`（髋外旋）、`hip_abduction`（髋外展）、`hip_flexion`（髋屈伸）、`knee_flexion`（膝屈曲）、`ankle_dorsiflexion`（踝背屈）和 `ankle_inversion`（足内翻）。限位写作 `[最小角度, 最大角度]`，每组需覆盖零度；站姿值需落在对应限位内。

### 站姿与角度参考

先设置体段长度、惯量、关节活动范围和模型的中性站姿。`standing_pose_deg` 是左右腿共用的模型初始角，每个值应在对应的 `joint_limits_deg` 内。两者均使用模型坐标，髋屈曲、膝屈曲和踝背屈为正。站姿 5° 表示该关节初始屈曲 5°。

外部数据有独立站姿时，分别计算左右侧测量站姿相对模型站姿的角度偏移。先消除跨整圈的角度跳变，再从测量角和测量边界中减去偏移。将两侧换算到相同坐标后提取[运动偏好](03_motion_preference.md)。若要与原始角度比较，给生成结果加回对应侧偏移。原始站姿偏移保留在数据处理端。

### `upper_body` 字段

- `sacral_reference_m` 和 `c7_reference_m`：骶部与 C7 参考点的局部三维坐标，单位米。
- `visual_length_m`：躯干可视连杆长度，单位米。
- `pitch_limits_deg`：上身俯仰角度范围，正方向为向前俯仰。
- `inertials`：骨盆、躯干以及左右大腿、小腿和足的惯性参数；质量单位为千克，质心坐标单位为米，惯量单位为千克·米²。
- 每个惯性对象包含 `mass_kg`、`com_local_m` 和 `inertia_kgm2`。
- `inertia_kgm2` 顺序为 `[Ixx,Iyy,Izz,Ixy,Ixz,Iyz]`；程序检查正定性和主惯量三角条件。

### 行走轨迹的 22 列姿态

NPZ 的 `qpos` 每行是一帧。下标从 0 开始，0–2 为骨盆世界位置 XYZ（m），3–6 为骨盆四元数 wxyz。7–12 为左腿，13–18 为右腿，每侧依次为髋外旋、髋外展、髋屈伸、膝屈曲、踝背屈、足内翻。19、20、21 为上身俯仰、侧倾、旋转。铰链坐标用弧度，配置中的关节角用度。

### 人体比例变体

调整 `geometry` 或体段质量时同步更新 `inertials`，并核对站姿支撑、关节活动范围和台阶适配。

## Human model

This model uses the body proportions from Rajagopal 2016 and has an upper-body pitch hinge in its base configuration. The walking scene adds torso roll and yaw. It consists of a seven-link lower-limb model, a pelvis rigid body, and a torso rigid body. The left and right lower limbs are generated by mirroring the same geometry and joint parameters.

[JSON example](#json)

### Top-Level Fields

| Field | Meaning |
| --- | --- |
| `label` | Human-model configuration name displayed in the workbench. |
| `source` | Source-record object. The example records `Rajagopal2016`. |
| `pelvis_asis_midpoint_m` | Local `[x,y,z]` coordinates, in meters, of the midpoint between the pelvic ASIS markers relative to the midpoint between the hip centers. |
| `geometry` | Pelvis spacing, lower-limb geometry, and foot geometry. All lengths are in meters and must be positive. |
| `joint_limits_deg` | Minimum and maximum angles for the six lower-limb joints, in degrees. |
| `standing_pose_deg` | Neutral standing angles for the six lower-limb joints, in degrees. |
| `upper_body` | Required object containing torso reference points, pitch limits, and inertial parameters for each rigid body. |

`pelvis_asis_midpoint_m` is optional. If omitted, the local offset from the midpoint of the hip centers is `[0.06580647, 0, 0.0965716]` m. `label`, `source`, `geometry`, `joint_limits_deg`, `standing_pose_deg`, and `upper_body` are required.

### `geometry` Fields

| Field | Meaning |
| --- | --- |
| `hip_spacing_m` | Distance between the left and right hip-joint centers. |
| `thigh_length_m` | Length from the hip-joint center to the knee-joint center. |
| `shank_length_m` | Length from the knee-joint center to the ankle-joint center. |
| `foot_length_m` | Fore-aft length of the foot model. |
| `foot_width_m` | Lateral width of the foot model. |
| `ankle_to_sole_m` | Height from the ankle-joint center to the bottom surface of the sole. |
| `ankle_to_heel_m` | Longitudinal distance from the ankle-joint center to the rear edge of the heel; it must be less than `foot_length_m`. |

### Joint Fields

`joint_limits_deg` and `standing_pose_deg` use the same six joint keys: `hip_external`, `hip_abduction`, `hip_flexion`, `knee_flexion`, `ankle_dorsiflexion`, and `ankle_inversion`. Joint limits are written as `[minimum angle, maximum angle]` and each range must include zero degrees. Each standing-pose value must lie within its corresponding limit.

### Standing reference

Use `standing_pose_deg` for the bilateral model pose and `joint_limits_deg` for the allowed angles in that same frame. Hip flexion, knee flexion and ankle dorsiflexion are positive. Each standing angle must lie in its joint interval.

For an external system with a separate standing trial, unwrap equivalent angles and compute the measured standing angle minus the model standing angle on each side. Subtract this offset from measured angles and limits before deriving [motion preferences](03_motion_preference.md). Add the side-specific offset back for comparison in the measurement frame.

### `upper_body` Fields

- `sacral_reference_m` and `c7_reference_m`: local three-dimensional coordinates of the sacral and C7 reference points, in meters.
- `visual_length_m`: visible torso-link length, in meters.
- `pitch_limits_deg`: upper-body pitch range; the positive direction is forward flexion.
- `inertials`: inertial parameters for the pelvis, torso, and left/right thighs, shanks, and feet. Mass is in kilograms, center-of-mass coordinates are in meters, and inertia is in kg·m².
- Each inertial object contains `mass_kg`, `com_local_m`, and `inertia_kgm2`.
- The order of `inertia_kgm2` is `[Ixx,Iyy,Izz,Ixy,Ixz,Iyz]`. The program checks positive definiteness and the principal-moment triangle inequality.

### Walking trajectory pose layout

Each row of NPZ `qpos` contains 22 coordinates. Zero-based columns 0–2 hold the world pelvis position XYZ (m). Columns 3–6 hold its wxyz quaternion. Columns 7–12 (left) and 13–18 (right) each store hip external rotation, hip abduction, hip flexion, knee flexion, ankle dorsiflexion and ankle inversion. Columns 19, 20 and 21 store torso pitch, roll and yaw. Hinge coordinates are in radians and configuration angles are in degrees.

### Body-Proportion Variants

When changing `geometry` or segment mass, update `inertials` and check standing support, joint range and stair fit.
