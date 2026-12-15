# 03 Motion Preference

## 行走参数

行走参数 JSON 保存运动生成方法、全路线基础步态参数，以及按默认范围、地形代码或具体路线段覆盖的偏好。路线几何由地形 JSON 提供；运动偏好通过地形代码和整数 `segment_id` 对应路线段。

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
  }
}
```

### 顶层字段

| 字段 | 必需 | 含义 |
| --- | --- | --- |
| `method_id` | 是 | `recorded_course_pose`，工作台、SDK 和 CLI 共用。 |
| `parameters` | 是 | 全路线基础行走参数。 |
| `segment_motion` | 否 | 分段运动偏好覆盖。 |

### `parameters` 字段

| 字段 | 单位 | 有效范围 | 说明 |
| --- | --- | --- | --- |
| `speed_mps` | m/s | 0.20–2.20 | 基础目标步速。 |
| `cadence_spm` | 步/min | 60–160 | 基础触地事件步频。 |
| `step_width_m` | m | 大于 0 且不超过 0.45 | 左右足心目标间距。 |
| `swing_clearance_m` | m | 0.01–0.20 | 平地和连续坡面的摆脚净空偏好。 |
| `toe_out_deg` | ° | −35 至 +35 | 足尖外展角；正值向外，左右足按镜像规则处理。 |
| `heel_lift_deg` | ° | 0–40 | 离地提跟幅度。 |

参数采用表内字段，数值均为有限数。传感器使用[独立采样时钟](04_sensor_configuration.md)。

### `segment_motion` 分段覆盖

`segment_motion` 可包含 `defaults`、`terrains` 和 `segments` 三组：

- `defaults`：应用到全部路段的分段基准值。
- `terrains`：按 `LG`、`RA`、`RD`、`SA` 或 `SD` 地形代码覆盖。
- `segments`：按地形 JSON 中的整数 `segment_id` 覆盖。
- 同一参数同时出现在多组时，本路段覆盖优先，其次为地形覆盖，再其次为默认覆盖。

`segments` 的键写作十进制整数字符串，例如 `"0"`、`"7"`。格式错误时任务返回字段路径。路线以外的段号汇总提示并跳过。

分段支持 `step_length_m`、`cadence_spm`、`step_width_m` 和 `toe_out_deg`。步长、步频须为有限正数；步宽与足尖角沿用基础参数的有效范围。默认水平步长为 `60 × speed_mps / cadence_spm`，每段可分别设置步长与步频。

## Motion preferences

The motion-preference JSON stores the motion-generation method, route-wide baseline gait parameters, and overrides for defaults, terrain codes, or individual route segments. Route geometry comes from the terrain JSON. Motion preferences refer to route segments by terrain code and integer `segment_id`.

[JSON example](#json)

### Top-Level Fields

| Field | Required | Meaning |
| --- | --- | --- |
| `method_id` | Yes | Use `recorded_course_pose` in the workbench, SDK and CLI. |
| `parameters` | Yes | Route-wide baseline walking parameters. |
| `segment_motion` | No | Per-segment motion-preference overrides. |

### `parameters` Fields

| Field | Unit | Valid range | Description |
| --- | --- | --- | --- |
| `speed_mps` | m/s | 0.20–2.20 | Baseline target walking speed. |
| `cadence_spm` | steps/min | 60–160 | Baseline cadence of foot-contact events. |
| `step_width_m` | m | Greater than 0 and at most 0.45 | Lateral spacing between sole centers. |
| `swing_clearance_m` | m | 0.01–0.20 | Preferred swing-foot clearance on flat ground and continuous slopes. |
| `toe_out_deg` | degrees | −35 to +35 | Toe-out angle; positive values point outward, with left/right mirroring. |
| `heel_lift_deg` | degrees | 0–40 | Heel-lift magnitude during toe-off. |

Use the listed keys and finite numeric values. Sensors have [independent sampling clocks](04_sensor_configuration.md).

### `segment_motion` Overrides

`segment_motion` can contain three groups: `defaults`, `terrains`, and `segments`.

- `defaults`: baseline values applied to all segments.
- `terrains`: overrides selected by `LG`, `RA`, `RD`, `SA`, or `SD`.
- `segments`: overrides selected by an integer `segment_id` from the terrain JSON.
- When the same parameter appears in multiple groups, segment overrides take precedence, followed by terrain overrides and then defaults.

Segment keys are canonical decimal integer strings, such as `"0"` and `"7"`. An invalid key fails the affected episode with its field path. Absent integer IDs are reported together for the route and their overrides are skipped.

Per-segment overrides support `step_length_m`, `cadence_spm`, `step_width_m`, and `toe_out_deg`. Step length and cadence must be finite and positive. Step width and toe-out use the valid ranges of the corresponding baseline parameters. Default horizontal step length is `60 × speed_mps / cadence_spm`. Segments can override step length and cadence separately.
