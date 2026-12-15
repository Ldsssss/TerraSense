# 01 Terrain

## 观测地面 · Observation surfaces

地形 JSON 顶层可选字段 `environment_ground`。默认值为 `{"enabled":false,"clearance_m":0.10,"material_id":"concrete"}`。开关为布尔值，垂直间距为非负米数，材质取自同一材质库。水平地面无限延伸，顶面位于全部路段和末端观测平地的最低底面之下，距离由 `clearance_m` 指定。

每条非空路线在末段出口沿世界 +X 自动续接 3 m 水平观测面，宽度、出口高度和材质取自末段。归类为 `LG`，取现有最大段号加一作为独立 ID。该平地和环境地面参与主视图和传感器观测。足印、接触、行走终点及原轨迹仍使用原始有序路段。

The optional `environment_ground` object takes `enabled`, `clearance_m` and `material_id` with defaults of false, 0.10 m and concrete. Its horizontal plane sits below the lowest solid bottom. Each nonempty route has a 3 m observation platform past its exit at the final width, elevation and material. This platform uses the maximum segment ID plus one and the LG label. Both additions are visible to the cameras and range sensors. The authored route defines the walking endpoint.

## 地形配置

坐标采用世界前向 `+X`、左向 `+Y`、上向 `+Z`。长度和位置单位为米，角度单位为度。

### JSON

```json
{
  "material_library": "assets/materials/library.json",
  "origin_m": [0.0, 0.0, 0.0],
  "segments": [
    {
      "segment_id": 0,
      "terrain": "LG",
      "material_id": "pavement_01",
      "gap_m": 0.0,
      "params": {
        "length_m": 3.0,
        "width_m": 2.0,
        "height_m": 0.2
      }
    },
    {
      "segment_id": 1,
      "terrain": "RA",
      "material_id": "brushed_concrete_03",
      "gap_m": 0.0,
      "params": {
        "length_m": 2.5,
        "width_m": 2.0,
        "angle_deg": 10.0,
        "landing_length_m": 0.4
      }
    },
    {
      "segment_id": 2,
      "terrain": "SA",
      "material_id": "stone_tiles_02",
      "gap_m": 0.0,
      "params": {
        "step_count": 5,
        "step_height_m": 0.15,
        "tread_depth_m": 0.32,
        "width_m": 2.0,
        "landing_length_m": 0.4
      }
    },
    {
      "segment_id": 3,
      "terrain": "RD",
      "material_id": "concrete_floor",
      "gap_m": 0.0,
      "params": {
        "length_m": 2.5,
        "width_m": 2.0,
        "angle_deg": 5.0
      }
    },
    {
      "segment_id": 4,
      "terrain": "SD",
      "material_id": "stone_tiles_02",
      "gap_m": 0.0,
      "params": {
        "step_count": 5,
        "step_height_m": 0.15,
        "tread_depth_m": 0.32,
        "width_m": 2.0
      }
    },
    {
      "segment_id": 5,
      "terrain": "LG",
      "material_id": "pavement_01",
      "gap_m": 0.0,
      "params": {
        "length_m": 2.5,
        "width_m": 2.0,
        "height_m": 0.2
      }
    }
  ]
}
```

### 顶层字段

| 字段 | 必需 | 含义 |
| --- | --- | --- |
| `material_library` | 是 | 材质库的包内相对路径，固定为 `assets/materials/library.json`。 |
| `origin_m` | 是 | 路线起点的世界坐标 `[x,y,z]`，单位米。 |
| `segments` | 是 | 有序路段数组，数组顺序就是行走顺序。 |
| `environment_ground` | 否 | 环境地面开关、底面间距与材质，取值见本协议开头。 |
| `lighting` | 否 | 点光源 `point`、自然光 `natural`、面光源 `area` 的开关、方向、颜色、强度及适用的位置、尺寸、聚光参数。工作台修改后随场景保存，复用原轨迹。 |
| `rendering.frequency_hz` | 否 | 工作台预览刷新率，整数 1–60 Hz，默认 30 Hz。复用原轨迹，各传感器的采样率由 04 设置。 |

### 路段字段

| 字段 | 必需 | 含义 |
| --- | --- | --- |
| `segment_id` | 是 | 路线内唯一的整数，范围为 −2⁶³ 至 2⁶³−2。可供运动偏好覆盖和 episode 元数据引用。路线顺序由 `segments` 数组位置表示。 |
| `terrain` | 是 | 地形类别代码：`LG`、`RA`、`RD`、`SA`、`SD`。 |
| `material_id` | 是 | 材质库中的稳定资产 ID。每段可独立选择材质。 |
| `gap_m` | 是 | 本段与前一段之间的水平间距，单位米；第一段表示与路线起点的间距；可设为 `0`。 |
| `params` | 是 | 本段地形对应的几何参数。界面可调且影响该段几何的参数都写在这里。 |
| `boundaries` | 否 | 路段左右侧的墙或围栏配置，包含 `left`、`right`；每侧为 `null` 或边界对象。新建路线或新增路段时默认右侧墙、左侧无边界。既有配置缺少此字段时按无边界读取。 |

### 侧边界字段

墙体 · Wall

```json
{
  "boundaries": {
    "left": null,
    "right": {
      "type": "wall",
      "material_id": "wall_concrete_01",
      "params": {
        "height_m": 1.20,
        "thickness_m": 0.12
      }
    }
  }
}
```

围栏 · Fence

```json
{
  "boundaries": {
    "left": null,
    "right": {
      "type": "fence",
      "material_id": "fence_metal_01",
      "params": {
        "height_m": 1.20,
        "post_spacing_m": 1.50,
        "post_width_m": 0.05,
        "rail_count": 3,
        "rail_width_m": 0.05
      }
    }
  }
}
```

| 字段 | 适用类型 | 含义 |
| --- | --- | --- |
| `left`、`right` | 全部 | 左侧和右侧边界；每侧为 `null`、`wall` 对象或 `fence` 对象。 |
| `type` | 全部边界对象 | 边界类型：`wall` 或 `fence`。 |
| `material_id` | 全部边界对象 | 墙面或围栏材质的稳定 ID，须存在于材质库。 |
| `params.height_m` | `wall`、`fence` | 边界高度，单位米。 |
| `params.thickness_m` | `wall` | 墙体厚度，单位米。 |
| `params.post_spacing_m`、`params.post_width_m` | `fence` | 围栏立柱间距和宽度，单位米。 |
| `params.rail_count`、`params.rail_width_m` | `fence` | 横杆数量和宽度；宽度单位米，横杆沿围栏高度方向均匀分布。 |

常用墙体和围栏材质有 `wall_concrete_01`、`wall_brick_01`、`wall_stone_01`、`wall_wood_01`、`fence_metal_01` 和 `fence_wood_01`。

材质库中的边界贴图条目使用 `boundary_types` 数组声明适用类型，数组项为 `wall` 或 `fence`。路段边界的 `type` 须包含在所引用材质条目的 `boundary_types` 中。

边界沿路段长度布置。路线右侧为 `-Y`，左侧为 `+Y`；边界内侧面与地形横向边缘对齐。坡道边界沿坡面高程变化，楼梯侧墙按踏步轮廓构造。墙和围栏参与场景渲染、ToF 射线和碰撞几何。

地形代码与语义对应如下：

| 缩写 | 英文全称 | 中文含义 |
| --- | --- | --- |
| `LG` | Level Ground | 平地 |
| `RA` | Ramp Ascent | 上坡 |
| `RD` | Ramp Descent | 下坡 |
| `SA` | Stair Ascent | 上楼梯 |
| `SD` | Stair Descent | 下楼梯 |

### `params` 几何字段

| `terrain` | 必需参数 | 可选参数 | 说明 |
| --- | --- | --- | --- |
| `LG` | `length_m`、`width_m`、`height_m` | 无 | 地块长度、横向宽度和实体厚度，单位米。 |
| `RA`、`RD` | `length_m`、`width_m`、`angle_deg` | `landing_length_m` | 坡段水平长度、横向宽度、坡角和可选平台长度。长度单位米，角度单位度；上/下坡方向由 `terrain` 表示，坡角填正值。 |
| `SA`、`SD` | `step_count`、`step_height_m`、`tread_depth_m`、`width_m` | `landing_length_m` | 台阶级数、单级高度、踏面进深、楼梯横向宽度和可选平台长度。长度单位米，级数为正整数。 |

几何尺寸取有限正数，`gap_m` 和 `landing_length_m` 可为零。坡角范围为 0° < θ < 90°，台阶级数和围栏横杆数均为正整数。各类路段和边界按表中对应字段配置。

## Terrain configuration

Coordinates use world forward `+X`, left `+Y`, and up `+Z`. Lengths and positions are measured in meters; angles are measured in degrees.

[JSON example](#json)

### Top-Level Fields

| Field | Required | Meaning |
| --- | --- | --- |
| `material_library` | Yes | Package-relative material library path, fixed at `assets/materials/library.json`. |
| `origin_m` | Yes | World coordinates `[x,y,z]` of the route origin, in meters. |
| `segments` | Yes | Ordered array of route segments. Array order defines the walking order. |
| `environment_ground` | No | Environment-ground switch, bottom clearance and material, as defined at the top of this protocol. |
| `lighting` | No | Enabled state, direction, color and intensity for point, natural and area lights, with position, size and spotlight settings where applicable. Edits persist with the scene and reuse the trajectory. |
| `rendering.frequency_hz` | No | Workbench preview refresh rate, 1–60 integer Hz, default 30. The trajectory is reused. Protocol 04 controls sensor sampling rates. |

### Segment Fields

| Field | Required | Meaning |
| --- | --- | --- |
| `segment_id` | Yes | Unique integer in the range −2⁶³ to 2⁶³−2. It can be referenced by motion-preference overrides and episode metadata. The position in the `segments` array defines route order. |
| `terrain` | Yes | Terrain code: `LG`, `RA`, `RD`, `SA`, or `SD`. |
| `material_id` | Yes | Stable asset ID in the material library. Each segment can select its own material. |
| `gap_m` | Yes | Horizontal spacing from the previous segment, in meters. For the first segment, it is measured from the route origin. It can be `0`. |
| `params` | Yes | Geometry parameters for this terrain segment. Every UI-configurable parameter that affects the segment geometry belongs here. |
| `boundaries` | No | Left and right wall or fence configuration for the segment, with `left` and `right` entries. Each side is `null` or a boundary object. New routes and segments default to a right-side wall and no left-side boundary. Existing configurations without this field load without side boundaries. |

### Side Boundary Fields

[Wall and fence examples](#侧边界字段)

| Field | Applies to | Meaning |
| --- | --- | --- |
| `left`, `right` | All | Left and right side. Each value is `null`, a `wall` object, or a `fence` object. |
| `type` | All boundary objects | Boundary type: `wall` or `fence`. |
| `material_id` | All boundary objects | Stable wall or fence material ID present in the material library. |
| `params.height_m` | `wall`, `fence` | Boundary height, in meters. |
| `params.thickness_m` | `wall` | Wall thickness, in meters. |
| `params.post_spacing_m`, `params.post_width_m` | `fence` | Fence-post spacing and width, in meters. |
| `params.rail_count`, `params.rail_width_m` | `fence` | Number and width of horizontal rails. Rail width is in meters; rails are evenly distributed along the fence height. |

Wall and fence materials include `wall_concrete_01`, `wall_brick_01`, `wall_stone_01`, `wall_wood_01`, `fence_metal_01`, and `fence_wood_01`.

Boundary-texture records in the material library use a `boundary_types` array to declare their applicable boundary types. Array items are `wall` or `fence`. A segment boundary's `type` must appear in the referenced material entry's `boundary_types`.

Boundaries extend along the segment. The route's right side is `-Y`, and its left side is `+Y`; the inner face of a boundary aligns with the lateral edge of the terrain. Ramp boundaries follow the ramp elevation, and stair-side walls follow the tread profile. Walls and fences participate in scene rendering, ToF rays, and collision geometry.

Terrain codes and their meanings:

| Code | English full name | Terrain type |
| --- | --- | --- |
| `LG` | Level Ground | Flat ground |
| `RA` | Ramp Ascent | Uphill ramp |
| `RD` | Ramp Descent | Downhill ramp |
| `SA` | Stair Ascent | Stair ascent |
| `SD` | Stair Descent | Stair descent |

### Geometry Fields in `params`

| `terrain` | Required parameters | Optional parameters | Description |
| --- | --- | --- | --- |
| `LG` | `length_m`, `width_m`, `height_m` | None | Patch length, lateral width, and solid thickness, in meters. |
| `RA`, `RD` | `length_m`, `width_m`, `angle_deg` | `landing_length_m` | Horizontal slope length, lateral width, slope angle, and optional landing length. Lengths are in meters and angles in degrees. `terrain` specifies ascent or descent; enter a positive angle. |
| `SA`, `SD` | `step_count`, `step_height_m`, `tread_depth_m`, `width_m` | `landing_length_m` | Number of steps, height of one step, tread depth, stair width, and optional landing length. Lengths are in meters; the step count is a positive integer. |

Dimensions are finite and positive. Gaps and landings may have zero length. Slope angles lie strictly between 0° and 90°. Stair and rail counts are positive integers. Use the fields listed for each segment and boundary type.
