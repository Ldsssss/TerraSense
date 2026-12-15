"""Apply terrain editor actions and describe the resulting draft for the UI."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math

from .config import BOUNDARY_DEFAULTS, COURSE_DIMENSION_FIELDS, TERRAIN_CODE_TO_GROUP, TERRAIN_CODES


_TERRAIN_LABELS = {
    "LG": "LG · 平地",
    "RA": "RA · 上坡",
    "RD": "RD · 下坡",
    "SA": "SA · 上楼梯",
    "SD": "SD · 下楼梯",
}
_DEFAULT_PARAMS = {
    "flat": {"length_m": 3.0, "width_m": 1.5, "height_m": 0.15},
    "slope": {"length_m": 2.5, "width_m": 1.5, "angle_deg": 8.0},
    "stairs": {"step_count": 5, "step_height_m": 0.15, "tread_depth_m": 0.3, "width_m": 1.2},
}
_ORIGIN_AXES = ("x", "y", "z")
_LAYOUT_FIELDS = ("start_x_m", "end_x_m", "start_z_m", "end_z_m")


@dataclass(frozen=True)
class _Field:
    label: str
    unit: str = "m"
    step: str | int = "any"
    minimum: float | None = 0
    maximum: float | None = None

    def describe(self, key: str, value: float) -> dict:
        return {
            "key": key,
            "label": self.label,
            "unit": self.unit,
            "value": value,
            "step": self.step,
            "min": self.minimum,
            "max": self.maximum,
        }


_SEGMENT_FIELDS = {
    "length_m": _Field("长度"),
    "width_m": _Field("横向净宽"),
    "height_m": _Field("地块厚度"),
    "angle_deg": _Field("坡度", unit="°", maximum=90),
    "step_height_m": _Field("单级高度"),
    "step_count": _Field("楼梯级数", unit="级", step=1, minimum=1),
    "tread_depth_m": _Field("踏步进深"),
    "landing_length_m": _Field("两端平台长度"),
}


def to_course_values(values: dict) -> dict:
    """Return a copy of the single supported terrain-course structure."""
    return deepcopy(values)


def _next_segment_id(segments: list[dict]) -> int:
    existing = [segment["segment_id"] for segment in segments]
    candidate = max([-1, *existing]) + 1
    if candidate >= 2**63 - 1:
        used = set(existing)
        return next(value for value in range(len(used) + 1) if value not in used)
    return candidate


def _read_index(index: object, count: int) -> int:
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("地形段序号无效。")
    return index


def _read_field_value(value: object, *, integer: bool = False) -> int | float:
    if type(value) not in (str, int, float):
        raise ValueError("请输入有效数值。")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError("请输入有效数值。") from error
    if not math.isfinite(number):
        raise ValueError("请输入有限数值。")
    if integer:
        if not number.is_integer() or number <= 0:
            raise ValueError("楼梯级数须为正整数。")
        return int(number)
    return number


def _read_material_id(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请选择材质。")
    return value


def edit_course_values(values: dict, index: int | None, action: str, payload: dict) -> tuple[dict, int | None]:
    """Apply one edit to a copy of the draft, with numbers parsed on the server."""
    updated = to_course_values(values)
    segments = updated["segments"]
    if segments:
        index = _read_index(0 if index is None else index, len(segments))
    else:
        index = None

    if action == "set_environment_ground":
        key = payload.get("key")
        ground = updated["environment_ground"]
        if key == "enabled" and isinstance(payload.get("value"), bool):
            ground[key] = payload["value"]
        elif key == "clearance_m":
            ground[key] = _read_field_value(payload.get("value"))
        elif key == "material_id":
            ground[key] = _read_material_id(payload.get("value"))
        else:
            raise ValueError("请选择环境地面的开关、间距或材质。")
        return updated, index
    if action == "add":
        terrain = payload.get("terrain")
        if not isinstance(terrain, str) or terrain not in TERRAIN_CODES:
            raise ValueError("请选择有效的地形类型。")
        material_id = payload.get("material_id")
        if material_id is None:
            material_id = segments[index]["material_id"] if index is not None else "neutral"
        default_boundary = deepcopy(BOUNDARY_DEFAULTS["wall"])
        default_boundary["type"] = "wall"
        segments.append({
            "segment_id": _next_segment_id(segments),
            "terrain": terrain,
            "material_id": _read_material_id(material_id),
            "gap_m": 0.0,
            "params": _DEFAULT_PARAMS[TERRAIN_CODE_TO_GROUP[terrain]].copy(),
            "boundaries": {
                "left": None,
                "right": default_boundary,
            },
        })
        return updated, len(segments) - 1
    if action == "select":
        return updated, _read_index(payload.get("index"), len(segments))
    if action == "set_origin":
        key = payload.get("key")
        if key not in _ORIGIN_AXES:
            raise ValueError("路线起点坐标轴无效。")
        updated["origin_m"][_ORIGIN_AXES.index(key)] = _read_field_value(payload.get("value"))
        return updated, index
    if index is None:
        raise ValueError("请先新增地形段。")

    segment = segments[index]
    if action == "move":
        direction = payload.get("direction")
        if direction not in ("up", "down"):
            raise ValueError("请选择上移或下移。")
        target = _read_index(index + (-1 if direction == "up" else 1), len(segments))
        segments[index], segments[target] = segments[target], segment
        return updated, target
    if action == "remove":
        segments.pop(index)
        return updated, min(index, len(segments) - 1) if segments else None
    if action == "set_material":
        segment["material_id"] = _read_material_id(payload.get("material_id"))
        return updated, index
    if action == "set_boundary":
        side = payload.get("side")
        if side not in ("left", "right"):
            raise ValueError("请选择左侧或右侧边界。")
        boundary_type = payload.get("type")
        if boundary_type not in ("none", "wall", "fence"):
            raise ValueError("请选择有效的边界类型。")
        boundaries = segment.setdefault("boundaries", {"left": None, "right": None})
        if boundary_type == "none":
            boundaries[side] = None
        elif (boundaries.get(side) or {}).get("type") != boundary_type:
            boundaries[side] = deepcopy(BOUNDARY_DEFAULTS[boundary_type])
            boundaries[side]["type"] = boundary_type
        return updated, index
    if action == "set_boundary_material":
        side = payload.get("side")
        if side not in ("left", "right"):
            raise ValueError("请选择左侧或右侧边界。")
        boundary = segment.get("boundaries", {}).get(side)
        if boundary is None:
            raise ValueError("请先选择墙或围栏。")
        boundary["material_id"] = _read_material_id(payload.get("material_id"))
        return updated, index
    if action == "set_boundary_field":
        side = payload.get("side")
        if side not in ("left", "right"):
            raise ValueError("请选择左侧或右侧边界。")
        boundary = segment.get("boundaries", {}).get(side)
        if boundary is None:
            raise ValueError("请先选择墙或围栏。")
        key = payload.get("key")
        if not isinstance(key, str) or key not in boundary["params"]:
            raise ValueError("当前边界无此参数。")
        boundary["params"][key] = _read_field_value(
            payload.get("value"), integer=key == "rail_count",
        )
        return updated, index
    if action == "set_field":
        key = payload.get("key")
        value = payload.get("value")
        if key == "gap_m":
            segment[key] = _read_field_value(value)
        elif key == "segment_id":
            try:
                segment[key] = int(str(value))
            except ValueError as error:
                raise ValueError("请输入整数路段 ID") from error
        elif key == "landing_length_m" and segment["terrain"] != "LG":
            segment["params"][key] = _read_field_value(value)
        elif isinstance(key, str) and key in segment["params"]:
            segment["params"][key] = _read_field_value(value, integer=key == "step_count")
        else:
            raise ValueError("当前地形段无此参数。")
        return updated, index
    raise ValueError("未知的地形编辑操作。")


def describe_course_editor(values: dict, index: int | None, layout: list[dict], dirty: bool) -> dict:
    """Return all form and selection state needed to display the course editor."""
    values = to_course_values(values)
    segments = values["segments"]
    active_index = _read_index(0 if index is None else index, len(segments)) if segments else None
    layout_by_index = {entry["index"]: entry for entry in layout}
    display_segments = []
    for position, segment in enumerate(segments):
        bounds = layout_by_index.get(position, {})
        display_segments.append({
            "index": position,
            "segment_id": segment["segment_id"],
            "label": _TERRAIN_LABELS[segment["terrain"]],
            "terrain": segment["terrain"],
            "material_id": segment["material_id"],
            "boundaries": deepcopy(segment.get("boundaries", {"left": None, "right": None})),
            **{key: bounds.get(key) for key in _LAYOUT_FIELDS},
        })

    fields = []
    material_id = None
    if active_index is not None:
        segment = segments[active_index]
        params = segment["params"]
        keys = COURSE_DIMENSION_FIELDS[TERRAIN_CODE_TO_GROUP[segment["terrain"]]]
        if segment["terrain"] != "LG" and "landing_length_m" not in keys:
            keys += ("landing_length_m",)
        fields = [_Field("路段 ID", unit="", step=1, minimum=None).describe("segment_id", str(segment["segment_id"]))]
        fields += [_SEGMENT_FIELDS[key].describe(key, params.get(key, 0.0)) for key in keys]
        gap_label = "与路线起点间距" if active_index == 0 else "与前段间距"
        fields.append(_Field(gap_label).describe("gap_m", segment["gap_m"]))
        material_id = segment["material_id"]

    return {
        "dirty": dirty,
        "active_index": active_index,
        "terrain_options": [{"value": kind, "label": label} for kind, label in _TERRAIN_LABELS.items()],
        "environment_ground": values.get("environment_ground", {}),
        "segments": display_segments,
        "fields": fields,
        "origin_fields": [
            _Field(f"起点 {axis.upper()}", minimum=None).describe(axis, value)
            for axis, value in zip(_ORIGIN_AXES, values["origin_m"])
        ],
        "can_move_up": active_index is not None and active_index > 0,
        "can_move_down": active_index is not None and active_index < len(segments) - 1,
        "can_remove": active_index is not None,
        "can_save": dirty,
        "has_preview": bool(segments),
        "material_id": material_id,
    }
