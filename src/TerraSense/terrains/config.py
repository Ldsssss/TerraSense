"""Read and save the terrain preview configuration and material definitions."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

from TerraSense.platform_io import lock_file
from TerraSense.configuration import (check_fields, mask_comments, read_config_file,
                                      read_number, read_vector, serialize_config)
from TerraSense.sensors.config import load_default_sensors, validate_sensor_config


DEFAULT_ENVIRONMENT_GROUND = {"enabled": False, "clearance_m": 0.10, "material_id": "concrete"}

TERRAIN_CODES = ("LG", "RA", "RD", "SA", "SD")
TERRAIN_KINDS = TERRAIN_CODES
TERRAIN_CODE_TO_KIND = {
    "LG": "flat",
    "RA": "slope_up",
    "RD": "slope_down",
    "SA": "stairs_up",
    "SD": "stairs_down",
}
TERRAIN_CODE_TO_GROUP = {code: kind.split("_", 1)[0] for code, kind in TERRAIN_CODE_TO_KIND.items()}
TERRAIN_SLOPE_CODES = frozenset(("RA", "RD"))
TERRAIN_STAIR_CODES = frozenset(("SA", "SD"))
TERRAIN_DESCENT_CODES = frozenset(("RD", "SD"))
TERRASENSE_ROOT = Path(__file__).resolve().parents[1]
MATERIAL_LIBRARY_RELATIVE_PATH = "assets/materials/library.json"
RENDER_FREQUENCY_MIN_HZ = 1
RENDER_FREQUENCY_MAX_HZ = 60
MATERIAL_CATEGORIES = (
    {"id": "test", "label": "基础材质"},
    {"id": "natural", "label": "自然"},
    {"id": "stone", "label": "石制"},
    {"id": "brick", "label": "砖制"},
    {"id": "carpet", "label": "毛毯"},
    {"id": "concrete", "label": "浇筑"},
    {"id": "paving", "label": "铺装"},
)
MATERIAL_CATEGORY_IDS = tuple(category["id"] for category in MATERIAL_CATEGORIES)
DEFAULT_RENDERING = {"frequency_hz": 30}
DEFAULT_LIGHTING = {
    "point": {
        "enabled": False, "position_m": [-1.0, -1.0, 3.0],
        "direction_deg": [0.0, -45.0], "spot_enabled": False, "cutoff_deg": 45.0,
        "intensity": 0.65, "color_rgb": [1.0, 0.95, 0.86],
    },
    "natural": {
        "enabled": True, "direction_deg": [59.0, -52.0],
        "intensity": 0.5, "color_rgb": [0.9, 0.95, 1.0],
    },
    "area": {
        "enabled": False, "position_m": [0.0, -2.0, 3.0], "size_m": [1.0, 1.0],
        "direction_deg": [0.0, -60.0], "spot_enabled": False, "cutoff_deg": 50.0,
        "intensity": 0.4, "color_rgb": [1.0, 1.0, 1.0],
    },
}
DIMENSION_FIELDS = {
    "flat": ("length_m", "width_m"),
    "slope": ("angle_deg", "run_m", "width_m", "landing_length_m"),
    "stairs": ("step_count", "step_height_m", "tread_depth_m", "width_m", "landing_length_m"),
}
COURSE_DIMENSION_FIELDS = {
    "flat": ("length_m", "width_m", "height_m"),
    "slope": ("length_m", "width_m", "angle_deg"),
    "stairs": ("step_count", "step_height_m", "tread_depth_m", "width_m"),
}
BOUNDARY_TYPES = ("wall", "fence")
BOUNDARY_DEFAULTS = {
    "wall": {
        "material_id": "wall_concrete_01",
        "params": {"height_m": 1.2, "thickness_m": 0.12},
    },
    "fence": {
        "material_id": "fence_metal_01",
        "params": {
            "height_m": 1.2, "post_spacing_m": 1.5, "post_width_m": 0.05,
            "rail_count": 3, "rail_width_m": 0.05,
        },
    },
}


@dataclass(frozen=True)
class MaterialSpec:
    rgba: tuple[float, float, float, float]
    texture_file: Path | None = None
    texture_builtin: str | None = None
    texture_repeat: tuple[float, float] = (1.0, 1.0)
    texture_uniform: bool = True
    source: str | None = None
    label: str = ""
    category_id: str = "test"
    ui_enabled: bool = True
    boundary_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class TerrainPreviewConfig:
    path: Path
    values: dict
    materials: dict[str, MaterialSpec]


def _revision(stat) -> str:
    return f"{stat.st_dev}-{stat.st_ino}-{stat.st_mtime_ns}-{stat.st_size}"


def config_revision(path: Path) -> str:
    return _revision(path.stat())


def read_config_snapshot(path: Path) -> tuple[bytes, str]:
    with path.open("rb") as stream:
        content = stream.read()
        if path.suffix.lower() == ".jsonc":
            content = mask_comments(content.decode("utf-8")).encode("utf-8")
        return content, _revision(os.fstat(stream.fileno()))


def _read_json(path: Path) -> dict:
    try:
        return read_config_file(path)
    except (OSError, ValueError) as error:
        raise ValueError(f"读取 JSON 失败 {path}: {error}") from error


def _read_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 须为非空字符串")
    return value


def _resolve_file(value: object, field: str, base: Path) -> Path:
    relative = Path(_read_string(value, field))
    if relative.is_absolute():
        raise ValueError(f"{field} 须使用相对路径")
    try:
        path = (base / relative).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"{field} 无法找到文件 {relative}") from error
    if not path.is_file():
        raise ValueError(f"{field} 须指向文件 {relative}")
    return path


def resolve_material_library_path(value: object = MATERIAL_LIBRARY_RELATIVE_PATH) -> Path:
    """Resolve the configured material library from the installed TerraSense package."""
    relative = Path(_read_string(value, "material_library"))
    if relative.is_absolute() or relative.as_posix() != MATERIAL_LIBRARY_RELATIVE_PATH:
        raise ValueError(f"material_library 固定为 {MATERIAL_LIBRARY_RELATIVE_PATH}。")
    root = TERRASENSE_ROOT.resolve()
    materials_root = (root / "assets" / "materials").resolve(strict=True)
    try:
        path = (root / relative).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"material_library 无法从 TerraSense 包目录定位: {relative}") from error
    if not path.is_relative_to(materials_root) or not path.is_file():
        raise ValueError("material_library 须指向 TerraSense 包目录下 assets/materials 内的 JSON 文件。")
    return path


def load_material_library(path: Path) -> dict[str, MaterialSpec]:
    """Load supported color, procedural checker, and local PNG materials."""
    values = _read_json(path)
    check_fields(values, "材质库", {"materials"}, {"collections"})
    definitions = values["materials"]
    if not isinstance(definitions, dict) or not definitions:
        raise ValueError("materials 须为至少包含一个材质的对象")

    materials = {}
    for material_id, definition in definitions.items():
        _read_string(material_id, "材质 ID")
        field = f"materials.{material_id}"
        check_fields(definition, field, {"rgba"}, {
            "texture_file", "texture_builtin", "texture_repeat", "texture_uniform", "source",
            "label", "category_id", "ui_enabled", "boundary_types",
        })
        rgba = read_vector(definition["rgba"], f"{field}.rgba", 4)
        if any(channel < 0 or channel > 1 for channel in rgba):
            raise ValueError(f"{field}.rgba 的各分量须在 0 到 1 之间")
        repeat = read_vector(definition.get("texture_repeat", [1, 1]), f"{field}.texture_repeat", 2)
        if min(repeat) <= 0:
            raise ValueError(f"{field}.texture_repeat 的各分量须大于 0")
        uniform = definition.get("texture_uniform", True)
        if not isinstance(uniform, bool):
            raise ValueError(f"{field}.texture_uniform 须为布尔值")
        texture_file = None
        if "texture_file" in definition:
            texture_file = _resolve_file(definition["texture_file"], f"{field}.texture_file", path.parent)
            if Path(definition["texture_file"]).suffix.lower() != ".png":
                raise ValueError(f"{field}.texture_file 须引用 PNG 文件")
        builtin = definition.get("texture_builtin")
        if "texture_builtin" in definition and builtin != "checker":
            raise ValueError(f"{field}.texture_builtin 的有效值为 checker")
        if texture_file is not None and builtin is not None:
            raise ValueError(f"{field} 须在 texture_file 与 texture_builtin 中选择一项")
        source = None
        if "source" in definition:
            source = _read_string(definition["source"], f"{field}.source")
        label = definition.get("label", material_id)
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{field}.label 须为非空字符串")
        if "category_id" not in definition:
            raise ValueError(f"{field}.category_id 须属于七类材质 ID")
        category_id = definition["category_id"]
        if not isinstance(category_id, str) or category_id not in MATERIAL_CATEGORY_IDS:
            raise ValueError(f"{field}.category_id 须属于七类材质 ID")
        ui_enabled = definition.get("ui_enabled", True)
        if not isinstance(ui_enabled, bool):
            raise ValueError(f"{field}.ui_enabled 须为布尔值")
        boundary_types = definition.get("boundary_types", [])
        if (not isinstance(boundary_types, list)
                or any(item not in BOUNDARY_TYPES for item in boundary_types)
                or len(set(boundary_types)) != len(boundary_types)):
            raise ValueError(f"{field}.boundary_types 只允许无重复的 wall/fence 数组")
        materials[material_id] = MaterialSpec(
            rgba=rgba, texture_file=texture_file, texture_builtin=builtin,
            texture_repeat=repeat, texture_uniform=uniform, source=source,
            label=label, category_id=category_id, ui_enabled=ui_enabled,
            boundary_types=tuple(boundary_types),
        )

    collections = values.get("collections", {})
    if not isinstance(collections, dict):
        raise ValueError("材质库.collections 须为对象")
    for collection_id, material_ids in collections.items():
        _read_string(collection_id, "材质库.collections ID")
        if not isinstance(material_ids, list) or not material_ids:
            raise ValueError(f"材质库.collections.{collection_id} 须为非空 ID 数组")
        if any(not isinstance(material_id, str) or material_id not in materials
               for material_id in material_ids):
            raise ValueError(f"材质库.collections.{collection_id} 引用了未登记的材质")
    return materials


def _validate_dimension(value: object, field: str, name: str) -> None:
    if name == "step_count":
        if type(value) is not int or value <= 0:
            raise ValueError(f"{field} 须为正整数")
        return
    number = read_number(value, field)
    if name == "angle_deg":
        if not 0 < number < 90:
            raise ValueError(f"{field} 须大于 0 且小于 90 度")
    elif number <= 0:
        raise ValueError(f"{field} 须大于 0 米")


def _validate_course_config(values: dict) -> list[tuple[str, str, str | None]]:
    check_fields(values, "", {"origin_m", "segments", "material_library"}, {"environment_ground", "lighting", "rendering"})
    read_vector(values["origin_m"], "origin_m", 3)
    if not isinstance(values["segments"], list):
        raise ValueError("segments 须为路段数组")
    material_ids = []
    if "environment_ground" in values:
        ground = values["environment_ground"]
        check_fields(ground, "environment_ground", set(), set(DEFAULT_ENVIRONMENT_GROUND))
        ground = DEFAULT_ENVIRONMENT_GROUND | ground
        if type(ground["enabled"]) is not bool or read_number(ground["clearance_m"], "environment_ground.clearance_m") < 0:
            raise ValueError("环境地面需要布尔开关和非负间距。")
        material_ids.append(("environment_ground.material_id", _read_string(ground["material_id"], "material_id"), None))
    segment_ids = set()
    for index, segment in enumerate(values["segments"]):
        field = f"segments[{index}]"
        check_fields(
            segment, field,
            {"segment_id", "terrain", "material_id", "gap_m", "params"},
            {"boundaries"},
        )
        identifier = segment["segment_id"]
        if type(identifier) is not int or not -(2**63) <= identifier < 2**63 - 1:
            raise ValueError(f"{field}.segment_id 须为 int64 整数并为末端平地预留下一段号")
        if identifier in segment_ids:
            raise ValueError(f"{field}.segment_id 与其他路段重复")
        segment_ids.add(identifier)
        terrain = _read_string(segment["terrain"], f"{field}.terrain")
        if terrain not in TERRAIN_CODES:
            raise ValueError(f"{field}.terrain 有效值为 {', '.join(TERRAIN_CODES)}")
        if read_number(segment["gap_m"], f"{field}.gap_m") < 0:
            raise ValueError(f"{field}.gap_m 须大于或等于 0 米")
        group = TERRAIN_CODE_TO_GROUP[terrain]
        fields = COURSE_DIMENSION_FIELDS[group]
        optional = {"landing_length_m"} if group != "flat" else None
        params = segment["params"]
        check_fields(params, f"{field}.params", set(fields), optional)
        for name in fields:
            _validate_dimension(params[name], f"{field}.params.{name}", name)
        if "landing_length_m" in params:
            if read_number(params["landing_length_m"], f"{field}.params.landing_length_m") < 0:
                raise ValueError(f"{field}.params.landing_length_m 须大于或等于 0 米")
        material_field = f"{field}.material_id"
        material_ids.append((material_field, _read_string(segment["material_id"], material_field), None))
        if "boundaries" in segment:
            boundary_field = f"{field}.boundaries"
            boundaries = segment["boundaries"]
            check_fields(boundaries, boundary_field, {"left", "right"})
            for side in ("left", "right"):
                side_field = f"{boundary_field}.{side}"
                boundary = boundaries[side]
                if boundary is None:
                    continue
                check_fields(boundary, side_field, {"type", "material_id", "params"})
                boundary_type = _read_string(boundary["type"], f"{side_field}.type")
                if boundary_type not in BOUNDARY_TYPES:
                    raise ValueError(f"{side_field}.type 有效值为 wall 或 fence")
                material_field = f"{side_field}.material_id"
                material_ids.append((
                    material_field,
                    _read_string(boundary["material_id"], material_field),
                    boundary_type,
                ))
                params = boundary["params"]
                if boundary_type == "wall":
                    check_fields(params, f"{side_field}.params", {"height_m", "thickness_m"})
                    for name in ("height_m", "thickness_m"):
                        if read_number(params[name], f"{side_field}.params.{name}") <= 0:
                            raise ValueError(f"{side_field}.params.{name} 须为有限正数")
                else:
                    check_fields(params, f"{side_field}.params", {
                        "height_m", "post_spacing_m", "post_width_m", "rail_count", "rail_width_m",
                    })
                    for name in ("height_m", "post_spacing_m", "post_width_m", "rail_width_m"):
                        if read_number(params[name], f"{side_field}.params.{name}") <= 0:
                            raise ValueError(f"{side_field}.params.{name} 须为有限正数")
                    if type(params["rail_count"]) is not int or params["rail_count"] <= 0:
                        raise ValueError(f"{side_field}.params.rail_count 须为正整数")
    return material_ids


def _validate_rendering(values: dict) -> None:
    check_fields(values, "rendering", {"frequency_hz"})
    frequency = values["frequency_hz"]
    if type(frequency) is not int or not RENDER_FREQUENCY_MIN_HZ <= frequency <= RENDER_FREQUENCY_MAX_HZ:
        raise ValueError(
            f"rendering.frequency_hz 须为 {RENDER_FREQUENCY_MIN_HZ}–{RENDER_FREQUENCY_MAX_HZ} Hz 的整数"
        )


def _validate_lighting(values: dict) -> None:
    check_fields(values, "lighting", {"point", "natural", "area"})
    for light_type, light in values.items():
        field = f"lighting.{light_type}"
        required = {"enabled", "direction_deg", "intensity", "color_rgb"}
        optional = set()
        if light_type in ("point", "area"):
            required.add("position_m")
            optional.update({"spot_enabled", "cutoff_deg"})
        if light_type == "area":
            required.add("size_m")
        check_fields(light, field, required, optional)
        if type(light["enabled"]) is not bool:
            raise ValueError(f"{field}.enabled 须为布尔值")
        direction = read_vector(light["direction_deg"], f"{field}.direction_deg", 2)
        if not -180 <= direction[0] <= 180 or not -90 <= direction[1] <= 90:
            raise ValueError(f"{field}.direction_deg 须满足方位角 ±180°、俯仰角 ±90°")
        intensity = read_number(light["intensity"], f"{field}.intensity")
        if not 0 <= intensity <= 1:
            raise ValueError(f"{field}.intensity 须在 0–1 内")
        color = read_vector(light["color_rgb"], f"{field}.color_rgb", 3)
        if any(channel < 0 or channel > 1 for channel in color):
            raise ValueError(f"{field}.color_rgb 各分量须在 0–1 内")
        if light_type in ("point", "area"):
            position = read_vector(light["position_m"], f"{field}.position_m", 3)
            if any(abs(value) > 100 for value in position):
                raise ValueError(f"{field}.position_m 各轴须在 ±100 m 内")
            spot_enabled = light.get("spot_enabled", False)
            if type(spot_enabled) is not bool:
                raise ValueError(f"{field}.spot_enabled 须为布尔值")
            if spot_enabled or "cutoff_deg" in light:
                cutoff = read_number(light.get("cutoff_deg"), f"{field}.cutoff_deg")
                if not 1 <= cutoff <= 90:
                    raise ValueError(f"{field}.cutoff_deg 须在 1–90° 内")
        if light_type == "area":
            size = read_vector(light["size_m"], f"{field}.size_m", 2)
            if any(not 0.05 <= value <= 20 for value in size):
                raise ValueError(f"{field}.size_m 各轴须在 0.05–20 m 内")


def load_preview_config(
    path: Path, *, values: dict | None = None, sensors: dict | None = None, for_creation: bool = False
) -> TerrainPreviewConfig:
    """Read a config file or validate a draft anchored at that file's location."""
    try:
        path = Path(path).resolve(strict=not for_creation)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"未找到配置文件 {path}") from error
    if for_creation:
        if path.exists():
            raise FileExistsError(f"配置文件已存在 {path}")
        if not path.parent.is_dir() or values is None:
            raise ValueError(f"创建配置需要现有目录和初始数据 {path}")
    elif not path.is_file():
        raise ValueError(f"配置路径须指向 JSON 文件 {path}")
    return preview_config_from_values(path, _read_json(path) if values is None else values, sensors=sensors)


def preview_config_from_values(path: Path, values: dict, *, sensors: dict | None = None) -> TerrainPreviewConfig:
    """Build the scene from one already captured terrain document."""
    source_values = values
    if not isinstance(source_values, dict):
        raise ValueError("地形配置须为 JSON 对象")
    material_ids = _validate_course_config(source_values)
    runtime_values = deepcopy(source_values)
    runtime_values["environment_ground"] = DEFAULT_ENVIRONMENT_GROUND | runtime_values.get("environment_ground", {})
    runtime_values.setdefault("rendering", deepcopy(DEFAULT_RENDERING))
    runtime_values["sensors"] = validate_sensor_config(sensors if sensors is not None else load_default_sensors())
    runtime_values.setdefault("lighting", deepcopy(DEFAULT_LIGHTING))
    _validate_rendering(runtime_values["rendering"])
    _validate_lighting(runtime_values["lighting"])
    library_path = resolve_material_library_path(source_values["material_library"])
    materials = load_material_library(library_path)
    for field, material_id, boundary_type in material_ids:
        if material_id not in materials:
            raise ValueError(f"{field} 对应的材质未登记: {material_id}")
        if boundary_type is not None and boundary_type not in materials[material_id].boundary_types:
            raise ValueError(f"{field} 对应的材质不支持 {boundary_type}")
    return TerrainPreviewConfig(path, runtime_values, materials)


def update_preview_config(path: Path, values: dict) -> TerrainPreviewConfig:
    """Rebuild an assembled scene using its separately supplied sensor settings."""
    document = values.copy()
    sensors = document.pop("sensors", None)
    return load_preview_config(path, values=document, sensors=sensors)


def save_preview_config(config: TerrainPreviewConfig, *, create: bool = False) -> None:
    payload = {key: config.values[key] for key in ("material_library", "origin_m", "segments", "environment_ground", "lighting", "rendering") if key in config.values}
    save_json_config(config.path, payload, create=create)


@contextmanager
def lock_config_directory(path: Path) -> Iterator[None]:
    if os.name == "nt":
        with lock_file(path.parent / ".config.lock"):
            yield
        return
    import fcntl
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def save_json_config(path: Path, values: dict, *, create: bool = False) -> None:
    """Save atomically, with an exclusive destination when creating a file."""
    content = serialize_config(path, values)
    mode = None if create else S_IMODE(path.stat().st_mode)
    # Write beside the destination so the final rename uses the same filesystem.
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
            temporary.flush()
            if mode is not None:
                temporary_path.chmod(mode)
            os.fsync(temporary.fileno())
        if create:
            os.link(temporary_path, path)
        else:
            os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
