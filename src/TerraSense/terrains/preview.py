"""Compile, verify and render the configuration used by the preview UI."""

from __future__ import annotations

import json
import math
from copy import deepcopy
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

from TerraSense.configuration import parse_json_object
from TerraSense.platform_io import create_renderer
import mujoco
import numpy as np

from .config import (
    MATERIAL_CATEGORIES,
    MATERIAL_LIBRARY_RELATIVE_PATH,
    RENDER_FREQUENCY_MAX_HZ,
    RENDER_FREQUENCY_MIN_HZ,
    TerrainPreviewConfig,
    load_preview_config, update_preview_config,
    lock_config_directory,
    config_revision, read_config_snapshot,
    resolve_material_library_path,
    save_preview_config,
)
from TerraSense.paths import PACKAGE_ROOT, workbench_config_directory
from TerraSense.sensors.observations import colorize_depth, render_sensor_depth, sensor_scene_option
from .course import build_course_layout, build_course_model, check_course_geometry
from .editor import describe_course_editor, edit_course_values, to_course_values
from .workbench_session import WorkbenchSessionState


MATERIAL_LABELS = {
    "neutral": "纯色", "checker": "棋盘格", "grass": "草地", "concrete": "水泥地",
    "marble_tiles": "花纹大理石砖", "carpet": "地毯",
    "asphalt_01": "沥青路面 01", "asphalt_03": "旧沥青路面", "asphalt_06": "粗粒沥青",
    "road_damaged": "破损道路", "concrete_pavement_02": "混凝土铺装",
    "concrete_pavers_02": "混凝土方砖", "gravel_concrete_03": "骨料混凝土",
    "gravel_floor_02": "碎石地面", "gravel_ground_01": "砾石地表",
    "cobblestone_01": "卵石铺路", "stone_pathway": "石板小径",
    "dirt_floor": "泥土地面", "dirt_aerial_02": "自然裸土",
    "forest_ground_04": "森林地表", "dry_mud_field_001": "干裂泥地",
    "rocky_terrain_02": "岩石地形", "grass_path_3": "草地小径",
    "dry_river_pebbles": "干河床卵石",
}
CAMERA_PRESETS = {
    "perspective": (60.0, -32.0), "side": (90.0, -3.0), "top": (90.0, -89.0),
}


def _load_material_provenance(config: TerrainPreviewConfig) -> dict[str, dict]:
    """Read optional asset scale and license details beside the configured library."""
    library_path = resolve_material_library_path(config.values["material_library"])
    provenance_path = library_path.with_name("provenance.json")
    try:
        values = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    assets = values.get("assets", {}) if isinstance(values, dict) else {}
    if not isinstance(assets, dict):
        return {}
    default_license = values.get("license", "")
    default_license_url = values.get("license_url", "")
    normalized = {}
    for material_id, asset in assets.items():
        if not isinstance(asset, dict):
            continue
        details = dict(asset)
        details.setdefault("license", default_license)
        details.setdefault("license_url", default_license_url)
        if not details.get("nominal_tile_size_m"):
            width_m = details.get("nominal_tile_width_m")
            height_m = details.get("nominal_tile_height_m", width_m)
            if isinstance(width_m, (int, float)) and isinstance(height_m, (int, float)):
                details["nominal_tile_size_m"] = [width_m, height_m]
        normalized[material_id] = details
    return normalized


class ConfigConflictError(ValueError):
    """The configuration has changed since the panel last loaded it."""


def encode_rgb_png(rgb) -> bytes:
    height, width = rgb.shape[:2]
    if len(rgb.shape) != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB 图像需要为 H×W×3 数据。")

    def png_chunk(kind: bytes, content: bytes) -> bytes:
        payload = kind + content
        return (
            struct.pack(">I", len(content)) + payload
            + struct.pack(">I", zlib.crc32(payload))
        )

    scanlines = b"".join(b"\0" + row.tobytes() for row in rgb)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(scanlines, level=3))
        + png_chunk(b"IEND", b"")
    )


def build_terrain_camera(
    model: mujoco.MjModel,
    *,
    azimuth: float = 60.0,
    elevation: float = -32.0,
    distance_scale: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    pan_z: float = 0.0,
    lookat_world_m=None,
    camera_extent_m: float | None = None,
) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = model.stat.center if lookat_world_m is None else lookat_world_m
    camera.lookat[:] += (pan_x, pan_y, pan_z)
    camera.azimuth = azimuth
    camera.elevation = elevation
    extent = model.stat.extent if camera_extent_m is None else camera_extent_m
    camera.distance = extent * 1.25 * distance_scale
    return camera


def render_preview_frame(model, data, camera, *, width=1120, height=700, rig_id=None) -> bytes:
    try:
        with create_renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=sensor_scene_option(rig_id))
            return encode_rgb_png(renderer.render())
    except (mujoco.FatalError, mujoco.UnexpectedError) as error:
        raise RuntimeError(f"MuJoCo 渲染失败：{error}") from error


def render_terrain(model: mujoco.MjModel, data: mujoco.MjData, **camera_values) -> bytes:
    return render_preview_frame(model, data, build_terrain_camera(model, **camera_values))


class PreviewRenderer:
    """Reuse a renderer and scratch data per view on the owning GL thread."""

    def __init__(self) -> None:
        self.views = {}

    def render(self, view, model, qpos, camera, *, width=1120, height=700,
               tof_rays=None, sensor_visuals=None, depth=False, rig_id=None) -> bytes:
        entry = self.views.get(view)
        if entry is None or entry[:3] != (model, width, height):
            if entry is not None:
                self.views.pop(view)[3].close()
            try:
                renderer = create_renderer(model, height=height, width=width)
            except (mujoco.FatalError, mujoco.UnexpectedError) as error:
                raise RuntimeError(f"MuJoCo 渲染失败：{error}") from error
            entry = model, width, height, renderer, mujoco.MjData(model)
            self.views[view] = entry
        _, _, _, renderer, data = entry
        try:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            option = sensor_scene_option(rig_id)
            if depth:
                depth_m, _ = render_sensor_depth(renderer, data, camera, option)
                return encode_rgb_png(colorize_depth(depth_m))
            renderer.update_scene(data, camera=camera, scene_option=option)
            if view == "terrain" and sensor_visuals:
                for sensor in sensor_visuals:
                    if renderer.scene.ngeom >= renderer.scene.maxgeom:
                        break
                    geom = renderer.scene.geoms[renderer.scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom, mujoco.mjtGeom.mjGEOM_BOX,
                        np.asarray(sensor["size_m"], dtype=float),
                        np.asarray(sensor["position_world_m"], dtype=float),
                        np.asarray(sensor["rotation_world"], dtype=float).reshape(-1),
                        np.asarray(sensor["rgba"], dtype=np.float32),
                    )
                    renderer.scene.ngeom += 1
            if view == "terrain" and tof_rays:
                for ray in tof_rays:
                    if renderer.scene.ngeom >= renderer.scene.maxgeom:
                        break
                    geom = renderer.scene.geoms[renderer.scene.ngeom]
                    geom_type = mujoco.mjtGeom.mjGEOM_LINE
                    rgba = ((0.34, 0.68, 1.0, 1.0) if ray.get("rig_id") == "waist"
                            else (1.0, 0.83, 0.12, 1.0))
                    mujoco.mjv_initGeom(
                        geom, geom_type, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1),
                        np.asarray(rgba, dtype=np.float32),
                    )
                    mujoco.mjv_connector(
                        geom, geom_type, 2.5,
                        np.asarray(ray["start_m"], dtype=float),
                        np.asarray(ray["end_m"], dtype=float),
                    )
                    geom.rgba[:] = rgba
                    renderer.scene.ngeom += 1
            return encode_rgb_png(renderer.render())
        except (mujoco.FatalError, mujoco.UnexpectedError) as error:
            self.views.pop(view)[3].close()
            raise RuntimeError(f"MuJoCo 渲染失败：{error}") from error

    def close(self) -> None:
        for _, _, _, renderer, _ in self.views.values():
            renderer.close()
        self.views.clear()


@dataclass
class PreviewScene:
    config: TerrainPreviewConfig
    model: mujoco.MjModel
    data: mujoco.MjData
    report: dict
    default_frame: bytes | None


def build_checked_terrain(config: TerrainPreviewConfig) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    model, data = build_course_model(config)
    report = check_course_geometry(config, model, data)
    return model, data, report


def build_preview_scene(config: TerrainPreviewConfig) -> PreviewScene:
    model, data = build_course_model(config)
    report = {"segments": [
        {key: getattr(segment, key) for key in ("index", "start_x_m", "end_x_m", "start_z_m", "end_z_m")}
        for segment in build_course_layout(config)
    ]}
    frame = render_terrain(model, data) if config.values["segments"] else None
    return PreviewScene(config, model, data, report, frame)


def _camera_values(preset: str) -> dict:
    azimuth, elevation = CAMERA_PRESETS[preset]
    return {
        "azimuth": azimuth, "elevation": elevation, "distance_scale": 1.0,
        "pan_x": 0.0, "pan_y": 0.0, "pan_z": 0.0,
    }


def _camera_number(payload: dict, key: str, default: float = 0.0) -> float:
    value = payload.get(key, default)
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"相机参数 {key} 须为有限数值。")
    return value


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(max(value, minimum), maximum)


class TerrainPreview:
    """Own the active scene and apply validated edits to the selected file."""

    def __init__(self, path: Path | None = None) -> None:
        self.scene: PreviewScene | None = None
        self.revision: str | None = None
        self.editor_values: dict | None = None
        self.active_index: int | None = None
        self.preview_revision: str | None = None
        self.camera_preset = "perspective"
        self.camera = _camera_values(self.camera_preset)
        self.camera_revision = 0
        if path is not None:
            self.open_config(path)

    def _set_saved_scene(self, scene: PreviewScene, revision: str, active_index: int | None = None) -> None:
        self.scene = scene
        self.revision = revision
        self.editor_values = to_course_values(scene.config.values)
        count = len(self.editor_values["segments"])
        self.active_index = (active_index if active_index is not None and 0 <= active_index < count
                             else 0 if count else None)
        self.preview_revision = uuid4().hex

    def _load_config(self, path: Path, active_index: int | None = None) -> None:
        path = path.resolve()
        if path.parent == PACKAGE_ROOT / "examples/terrains" and path.is_file():
            editable = workbench_config_directory("terrain") / path.name
            with lock_config_directory(editable):
                if not editable.exists():
                    shutil.copyfile(path, editable)
            path = editable
        raw, revision = read_config_snapshot(path)
        config = load_preview_config(path, values=parse_json_object(raw))
        self._set_saved_scene(build_preview_scene(config), revision, active_index)

    def open_config(self, path: Path) -> dict:
        self._load_config(path)
        self.camera_preset = "perspective"
        self.camera = _camera_values(self.camera_preset)
        return self.describe()

    def create_config(self, path: Path, library: Path) -> dict:
        path = path.resolve()
        resolved_library = resolve_material_library_path(MATERIAL_LIBRARY_RELATIVE_PATH)
        if Path(library).resolve() != resolved_library:
            raise ValueError("材质库固定从 TerraSense 包目录的 assets/materials 读取。")
        values = {
            "material_library": MATERIAL_LIBRARY_RELATIVE_PATH,
            "origin_m": [0, 0, 0],
            "segments": [],
            "rendering": {"frequency_hz": 30},
        }
        config = load_preview_config(path, values=values, for_creation=True)
        scene = build_preview_scene(config)
        save_preview_config(config, create=True)
        revision = config_revision(config.path)
        self._set_saved_scene(scene, revision)
        self.camera_preset = "perspective"
        self.camera = _camera_values(self.camera_preset)
        return self.describe()

    def delete_config(self, revision: str, config_dir: Path, recycle_dir: Path) -> dict:
        scene = self.scene_for_revision(revision)
        path = scene.config.path
        config_dir = config_dir.resolve()
        if path.suffix.lower() not in (".json", ".jsonc") or not path.is_relative_to(config_dir):
            raise ValueError("请在工作台加载项目配置目录中的 JSON 文件后删除。")
        recycled_path = recycle_dir / uuid4().hex / path.relative_to(config_dir)
        with lock_config_directory(path):
            self._check_disk_revision(path, revision)
            recycled_path.parent.mkdir(parents=True, exist_ok=False)
            path.rename(recycled_path)
        self.scene = None
        self.revision = None
        self.editor_values = None
        self.active_index = None
        self.preview_revision = None
        self.camera_preset = "perspective"
        self.camera = _camera_values(self.camera_preset)
        return self.describe()

    def restore_session(self, state: WorkbenchSessionState) -> None:
        self._load_config(state.config_path, state.active_index)
        self.camera_preset = state.camera_preset
        self.camera = state.camera.copy()

    def session_state(self) -> WorkbenchSessionState | None:
        if self.scene is None:
            return None
        return WorkbenchSessionState(
            self.scene.config.path, self.active_index, self.camera_preset, self.camera.copy(),
        )

    def reload_config(self) -> dict:
        if self.scene is not None:
            self._load_config(self.scene.config.path, self.active_index)
        return self.describe()

    def describe(self) -> dict:
        if self.scene is None:
            return {
                "config": None, "config_path": None, "materials": [],
                "material_categories": MATERIAL_CATEGORIES, "revision": None,
                "report": None, "editor": None, "preview_revision": None,
            }
        current = self.scene
        config = current.config
        material_provenance = _load_material_provenance(config)
        editor = describe_course_editor(
            self.editor_values, self.active_index, current.report["segments"],
            False,
        )
        editor["camera_preset"] = self.camera_preset
        return {
            "config": self.scene.config.values,
            "config_path": str(config.path),
            "rendering": config.values["rendering"],
            "sensors": config.values["sensors"],
            "lighting": config.values["lighting"],
            "physics_step_s": float(current.model.opt.timestep),
            "materials": [
                {
                    "id": key, "label": material.label or MATERIAL_LABELS.get(key, key),
                    "category_id": material.category_id, "ui_enabled": material.ui_enabled,
                    "boundary_types": material.boundary_types,
                    "source": material.source or "", "rgba": material.rgba,
                    "license": material_provenance.get(key, {}).get("license", ""),
                    "asset_page": material_provenance.get(key, {}).get("asset_page", ""),
                    "texture_size_m": material_provenance.get(key, {}).get("nominal_tile_size_m"),
                    "texture_scale_note": material_provenance.get(key, {}).get("scale_note", ""),
                    "thumbnail_url": "/api/materials/preview?" + urlencode({
                        "material_id": key, "revision": self.revision,
                    }) if material.texture_file is not None else None,
                }
                for key, material in config.materials.items()
            ],
            "material_categories": MATERIAL_CATEGORIES,
            "revision": self.revision,
            "preview_revision": self.preview_revision,
            "report": current.report,
            "editor": editor,
        }

    def edit_workbench(self, payload: dict) -> dict:
        action = payload.get("action")
        if action == "reload":
            if payload.get("editor_revision") != self.preview_revision:
                raise ConfigConflictError("工作台已在其他页面更新，请刷新页面。")
            return self.reload_config()
        if self.scene is None or payload.get("editor_revision") != self.preview_revision:
            raise ConfigConflictError("工作台已更新，请重新读取页面。")
        if action == "camera":
            self.edit_camera(payload)
            return self.describe()
        if action == "save":
            return self.describe()
        if action == "set_render_frequency":
            return self._edit_render_frequency(payload)
        if action == "set_lighting_field":
            return self._edit_lighting(payload)
        if action == "add" and "material_id" not in payload:
            library = self.scene.config.materials
            default = "neutral" if "neutral" in library else next(iter(library))
            payload = payload | {"material_id": default}

        values, index = edit_course_values(self.editor_values, self.active_index, action, payload)
        if values != self.editor_values:
            path = self.scene.config.path
            config = update_preview_config(path, values)
            self._persist_scene(build_preview_scene(config), self.revision, index)
        elif index != self.active_index:
            self.active_index = index
            self.preview_revision = uuid4().hex
        return self.describe()

    def _edit_render_frequency(self, payload: dict) -> dict:
        values = deepcopy(self.editor_values)
        value = payload.get("value")
        if type(value) is not int or not RENDER_FREQUENCY_MIN_HZ <= value <= RENDER_FREQUENCY_MAX_HZ:
            raise ValueError(
                f"渲染频率须为 {RENDER_FREQUENCY_MIN_HZ}–{RENDER_FREQUENCY_MAX_HZ} Hz 的整数。"
            )
        values.setdefault("rendering", {"frequency_hz": 30})["frequency_hz"] = value

        config = update_preview_config(self.scene.config.path, values)
        candidate = PreviewScene(
            config, self.scene.model, self.scene.data, self.scene.report, self.scene.default_frame,
        )
        self._persist_scene(candidate, self.revision, self.active_index)
        return self.describe()

    def _edit_lighting(self, payload: dict) -> dict:
        values = deepcopy(self.editor_values)
        lighting_id = payload.get("light_id")
        key = payload.get("key")
        if lighting_id not in ("point", "natural", "area"):
            raise ValueError("灯光类型无效。")
        lighting = values.setdefault("lighting", deepcopy(self.scene.config.values["lighting"]))
        target = lighting[lighting_id]
        if key in ("position_m", "direction_deg", "size_m", "color_rgb"):
            axis = payload.get("axis")
            vector_sizes = {"position_m": 3, "direction_deg": 2, "size_m": 2, "color_rgb": 3}
            if type(axis) is not int or not 0 <= axis < vector_sizes[key]:
                raise ValueError("灯光向量轴序号无效。")
            target[key][axis] = payload.get("value")
        elif key in ("enabled", "spot_enabled"):
            if type(payload.get("value")) is not bool:
                raise ValueError(f"lighting.{lighting_id}.{key} 须为布尔值。")
            target[key] = payload["value"]
        elif key in ("cutoff_deg", "intensity"):
            target[key] = payload.get("value")
        else:
            raise ValueError("灯光字段无效。")

        config = update_preview_config(self.scene.config.path, values)
        self._persist_scene(build_preview_scene(config), self.revision, self.active_index)
        return self.describe()

    def edit_camera(self, payload: dict, *, camera_extent_m: float | None = None) -> None:
        operation = payload.get("operation")
        if operation in ("preset", "reset"):
            preset = payload.get("preset") if operation == "preset" else self.camera_preset
            if not isinstance(preset, str) or preset not in CAMERA_PRESETS:
                raise ValueError("相机视角有效值为 perspective、side 或 top。")
            self.camera_preset = preset
            self.camera = _camera_values(preset)
            self.camera_revision += 1
            return
        if operation == "key":
            key_delta = {
                "ArrowLeft": (25, 0), "ArrowRight": (-25, 0),
                "ArrowUp": (0, 20), "ArrowDown": (0, -20),
            }
            key = payload.get("key")
            if not isinstance(key, str) or key not in key_delta:
                raise ValueError("无效的视角方向键。")
            dx, dy = key_delta[key]
            operation = "pan" if payload.get("shift") is True else "orbit"
            if operation == "orbit":
                dy = -dy
        else:
            dx = _camera_number(payload, "dx")
            dy = _camera_number(payload, "dy")
        camera = self.camera
        if operation == "orbit":
            camera["azimuth"] = (camera["azimuth"] - 0.45 * dx) % 360
            camera["elevation"] = _clamp(camera["elevation"] - 0.35 * dy, -89, 89)
        elif operation == "pan":
            azimuth = math.radians(camera["azimuth"])
            elevation = math.radians(camera["elevation"])
            width = max(_camera_number(payload, "viewport_width_px", 1120), 1.0)
            extent = self.scene.model.stat.extent if camera_extent_m is None else camera_extent_m
            scale = extent * camera["distance_scale"] / width
            camera["pan_x"] = _clamp(camera["pan_x"] + (-dx * math.sin(azimuth)
                                    - dy * math.sin(elevation) * math.cos(azimuth)) * scale, -50, 50)
            camera["pan_y"] = _clamp(camera["pan_y"] + (dx * math.cos(azimuth)
                                    - dy * math.sin(elevation) * math.sin(azimuth)) * scale, -50, 50)
            camera["pan_z"] = _clamp(camera["pan_z"] + dy * math.cos(elevation) * scale, -50, 50)
        elif operation == "zoom":
            delta = _clamp(_camera_number(payload, "delta"), -700, 700)
            camera["distance_scale"] = _clamp(camera["distance_scale"] * math.exp(delta * 0.0012), 0.45, 4)
        else:
            raise ValueError("无效的相机操作。")
        self.camera_revision += 1

    def current_render_scene(self, revision: str) -> PreviewScene:
        if revision == self.preview_revision and self.scene is not None:
            return self.scene
        return self.scene_for_revision(revision)

    def apply_config(self, values: dict, revision: str) -> dict:
        scene = self.scene_for_revision(revision)
        path = scene.config.path
        if not isinstance(values, dict):
            raise ValueError("config 应为 JSON 对象。")
        if values.get("material_library") != scene.config.values["material_library"]:
            raise ValueError("请在配置文件中修改 material_library，再从面板重载。")

        candidate = build_preview_scene(load_preview_config(path, values=values))
        self._persist_scene(candidate, revision, self.active_index)
        return self.describe()

    def _persist_scene(self, candidate: PreviewScene, revision: str, active_index: int | None) -> None:
        path = candidate.config.path
        # Serialize the check and atomic replace across workbench processes sharing this directory.
        with lock_config_directory(path):
            self._check_disk_revision(path, revision)
            save_preview_config(candidate.config)
            saved_revision = config_revision(path)
        self._set_saved_scene(candidate, saved_revision, active_index)

    def scene_for_revision(self, revision: str) -> PreviewScene:
        if self.scene is None:
            raise ConfigConflictError("请先加载配置文件。")
        if revision != self.revision:
            raise ConfigConflictError("工作台配置已更新，请重新读取后再操作。")
        return self.scene

    def _check_disk_revision(self, path: Path, revision: str) -> None:
        try:
            disk_revision = config_revision(path)
        except FileNotFoundError as error:
            raise ConfigConflictError("配置文件已移出配置目录，请重新加载。") from error
        if revision != disk_revision:
            raise ConfigConflictError("配置文件已发生改动，请从文件重载后再保存。")
