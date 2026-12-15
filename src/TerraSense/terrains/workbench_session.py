"""Store the last active terrain workbench session on disk."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from TerraSense.platform_io import relative_reference
from TerraSense.paths import PACKAGE_ROOT
from TerraSense.configuration import parse_json_object


_SCHEMA_VERSION = 1
_CAMERA_PRESETS = {"perspective", "side", "top"}
_CAMERA_LIMITS = {
    "azimuth": (-360.0, 360.0),
    "elevation": (-89.0, 89.0),
    "distance_scale": (0.4, 4.0),
    "pan_x": (-50.0, 50.0),
    "pan_y": (-50.0, 50.0),
    "pan_z": (-50.0, 50.0),
}


@dataclass(frozen=True)
class WorkbenchSessionState:
    config_path: Path
    active_index: int | None
    camera_preset: str
    camera: dict[str, float]
    human_model_id: str = ""
    human_focus: str = "terrain"
    trajectory_path: str = ""
    trajectory_time_s: float = 0.0
    walk_config: str = ""
    sensor_config: str = ""
    manifest: str = ""
    episode_id: str = ""
    inputs: dict = field(default_factory=dict)


def session_reference(path: Path, workspace: Path) -> str:
    path = path.resolve()
    if path.is_relative_to(PACKAGE_ROOT):
        return "package:" + path.relative_to(PACKAGE_ROOT).as_posix()
    return relative_reference(path, workspace)


def session_resource(reference: str, workspace: Path) -> Path:
    if reference.startswith("package:"):
        return PACKAGE_ROOT / reference.removeprefix("package:")
    return workspace / reference


def _validate_session_fields(
    active_index: object, camera_preset: object, camera: object
) -> None:
    if active_index is not None and (type(active_index) is not int or active_index < 0):
        raise ValueError("会话中的路段索引无效。")
    if not isinstance(camera_preset, str) or camera_preset not in _CAMERA_PRESETS:
        raise ValueError("会话中的相机视角无效。")
    if not isinstance(camera, dict) or camera.keys() != _CAMERA_LIMITS.keys():
        raise ValueError("会话中的相机字段无效。")
    for key, (minimum, maximum) in _CAMERA_LIMITS.items():
        value = camera[key]
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            raise ValueError(f"会话中的相机参数 {key} 超出范围。")


def load_workbench_session(path: Path, project_root: Path) -> WorkbenchSessionState | None:
    """Load a usable session, treating missing or outdated cache data as absent."""
    try:
        payload = parse_json_object(path.read_bytes())
        version = payload.get("schema_version")
        if type(version) is not int or version != _SCHEMA_VERSION:
            return None
        config_reference = payload.get("config_path")
        if not isinstance(config_reference, str) or not config_reference:
            return None
        relative_path = Path(config_reference)
        if relative_path.is_absolute():
            return None
        config_path = project_root / relative_path
        config_path = config_path.resolve(strict=True)
        if not config_path.is_file():
            return None

        active_index = payload["active_index"]
        camera_preset = payload["camera_preset"]
        camera = payload["camera"]
        _validate_session_fields(active_index, camera_preset, camera)
        human_model_id = payload.get("human_model_id", "")
        human_focus = payload.get("human_focus", "terrain")
        return WorkbenchSessionState(
            config_path, active_index, camera_preset, {key: float(value) for key, value in camera.items()},
            human_model_id if isinstance(human_model_id, str) else "",
            human_focus if human_focus in ("human", "terrain") else "terrain",
            str(payload.get("trajectory_path", "")), float(payload.get("trajectory_time_s", 0)),
            str(payload.get("walk_config", "")), str(payload.get("sensor_config", "")),
            str(payload.get("manifest", "")), str(payload.get("episode_id", "")), payload.get("inputs", {}),
        )
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def save_workbench_session(path: Path, project_root: Path, state: WorkbenchSessionState) -> None:
    """Atomically replace the session, identifying the config relative to the project."""
    _validate_session_fields(state.active_index, state.camera_preset, state.camera)
    config_path = project_root / state.config_path
    payload = {
        "schema_version": _SCHEMA_VERSION,
        "config_path": Path(relative_reference(config_path, project_root)).as_posix(),
        "active_index": state.active_index,
        "camera_preset": state.camera_preset,
        "camera": state.camera,
        "human_model_id": state.human_model_id,
        "human_focus": state.human_focus,
        "trajectory_path": state.trajectory_path, "trajectory_time_s": state.trajectory_time_s,
        "walk_config": state.walk_config, "sensor_config": state.sensor_config,
        "manifest": state.manifest, "episode_id": state.episode_id, "inputs": state.inputs,
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(encoded)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
