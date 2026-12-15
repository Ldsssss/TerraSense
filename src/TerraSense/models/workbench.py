"""Manage the active human, trajectory and playback state."""

from __future__ import annotations
import math
import os
import json
from copy import deepcopy
from pathlib import Path
from time import monotonic
from uuid import uuid4
import mujoco
import numpy as np
from TerraSense.configuration import parse_json_object
from TerraSense.models.human_7link.model import (
    SACRAL_REFERENCE_SITE,
    TORSO_LABELS,
    UPPER_C7_SITE,
    initialize_sensor_aim,
    inspect_human_pose,
    read_human_config,
    reset_human_pose,
    set_human_pose,
    trajectory_forward_direction,
)
from TerraSense.motion.course_gait import prepare_course_walk
from TerraSense.motion.trajectory_archive import (
    example_directory,
    find_trajectory,
    load_trajectory,
    motion_conditions,
    resolve_motion_conditions,
    read_archive_header,
    route_geometry,
    save_trajectory,
    trajectory_directory,
)
from TerraSense.motion.course_pose import WORKBENCH_SOLVER_VERSION, workbench_parameters
from TerraSense.motion.centroidal_course import build_centroidal_scene
from TerraSense.motion.gait import WALK_PARAMETER_LIMITS
from TerraSense.motion.walk_errors import WalkFootprintError, WalkParameterError
from TerraSense.motion.individual_gait import DEFAULT_RATE_LIMITS, SUPPORT_FIELD
from TerraSense.motion.segment_motion import (
    validate_motion_preference,
    SEGMENT_FIELDS,
    prepare_segment_edit,
    resolve_segment_motion,
    resolve_motion,
    validate_segment_motion,
)
from TerraSense.sensors.config import validate_sensor_config, validate_sensor_document
from TerraSense.paths import workbench_config_directory
from TerraSense.configuration import read_config_file
from TerraSense.terrains.config import (
    TerrainPreviewConfig,
    lock_config_directory,
    config_revision,
    read_config_snapshot,
    save_json_config,
)
from TerraSense.terrains.preview import build_terrain_camera, render_preview_frame
from TerraSense.models.workbench_configs import WorkbenchConfigs
from TerraSense.motion.workbench_generation import WalkGeneration
from TerraSense.sensors.workbench_observations import WorkbenchObservations


_GEOMETRY_LABELS = {
    "hip_spacing_m": "髋中心间距",
    "thigh_length_m": "大腿长度",
    "shank_length_m": "小腿长度",
    "foot_length_m": "足长",
    "foot_width_m": "足宽",
    "ankle_to_sole_m": "踝到足底",
    "ankle_to_heel_m": "踝到脚跟",
}
_JOINT_LABELS = {
    "hip_external": "髋外旋",
    "hip_abduction": "髋外展",
    "hip_flexion": "髋屈曲",
    "knee_flexion": "膝屈曲",
    "ankle_dorsiflexion": "踝背屈",
    "ankle_inversion": "足内翻",
}
_INDIVIDUAL_FIELDS = {
    "hip_mean": ("髋平均屈曲", "°"),
    "hip_range": ("髋活动幅度", "°"),
    "ankle_mean": ("踝平均背屈", "°"),
    "knee_touchdown": ("触地膝角", "°"),
    "knee_liftoff": ("离地膝角", "°"),
    "stance_knee_angle": ("支撑期最小膝角", "°"),
    "knee_peak_phase": ("屈膝峰相位", "周期"),
    "pelvis_pitch": ("骨盆平均俯仰", "°"),
    SUPPORT_FIELD: ("双支撑占下一步", "比例"),
}
_RATE_FIELDS = {
    **{f"{key}_rate_deg_s": (label, "°/s") for key, label in _JOINT_LABELS.items()},
    **{f"translation_{axis}_m_s": (f"骨盆平移 {axis.upper()}", "m/s") for axis in "xyz"},
    **{f"rotation_{axis}_rad_s": (f"骨盆旋转 {axis.upper()}", "rad/s") for axis in "xyz"},
}
_SITE_LABELS = {
    "pelvis_ref": "骨盆",
    "left_sole_ref": "左足底",
    "right_sole_ref": "右足底",
    "left_heel_ref": "左脚跟",
    "right_heel_ref": "右脚跟",
    "left_forefoot_ref": "左前掌",
    "right_forefoot_ref": "右前掌",
    SACRAL_REFERENCE_SITE: "骶部参考点",
    UPPER_C7_SITE: "上身 C7 参考点",
}
_WALK_FIELDS = {
    "speed_mps": ("步速", "m/s", 0.001),
    "cadence_spm": ("步频", "步/分钟", 1),
    "step_width_m": ("后跟步宽", "m", 0.001),
    "swing_clearance_m": ("平地／坡道抬脚高度", "m", 0.001),
    "toe_out_deg": ("足尖外展角", "°", 1),
    "heel_lift_deg": ("离地提跟角", "°", 1),
}
_SIDE_LABELS = {"left": "左", "right": "右", "both": "双足", "center": ""}
_TERRAIN_LABELS = {
    "flat": "LG · Level Ground · 平地",
    "slope_up": "RA · Ramp Ascent · 上坡",
    "slope_down": "RD · Ramp Descent · 下坡",
    "stairs_up": "SA · Stair Ascent · 上楼梯",
    "stairs_down": "SD · Stair Descent · 下楼梯",
}


def _physical_fields(config):
    """Numeric model inputs beyond link lengths and the live pose editor."""
    titles = {"pelvis_asis_midpoint_m": "骨盆 ASIS 参考点", "joint_limits_deg": "关节限位",
              "standing_pose_deg": "初始站姿", "sacral_reference_m": "骶部参考点",
              "c7_reference_m": "C7 参考点", "visual_length_m": "躯干显示长度",
              "pitch_limits_deg": "躯干俯仰限位", "mass_kg": "质量", "com_local_m": "质心",
              "inertia_kgm2": "惯量", "pelvis": "骨盆", "upper_body": "上身", "torso": "躯干",
              "left_thigh": "左大腿", "right_thigh": "右大腿", "left_shank": "左小腿",
              "right_shank": "右小腿", "left_foot": "左足", "right_foot": "右足"}
    rows = []
    def visit(parts, value):
        if isinstance(value, dict):
            for key, child in value.items():
                visit([*parts, key], child)
        elif isinstance(value, list):
            for axis, child in enumerate(value):
                visit([*parts, str(axis)], child)
        else:
            path = ".".join(parts)
            unit = next((unit for suffix, unit in (("_kgm2", "kg·m²"), ("_kg", "kg"), ("_deg", "°"), ("_m", "m"))
                         if any(k.endswith(suffix) for k in parts)), "")
            labels = [titles.get(k, _JOINT_LABELS.get(k, k)) for k in parts if k != "inertials"]
            if parts[-1].isdigit():
                axes = ("下限", "上限") if "limits_deg" in path else (
                    ("xx", "yy", "zz", "xy", "xz", "yz") if "inertia_kgm2" in path else ("X", "Y", "Z"))
                labels[-1] = axes[int(parts[-1])]
            rows.append(_field(path, " · ".join(labels), unit, "any", value))
    for key in ("pelvis_asis_midpoint_m", "joint_limits_deg", "standing_pose_deg", "upper_body"):
        visit([key], config[key])
    return rows


def _field(key, label, unit, step, value, low=None, high=None):
    return dict(key=key, label=label, unit=unit, step=step, value=value, min=low, max=high)


def _format_vector(values) -> str:
    return ", ".join(f"{float(value):.4f}" for value in values)


def _read_edit_number(payload: dict) -> float:
    try:
        if type(payload.get("value")) not in (str, int, float):
            raise ValueError
        value = float(payload["value"])
        if not math.isfinite(value):
            raise ValueError
        return value
    except (TypeError, ValueError):
        raise ValueError("请输入有效数字。") from None


def _route_geometry(scene):
    return route_geometry(scene.config.values) if scene is not None else None


class HumanWorkbench(WorkbenchConfigs, WorkbenchObservations):
    def __init__(self, model_dir: Path, walk_path: Path, project_root: Path) -> None:
        self.task_inputs = {}
        self.model_dir = model_dir.resolve()
        self.walk_path = walk_path.resolve()
        self.walk_dir = self.walk_path.parent
        self.project_root = project_root
        self.walk_snapshot, self.walk_file_revision = read_config_snapshot(self.walk_path)
        walk = parse_json_object(self.walk_snapshot)
        self.parameters = validate_motion_preference(walk)
        self.method_id = walk["method_id"]
        self.sensor_dir = Path(os.getenv("TERRASENSE_SENSOR_CONFIG_DIR") or workbench_config_directory("sensors", self.project_root)).resolve()
        self.sensor_config_path = self.sensor_dir / "default.json"
        if not self.sensor_config_path.is_file():
            self.sensor_config_path = self.sensor_dir / "default.jsonc"
        self.sensor_snapshot, self.sensor_file_revision = read_config_snapshot(self.sensor_config_path)
        self.sensor_document = validate_sensor_document(parse_json_object(self.sensor_snapshot))
        self.sensor_config = self.sensor_document["sensors"]
        self.trajectory_path = None
        self.model_id = ""
        self.model_config = None
        self.model_snapshot = None
        self.source_scene = None
        self.model = self.data = None
        self.standing_supported = False
        self.focus = "terrain"
        self.trajectory = None
        self.generation_id = 0
        self.frame_index = 0
        self.play_started = None
        self.playback_speed = 1.0
        self.generated_conditions = None
        self.generated_geometry = None
        self._walk_preflight = None
        self._imu_curve_cache_key = None
        self._imu_curve_cache = None
        self._tof_curve_cache_key = None
        self._tof_curve_cache = None
        self.revision = 0
        self.pose_revision = 0

    def _scene_with_sensor_config(self, scene=None) -> TerrainPreviewConfig:
        scene = self.source_scene if scene is None else scene
        if scene is None:
            raise ValueError("请先加载地形配置。")
        values = json.loads(json.dumps(scene.config.values))
        values["sensors"] = json.loads(json.dumps(self.sensor_config))
        return TerrainPreviewConfig(scene.config.path, values, scene.config.materials)

    def _rebuild_sensor_dependent_model(self) -> None:
        if self.source_scene is None or self.model_config is None:
            return
        previous_frame = self.frame_index
        previous_play_started = self.play_started
        trajectory = self.trajectory
        old_qpos = self.data.qpos.copy() if self.data is not None else None
        self.model, self.data = build_centroidal_scene(
            self._scene_with_sensor_config(), self.model_config, include_preview_sensors=True,
        )
        if old_qpos is not None and len(old_qpos) == self.model.nq:
            self.data.qpos[:] = old_qpos
        if trajectory is not None:
            initial_pose = mujoco.MjData(self.model)
            initial_pose.qpos[:] = trajectory.qpos[0]
            initialize_sensor_aim(
                self.model, initial_pose, self.sensor_config,
                trajectory_forward_direction(self.model, trajectory.qpos),
            )
            self._set_frame(min(previous_frame, len(trajectory.time_s) - 1))
            self.play_started = previous_play_started
        else:
            reset_human_pose(self.model, self.data)
            initialize_sensor_aim(self.model, self.data, self.sensor_config)
        self.standing_supported = inspect_human_pose(self.model, self.data)["standing_supported"]

    def _describe_model_options(self) -> list[dict]:
        options = []
        for name, path in self.available_models().items():
            try:
                label = read_config_file(path).get("label")
            except (OSError, ValueError):
                label = None
            options.append({"value": name, "label": label if isinstance(label, str) and label else name})
        return options

    def _clear_trajectory(self) -> None:
        self.trajectory_path = None
        if self.trajectory is not None:
            self.trajectory = None
            self.play_started = None
            self.frame_index = 0
            reset_human_pose(self.model, self.data)
        self.generated_conditions = None
        self.generated_geometry = None
        self._imu_curve_cache_key = None
        self._imu_curve_cache = None
        self._tof_curve_cache_key = None
        self._tof_curve_cache = None
        self.revision += 1

    def sync_terrain(self, scene) -> None:
        if scene is self.source_scene:
            return
        previous_frame = self.frame_index
        previous_play_started = self.play_started
        preserve_trajectory = (
            self.trajectory is not None
            and self.generated_geometry == _route_geometry(scene)
        )
        if not preserve_trajectory:
            self._clear_trajectory()
        self.source_scene = scene
        self.model = self.data = None
        self.standing_supported = False
        if self.model_config is not None and scene is not None and scene.default_frame is not None:
            self.model, self.data = build_centroidal_scene(
                self._scene_with_sensor_config(scene), self.model_config, include_preview_sensors=True,
            )
            self.standing_supported = inspect_human_pose(self.model, self.data)["standing_supported"]
            if preserve_trajectory:
                initial_pose = mujoco.MjData(self.model)
                initial_pose.qpos[:] = self.trajectory.qpos[0]
                initialize_sensor_aim(
                    self.model, initial_pose, self.sensor_config,
                    trajectory_forward_direction(self.model, self.trajectory.qpos),
                )
                self._set_frame(min(previous_frame, len(self.trajectory.time_s) - 1))
                self.play_started = previous_play_started

    def load_model(self, model_id: str, focus: str = "human") -> None:
        if not isinstance(model_id, str):
            raise ValueError("请选择人体模型。")
        if not model_id:
            self._clear_trajectory()
            self.pose_revision += 1
            self.model_id = ""
            self.model_config = self.model_snapshot = self.model = self.data = None
            self.standing_supported = False
            self.focus = "terrain"
            return
        path = self.available_models().get(model_id)
        if path is None:
            raise ValueError("人体配置文件未找到。")
        raw, file_revision = read_config_snapshot(path)
        config = read_human_config(path, values=parse_json_object(raw))
        model = data = None
        if self.source_scene is not None and self.source_scene.default_frame is not None:
            model, data = build_centroidal_scene(
                self._scene_with_sensor_config(), config, include_preview_sensors=True,
            )
        self._clear_trajectory()
        self.pose_revision += 1
        self.model_file_revision = file_revision
        self.model_id, self.model_snapshot, self.model_config = model_id, raw, config
        self.model, self.data = model, data
        self.standing_supported = model is not None and inspect_human_pose(model, data)["standing_supported"]
        self.focus = "human" if focus == "human" else "terrain"

    def _save_model_edit(self, payload: dict) -> None:
        field = payload.get("key")
        if payload["action"] == "human_geometry" and field not in _GEOMETRY_LABELS:
            raise ValueError("人体尺寸字段无效。")
        path = self.available_models().get(self.model_id)
        if path is None:
            raise ValueError("人体配置已更新，请重新加载模型。")
        raw = parse_json_object(self.model_snapshot)
        if payload["action"] == "human_geometry":
            raw["geometry"][field] = _read_edit_number(payload)
        else:
            choices = {row["key"] for row in _physical_fields(self.model_config)}
            if field not in choices:
                raise ValueError("人体参数字段无效")
            raw.setdefault("pelvis_asis_midpoint_m", self.model_config["pelvis_asis_midpoint_m"].copy())
            parts = field.split(".")
            node = raw
            for key in parts[:-1]:
                node = node[int(key) if isinstance(node, list) else key]
            node[int(parts[-1]) if isinstance(node, list) else parts[-1]] = _read_edit_number(payload)
        config = read_human_config(path, values=raw)
        model, data = build_centroidal_scene(
            self._scene_with_sensor_config(), config, include_preview_sensors=True,
        )
        with lock_config_directory(path):
            if config_revision(path) != self.model_file_revision:
                raise ValueError("人体配置已更新，请重新加载模型。")
            save_json_config(path, raw)
            self.model_snapshot, self.model_file_revision = read_config_snapshot(path)
        self._clear_trajectory()
        self.model_config = config
        self.model, self.data = model, data
        self.standing_supported = inspect_human_pose(model, data)["standing_supported"]

    def _segment_targets(self):
        if self.source_scene is None:
            return None
        return resolve_segment_motion(self.source_scene.config, parse_json_object(self.walk_snapshot))

    def _describe_course_pose_preflight(self) -> dict:
        try:
            targets = self._segment_targets()
            parameters = workbench_parameters(self.parameters, targets)
            pose = mujoco.MjData(self.model)
            reset_human_pose(self.model, pose)
            problem = prepare_course_walk(
                self.model, pose, self.source_scene.config, parameters,
                segment_targets=targets,
            )
        except (ValueError, WalkParameterError, WalkFootprintError) as error:
            return {"status": "rejected", "text": f"预检：{error}"}
        from TerraSense.motion.terrain_step_limits import describe_step_execution
        step_execution = describe_step_execution(problem)
        footstep_plan = problem.footstep_plan or {}
        planned_full_stride_count = sum(
            int(row.get("planned_full_stride_count", 0))
            for row in footstep_plan.get("surface_plans", [])
        )
        terrain_labels = [row["terrain"] for row in self.source_scene.config.values["segments"]]
        return {
            "status": "planned",
            "step_count": len(problem.steps),
            "surface_count": len(problem.geometry.surfaces),
            "planned_full_stride_count": planned_full_stride_count,
            "footstep_plan": footstep_plan,
            "step_execution": step_execution,
            "plan_stair_entries": True,
            "stair_entry_planning_origin": "workbench_new_request",
            "workbench_solver_version": WORKBENCH_SOLVER_VERSION,
            "generation_inputs": ["human_model_parameters", "terrain_route", "motion_preferences"],
            "text": (f"分阶段全身轨迹预检通过 · {' → '.join(terrain_labels)} · "
                     f"{len(problem.steps)} 个规划步 / {planned_full_stride_count} 个完整请求步 · "
                     f"请求步长 {parameters['speed_mps'] * 60.0 / parameters['cadence_spm']:.3f} m · "
                     f"步频 {parameters['cadence_spm']:.1f} 步/分 · "
                     "按人体、路线地形与偏好参数生成；真人数据用于离线拟合和评价 · "
                     "各段步长/步频按分段输入 · 轨迹采样 80 Hz"),
        }

    def _save_walk_edit(self, payload: dict) -> None:
        document = parse_json_object(self.walk_snapshot)
        action = payload["action"]
        parameters = self.parameters.copy()
        if action == "walk_rate_limit":
            key = payload.get("key")
            if not isinstance(key, str) or key not in _RATE_FIELDS:
                raise ValueError("速率上限字段无效。")
            rates = document.setdefault("rate_limits", {})
            if payload.get("value") == "":
                rates.pop(key, None)
            else:
                rates[key] = _read_edit_number(payload)
        elif action in ("walk_segment_parameter", "walk_segment_reset", "walk_individual"):
            rows = self._segment_targets() or []
            row = next((r for r in rows if str(r["segment_id"]) == str(payload.get("segment_id"))), None)
            if row is None:
                raise ValueError("所选运动路段已变更，请重新选择。")
            individual = action == "walk_individual"
            config = document.setdefault("individual", {}) if individual else prepare_segment_edit(document)
            scope = payload.get("scope")
            if scope == "defaults":
                group, entry = config, "defaults"
            elif scope == "terrain":
                group, entry = config.setdefault("terrains", {}), row["terrain_code"]
            elif scope == "segment":
                group, entry = config.setdefault("segments", {}), str(row["segment_id"])
            else:
                raise ValueError("请选择行走参数的作用范围。")
            if action == "walk_segment_reset":
                group.pop(entry, None)
            else:
                key = payload.get("key")
                allowed = _INDIVIDUAL_FIELDS if individual else SEGMENT_FIELDS
                if not isinstance(key, str) or key not in allowed:
                    raise ValueError("分段行走参数无效。")
                if individual and payload.get("value") == "":
                    group.get(entry, {}).pop(key, None)
                    if not group.get(entry):
                        group.pop(entry, None)
                else:
                    group.setdefault(entry, {})[key] = _read_edit_number(payload)
        else:
            key = payload.get("key")
            if not isinstance(key, str) or key not in _WALK_FIELDS:
                raise ValueError("行走参数无效。")
            value = _read_edit_number(payload)
            parameters[key] = value
        document.update(method_id=self.method_id, parameters=parameters)
        if self.source_scene is None:
            parameters = validate_motion_preference(document)
        else:
            parameters, _ = resolve_motion(self.source_scene.config, document)
        document["parameters"] = parameters
        with lock_config_directory(self.walk_path):
            if config_revision(self.walk_path) != self.walk_file_revision:
                raise ValueError("行走配置文件已更新，请重载后再编辑。")
            if document == parse_json_object(self.walk_snapshot):
                return
            save_json_config(self.walk_path, document)
            self.walk_snapshot, self.walk_file_revision = read_config_snapshot(self.walk_path)
        self.parameters = parameters
        self.revision += 1

    def _save_sensor_edit(self, action: str, payload: dict) -> None:
        sensors = json.loads(json.dumps(self.sensor_config))
        if action in ("set_rig_aim_distance", "set_rig_aim_lateral"):
            rig_id = payload.get("rig_id")
            if rig_id not in ("knee", "waist"):
                raise ValueError("传感器组 ID 须为 knee 或 waist。")
            rig = sensors[rig_id]
            value = _read_edit_number(payload)
            field = "aim_distance_m" if action == "set_rig_aim_distance" else "aim_lateral_m"
            rig[field] = value
        else:
            sensor_id = payload.get("sensor_id")
            key = payload.get("key")
            imu_ids = sensors["imus"]
            rig_sensor_ids = {f"{rig_id}_{modality}" for rig_id in ("knee", "waist")
                              for modality in ("rgb", "tof")}
            if sensor_id not in (*imu_ids, *rig_sensor_ids):
                raise ValueError("传感器 ID 无效。")
            if sensor_id in imu_ids:
                target = sensors["imus"][sensor_id]
                rig_id = None
                modality = None
            else:
                rig_id, modality = sensor_id.split("_", 1)
                target = sensors[rig_id][modality]
            raw_value = payload.get("value")
            if key in ("position_m", "euler_deg") and sensor_id != "waist":
                axis = payload.get("axis")
                if type(axis) is not int or axis not in (0, 1, 2):
                    raise ValueError("传感器轴序号须为 0、1 或 2。")
                if key == "euler_deg" and rig_id is not None:
                    if target.get("aim_mode", "distance") != "angle":
                        target["euler_deg"] = self._effective_sensor_euler(rig_id, modality).tolist()
                target[key][axis] = _read_edit_number({"value": raw_value})
                if key == "euler_deg" and rig_id is not None:
                    target["aim_mode"] = "angle"
            elif key == "aim_mode" and rig_id is not None and raw_value in ("angle", "distance"):
                target[key] = raw_value
            elif key == "frequency_hz":
                if type(raw_value) is not int:
                    raise ValueError("传感器采样率须为整数。")
                target[key] = raw_value
            elif key == "resolution_px" and modality == "rgb":
                axis = payload.get("axis")
                if type(axis) is not int or axis not in (0, 1) or type(raw_value) is not int:
                    raise ValueError("RGB 分辨率须为宽、高两个整数。")
                target[key][axis] = raw_value
            elif key == "channels" and sensor_id in imu_ids:
                channel = payload.get("channel")
                if channel not in ("accelerometer", "gyroscope", "euler") or type(raw_value) is not bool:
                    raise ValueError("IMU 显示通道设置无效。")
                target[key][channel] = raw_value
            else:
                raise ValueError("传感器字段无效。")

        previous_sensors = self.sensor_config
        self.sensor_config = validate_sensor_config(sensors)
        try:
            self._rebuild_sensor_dependent_model()
            document = {**self.sensor_document, "sensors": self.sensor_config}
            with lock_config_directory(self.sensor_config_path):
                if config_revision(self.sensor_config_path) != self.sensor_file_revision:
                    raise ValueError("传感器配置文件已更新，请重新加载配置。")
                save_json_config(self.sensor_config_path, document)
                self.sensor_snapshot, self.sensor_file_revision = read_config_snapshot(self.sensor_config_path)
            self.sensor_document = document
        except Exception:
            self.sensor_config = previous_sensors
            self._rebuild_sensor_dependent_model()
            raise
        self.revision += 1

    def source_configs(self):
        values = self.source_scene.config.values
        return {"terrain_json": {key: deepcopy(values[key]) for key in ("material_library", "origin_m", "segments", "environment_ground", "lighting", "rendering") if key in values},
                "human_model_json": parse_json_object(self.model_snapshot),
                "motion_preference_json": parse_json_object(self.walk_snapshot),
                "sensor_config_json": parse_json_object(self.sensor_snapshot)}

    def generation_conditions(self):
        return motion_conditions(self.source_configs())

    def trajectory_options(self):
        options = {f"{prefix}/{path.name}": path for prefix, folder in
                (("examples", example_directory()), ("saved", trajectory_directory()))
                for path in sorted(folder.glob("*.npz"))}
        if self.trajectory_path and self.trajectory_path not in options.values():
            options[f"active/{self.trajectory_path.name}"] = self.trajectory_path
        return options

    def open_trajectory(self, path):
        if self.model is None:
            raise ValueError("请先加载人体和路线。")
        conditions = self.generation_conditions()
        with np.load(path, allow_pickle=False) as archive:
            bound = read_archive_header(archive, explicit=True)
        if bound != conditions:
            self._generate_trajectory()
            return
        self._activate_trajectory(load_trajectory(path), conditions)
        self.trajectory_path = Path(path).resolve()

    def _activate_trajectory(self, trajectory, conditions):
        self._clear_trajectory()
        self.trajectory = trajectory
        self.generation_id += 1
        self.generated_conditions = conditions
        self.generated_geometry = _route_geometry(self.source_scene)
        initial_pose = mujoco.MjData(self.model)
        initial_pose.qpos[:] = trajectory.qpos[0]
        initialize_sensor_aim(self.model, initial_pose, self.sensor_config,
                              trajectory_forward_direction(self.model, trajectory.qpos))
        self._set_frame(0)

    def _describe_segment_motion(self):
        rows = self._segment_targets() or []
        document = parse_json_object(self.walk_snapshot)
        individual = document.get("individual", {})
        source_labels = {"parameters": "全局参数", "defaults": "通用", "terrain": "同类地形", "segment": "本路段"}
        for row in rows:
            terrain_kind = row["terrain"]
            row["label"] = f"{row['segment_index'] + 1}. {_TERRAIN_LABELS[terrain_kind]}"
            row["terrain"] = row.pop("terrain_code")
            overrides = (
                individual.get("defaults", {}),
                individual.get("terrains", {}).get(row["terrain"], {}),
                individual.get("segments", {}).get(str(row["segment_id"]), {}),
            )
            values = {SUPPORT_FIELD: .20}
            origins = {}
            for (scope, settings), changes in zip(row["scopes"].items(), overrides):
                values.update(changes)
                origins.update(dict.fromkeys(changes, source_labels[scope]))
                settings["individual_fields"] = [
                    _field(key, label, unit, None, changes.get(key))
                    | {"source_label": origins.get(key, "共享"), "placeholder": values.get(key, "地形先验")}
                    for key, (label, unit) in _INDIVIDUAL_FIELDS.items()
                ]
                settings["fields"] = [
                    _field(key, label, unit, step, settings["values"][key],
                           *((0.0, None) if key in ("step_length_m", "cadence_spm") else WALK_PARAMETER_LIMITS[key]))
                    | {"source_label": source_labels[settings["sources"][key]]}
                    for key, (label, unit, step) in SEGMENT_FIELDS.items()
                ]
        saved = validate_segment_motion(document)
        all_ids = set(saved.get("segments", {})) | set(individual.get("segments", {}))
        unmatched = sorted(all_ids - {str(r["segment_id"]) for r in rows})
        rates = document.get("rate_limits", {})
        limits = [_field(key, label, unit, None, rates.get(key), 0.)
                  | {"placeholder": DEFAULT_RATE_LIMITS[key]} for key, (label, unit) in _RATE_FIELDS.items()]
        return {"rows": rows, "unmatched_segment_ids": unmatched, "rate_fields": limits}

    def _describe_walk_preflight(self, conditions: dict | None) -> dict:
        if conditions is None:
            return {"status": "pending_inputs", "text": ""}
        if self._walk_preflight is not None and self._walk_preflight[0] == conditions:
            return self._walk_preflight[1]

        result = self._describe_course_pose_preflight()
        self._walk_preflight = conditions, result
        return result

    def prepare_walk_generation(self) -> WalkGeneration | None:
        if self.model is None or self.source_scene is None:
            raise ValueError("请先选择人体模型和地形。")
        sources = self.source_configs()
        conditions, targets = resolve_motion_conditions(sources)
        if self.trajectory is not None and self.generated_conditions == conditions:
            self._set_frame(0)
            self.play_started = None
            self.revision += 1
            return None
        cached = find_trajectory(conditions)
        if cached is not None:
            self._activate_trajectory(load_trajectory(cached), conditions)
            self.trajectory_path = cached.resolve()
            return None
        parameters = conditions["parameters"]
        human_path = self.available_models().get(self.model_id)
        return WalkGeneration(
            conditions, self.pose_revision, self.model, self.source_scene.config, parameters,
            targets, self.project_root, human_path, sources,
        )

    def use_generated_walk(self, request: WalkGeneration, trajectory) -> bool:
        if (self.model is None or request.pose_revision != self.pose_revision
                or request.conditions != self.generation_conditions()):
            return False
        saved_path = save_trajectory(
            trajectory_directory() / f"{uuid4().hex}.npz", trajectory, request.sources, request.conditions,
        )
        self._activate_trajectory(trajectory, request.conditions)
        self.trajectory_path = saved_path
        return True

    def _generate_trajectory(self) -> None:
        request = self.prepare_walk_generation()
        if request is not None:
            self.use_generated_walk(request, request.solve())

    def _set_frame(self, index: int) -> None:
        self.frame_index = index
        self.data.qpos[:] = self.trajectory.qpos[index]
        mujoco.mj_forward(self.model, self.data)

    def advance_playback(self) -> None:
        if self.play_started is None:
            return
        times = self.trajectory.time_s
        elapsed_s = (monotonic() - self.play_started) * self.playback_speed
        index = min(len(times) - 1, max(0, int(np.searchsorted(times, elapsed_s, side="right") - 1)))
        if index != self.frame_index:
            self._set_frame(index)
        if index == len(times) - 1:
            self.play_started = None

    def edit(self, payload: dict) -> None:
        action = payload["action"]
        if action == "human_load":
            self.load_model(payload.get("model_id"))
            return
        if action in ("walk_parameter", "walk_segment_parameter",
                      "walk_segment_reset", "walk_individual", "walk_rate_limit"):
            self._save_walk_edit(payload)
            return
        if action in (
            "set_sensor_field", "set_rig_aim_distance", "set_rig_aim_lateral",
        ):
            self._save_sensor_edit(action, payload)
            return
        if self.model is None:
            raise ValueError("请先加载地形和人体模型。")
        if action in ("human_geometry", "human_physical"):
            self._save_model_edit(payload)
        elif action == "human_focus":
            focus = payload.get("focus")
            if focus not in ("terrain", "human"):
                raise ValueError("请选择地形全景或人体近景。")
            self.focus = focus
        elif action == "human_joint":
            key = payload.get("key")
            if not isinstance(key, str) or key not in inspect_human_pose(self.model, self.data)["joint_angles_deg"]:
                raise ValueError("人体关节字段无效。")
            data = mujoco.MjData(self.model)
            data.qpos[:] = (self.model.qpos0 if self.trajectory is not None else self.data.qpos)
            if self.trajectory is not None:
                reset_human_pose(self.model, data)
            set_human_pose(self.model, data, {key: _read_edit_number(payload)})
            self._clear_trajectory()
            self.pose_revision += 1
            self.data = data
        elif action == "human_reset":
            self._clear_trajectory()
            self.pose_revision += 1
            reset_human_pose(self.model, self.data)
        elif action == "trajectory_load":
            path = self.trajectory_options().get(payload.get("trajectory"))
            if path is None:
                raise ValueError("请选择已有 NPZ 轨迹。")
            self.open_trajectory(path)
        elif action == "walk_generate":
            self._generate_trajectory()
        elif action == "walk_playback_speed":
            value = _read_edit_number(payload)
            tenths = round(value * 10)
            if (not 0.1 <= value <= 3.0 or abs(value * 10 - tenths) > 1e-8):
                raise ValueError("播放速度须按 0.1 倍设置，范围为 0.1–3.0。")
            self.advance_playback()
            was_playing = self.play_started is not None
            self.playback_speed = tenths / 10
            if was_playing:
                time_s = float(self.trajectory.time_s[self.frame_index])
                self.play_started = monotonic() - time_s / self.playback_speed
        elif action in ("walk_play", "walk_pause", "walk_seek"):
            if self.trajectory is None:
                raise ValueError("请先生成行走轨迹。")
            self.advance_playback()
            times = self.trajectory.time_s
            if action == "walk_play":
                if self.frame_index == len(times) - 1:
                    self._set_frame(0)
                self.play_started = monotonic() - float(times[self.frame_index]) / self.playback_speed
            else:
                if action == "walk_seek":
                    value = _read_edit_number({"value": payload.get("time_s")})
                    if not -1e-9 <= value <= times[-1] + 1e-9:
                        raise ValueError("定位时间超出轨迹范围。")
                    index = int(np.argmin(np.abs(times - value)))
                    self._set_frame(index)
                self.play_started = None
        else:
            raise ValueError("人体工作台操作无效。")
        self.revision += 1

    def focus_extent_m(self) -> float | None:
        if self.focus == "human" and self.model is not None:
            geometry = self.model_config["geometry"]
            return 2.2 * (geometry["thigh_length_m"] + geometry["shank_length_m"] + geometry["ankle_to_sole_m"])
        return None

    def build_preview_camera(self, camera: dict) -> mujoco.MjvCamera:
        extent = self.focus_extent_m()
        center = None
        if extent is not None:
            center = self.data.site("pelvis_ref").xpos.copy()
            center[2] -= 0.22 * extent
        return build_terrain_camera(self.model, **camera, lookat_world_m=center, camera_extent_m=extent)

    def render(self, camera: dict) -> bytes:
        return render_preview_frame(self.model, self.data, self.build_preview_camera(camera))

    def frame_revision(self, terrain_revision: str | None) -> str:
        return f"{terrain_revision}:{self.revision}:{self.frame_index}"

    def describe_pose_controls(self, pose=None) -> dict:
        if pose is None and self.model is not None:
            pose = inspect_human_pose(self.model, self.data)
        joint_fields, joint_axes, reference_sites = [], [], []
        if pose is not None:
            for joint in pose["joints"]:
                if joint["id"] in TORSO_LABELS:
                    side, label = "center", TORSO_LABELS[joint["id"]]
                else:
                    side, movement = joint["id"].split("_", 1)
                    label = _JOINT_LABELS[movement]
                joint_fields.append(
                    _field(joint["id"], label, "°", 1, round(joint["angle_deg"], 3),
                           joint["minimum_deg"], joint["maximum_deg"]) | {"side": side}
                )
                joint_axes.append({
                    "label": _SIDE_LABELS[side] + label,
                    "axis_text": _format_vector(joint["axis_world"]),
                    "anchor_text": _format_vector(joint["anchor_world_m"]),
                })
            reference_sites = [
                {"label": label, "position_text": _format_vector(pose["sites"][key]["pos_world_m"])}
                for key, label in _SITE_LABELS.items() if key in pose["sites"]
            ]
        return {"joint_fields": joint_fields, "reference_sites": reference_sites, "joint_axes": joint_axes}

    def describe(self, terrain_revision: str | None) -> dict:
        self.advance_playback()
        panel_configs = self.panel_config_state()
        human = {
            "models": self._describe_model_options(),
            "active_model": self.model_id, "config_label": "",
            "configs": panel_configs["human"],
            "geometry_fields": [], "joint_fields": [], "reference_sites": [], "joint_axes": [],
            "standing_text": "", "focus": self.focus, "ready": self.model is not None,
        }
        if self.model_config is not None:
            human["config_label"] = self._label(self.available_models()[self.model_id])
            human["model_label"] = self.model_config["label"]
        if self.model is not None:
            pose = inspect_human_pose(self.model, self.data)
            human["pose"] = pose
            human["geometry_fields"] = [
                _field(key, label, "m", 0.001, self.model_config["geometry"][key])
                for key, label in _GEOMETRY_LABELS.items()
            ]
            human["physical_fields"] = _physical_fields(self.model_config)
            human.update(self.describe_pose_controls(pose))
            human["standing_text"] = "站姿有水平支撑面" if self.standing_supported else "站姿预览 · 足底下方缺少完整水平支撑面"
        conditions = self.generation_conditions() if self.model is not None and self.source_scene is not None else None
        preflight = self._describe_walk_preflight(conditions)
        walk = {
            "method_id": self.method_id, "config_label": self._label(self.walk_path),
            "configs": panel_configs["walk"],
            "segment_motion": self._describe_segment_motion(),
            "fields": [
                _field(key, label, unit, step, self.parameters[key], *WALK_PARAMETER_LIMITS[key])
                for key, (label, unit, step) in _WALK_FIELDS.items()
            ],
            "can_generate": preflight["status"] == "planned",
            "preflight": preflight,
            "playback_speed": self.playback_speed,
            "pending_generation": self.trajectory is not None and self.generated_conditions != conditions,
            "trajectory": self.describe_playback(),
            "trajectory_options": list(self.trajectory_options()),
        }
        return {
            "human": human, "walk": walk, "sensors": self._sensor_config_for_display(),
            "sensor_target_distances": self.sensor_target_distances(),
            "sensors_config": panel_configs["sensors"],
            "sensor_config_label": self._label(self.sensor_config_path),
            "frame_revision": self.frame_revision(terrain_revision),
        }

    def describe_playback(self) -> dict | None:
        trajectory = self.trajectory
        if trajectory is None:
            return None
        segment = ""
        if trajectory.segment_indices is not None:
            index = int(trajectory.segment_indices[self.frame_index])
            rows = self.source_scene.config.values["segments"]
            if 0 <= index < len(rows):
                segment = f"ID {rows[index]['segment_id']} · {rows[index]['terrain']}"
        return {"generation_id": self.generation_id, "playing": self.play_started is not None,
                "time_s": round(float(trajectory.time_s[self.frame_index]), 5),
                "duration_s": float(trajectory.time_s[-1]), "active_segment": segment}
