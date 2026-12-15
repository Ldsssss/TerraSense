"""Build, pose and inspect the Rajagopal 2016 model with its pitching torso."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np

from TerraSense.terrains.collision import sample_surface_height
from TerraSense.configuration import read_config_file
from TerraSense.terrains.config import (
    TerrainPreviewConfig,
)
from TerraSense.terrains.course import CourseSurface, build_course_layout, build_course_scene_xml


UPPER_BODY_CONFIG = Path(__file__).with_name("upper_body_pitch.json")
DEFAULT_HUMAN_CONFIG = UPPER_BODY_CONFIG
SIDES = ("left", "right")
DEFAULT_ASIS_MIDPOINT_M = (0.06580647, 0.0, 0.0965716)
ASIS_MIDPOINT_SITE = "pelvis_asis_ref"
UPPER_BODY_PITCH_JOINT = "upper_body_pitch"
TORSO_LABELS = {UPPER_BODY_PITCH_JOINT: "上身俯仰", "upper_body_roll": "上身侧倾", "upper_body_yaw": "上身旋转"}
SACRAL_REFERENCE_SITE = "sacral_reference"
UPPER_C7_SITE = "upper_c7_ref"

# Co-located hinge order in the MJCF. Right axes mirror the signed actions.
_JOINTS = {
    "hip_external": ("髋外旋", (0, 0, 1), -1),
    "hip_abduction": ("髋外展", (1, 0, 0), -1),
    "hip_flexion": ("髋屈曲", (0, -1, 0), 1),
    "knee_flexion": ("膝屈曲", (0, 1, 0), 1),
    "ankle_dorsiflexion": ("踝背屈", (0, -1, 0), 1),
    "ankle_inversion": ("足内翻", (-1, 0, 0), -1),
}
JOINT_IDS = tuple(f"{side}_{name}" for side in SIDES for name in _JOINTS)
SITE_IDS = ("pelvis_ref",) + tuple(
    f"{side}_{name}_ref" for side in SIDES for name in ("sole", "heel", "forefoot", "ankle")
)

GEOMETRY_FIELDS = (
    "hip_spacing_m", "thigh_length_m", "shank_length_m", "foot_length_m", "foot_width_m",
    "ankle_to_sole_m", "ankle_to_heel_m",
)
_CONFIG_FIELDS = {"label", "source", "geometry", "joint_limits_deg", "standing_pose_deg", "upper_body"}
_UPPER_BODY_FIELDS = {"sacral_reference_m", "c7_reference_m", "visual_length_m", "pitch_limits_deg", "inertials"}
_INERTIAL_BODY_NAMES = ("pelvis", "upper_body") + tuple(
    f"{side}_{part}" for side in SIDES for part in ("thigh", "shank", "foot")
)
_STANDING_KEY = "human_standing"
_SUPPORT_TOLERANCE_M = 2e-5


def _read_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} 需要填写有限数值")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} 需要填写有限数值") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} 需要填写有限数值")
    return number


def _check_fields(value: object, fields: set[str], label: str) -> None:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{label} 需要包含字段 {', '.join(sorted(fields))}")


def _read_joint_limits(values: object, label: str) -> list[float]:
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{label}需要填写最小和最大角度")
    lo, hi = (_read_number(angle, f"{label}限位") for angle in values)
    if not -180 <= lo <= 0 <= hi <= 180 or lo == hi:
        raise ValueError(f"{label}的限位需要包含中性角度 0°，有效范围为 ±180°")
    return [lo, hi]


def _read_upper_body_config(config: dict) -> None:
    _check_fields(config, _UPPER_BODY_FIELDS, "upper_body")
    for name in ("sacral_reference_m", "c7_reference_m"):
        config[name] = _read_pose_vector(config[name], 3, f"upper_body.{name}").tolist()
    config["visual_length_m"] = _read_number(config["visual_length_m"], "上身可视杆长度")
    if config["visual_length_m"] <= 0:
        raise ValueError("上身可视杆长度需要大于零")
    config["pitch_limits_deg"] = _read_joint_limits(config["pitch_limits_deg"], "上身俯仰")
    inertials = config["inertials"]
    _check_fields(inertials, set(_INERTIAL_BODY_NAMES), "upper_body.inertials")
    for name, values in inertials.items():
        _check_fields(values, {"mass_kg", "com_local_m", "inertia_kgm2"}, name)
        values["mass_kg"] = _read_number(values["mass_kg"], f"{name}.mass_kg")
        if values["mass_kg"] <= 0:
            raise ValueError(f"{name}.mass_kg 需要大于零")
        values["com_local_m"] = _read_pose_vector(values["com_local_m"], 3, f"{name}.com_local_m").tolist()
        inertia = _read_pose_vector(values["inertia_kgm2"], 6, f"{name}.inertia_kgm2")
        xx, yy, zz, xy, xz, yz = inertia
        moments = np.linalg.eigvalsh(np.array(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz))))
        if moments[0] <= 0 or moments[-1] > moments[0] + moments[1]:
            raise ValueError(f"{name}.inertia_kgm2 需要满足正定与主惯量三角条件")
        values["inertia_kgm2"] = inertia.tolist()


def read_human_config(path: Path = DEFAULT_HUMAN_CONFIG, *, values: dict | None = None) -> dict:
    """Load a dedicated human JSON file or validate a draft to be written there."""
    if values is None:
        try:
            values = read_config_file(path)
        except (OSError, ValueError) as error:
            raise ValueError(f"人体配置读取失败 {path}: {error}") from error
    else:
        values = deepcopy(values)
    optional_fields = {"pelvis_asis_midpoint_m"} & values.keys() if isinstance(values, dict) else set()
    _check_fields(values, _CONFIG_FIELDS | optional_fields, "人体配置")
    if not isinstance(values["label"], str) or not values["label"].strip():
        raise ValueError("人体配置 label 需要填写名称")
    if not isinstance(values["source"], dict):
        raise ValueError("人体配置 source 需要使用 JSON 对象")
    values.setdefault("pelvis_asis_midpoint_m", list(DEFAULT_ASIS_MIDPOINT_M))
    offset_m = values["pelvis_asis_midpoint_m"]
    if not isinstance(offset_m, list) or len(offset_m) != 3:
        raise ValueError("骨盆 ASIS 中点需要提供三个局部坐标值")
    values["pelvis_asis_midpoint_m"] = [_read_number(value, "骨盆 ASIS 中点") for value in offset_m]

    geometry = values["geometry"]
    _check_fields(geometry, set(GEOMETRY_FIELDS), "geometry")
    for field in GEOMETRY_FIELDS:
        geometry[field] = _read_number(geometry[field], f"geometry.{field}")
        if geometry[field] <= 0:
            raise ValueError(f"geometry.{field} 需要大于零")
    if geometry["ankle_to_heel_m"] >= geometry["foot_length_m"]:
        raise ValueError("踝到脚跟距离需要小于足长")

    limits = values["joint_limits_deg"]
    pose = values["standing_pose_deg"]
    _check_fields(limits, set(_JOINTS), "joint_limits_deg")
    _check_fields(pose, set(_JOINTS), "standing_pose_deg")
    for name, (label, _, _) in _JOINTS.items():
        limits[name] = _read_joint_limits(limits[name], label)
        lo, hi = limits[name]
        pose[name] = _read_number(pose[name], f"{label}站姿")
        if not lo <= pose[name] <= hi:
            raise ValueError(f"{label}站姿角度超出 {lo:g}° 至 {hi:g}°")
    _read_upper_body_config(values["upper_body"])
    return values


def _as_xml(values) -> str:
    return " ".join(map(str, values))


def _add_joint(body: ET.Element, side: str, name: str, human: dict) -> None:
    _, left_axis, mirror = _JOINTS[name]
    axis = left_axis if side == "left" else tuple(component * mirror for component in left_axis)
    ET.SubElement(
        body, "joint", name=f"{side}_{name}", type="hinge", pos="0 0 0",
        axis=_as_xml(axis), limited="true", range=_as_xml(human["joint_limits_deg"][name]),
    )


def _add_marker(body: ET.Element, name: str, pos_m: tuple, radius_m: float, rgba: str) -> None:
    ET.SubElement(
        body, "site", name=name, type="sphere", pos=_as_xml(pos_m), size=str(radius_m),
        rgba=rgba, group="2",
    )


def _add_leg(pelvis: ET.Element, side: str, human: dict) -> None:
    dims = human["geometry"]
    thigh_m, shank_m = dims["thigh_length_m"], dims["shank_length_m"]
    width_m, length_m = dims["foot_width_m"], dims["foot_length_m"]
    sole_m, heel_m = dims["ankle_to_sole_m"], dims["ankle_to_heel_m"]
    y_sign = 1 if side == "left" else -1
    rgba = "0.3 0.73 0.68 1" if side == "left" else "0.89 0.56 0.32 1"
    shape = dict(rgba=rgba, group="1", contype="1", conaffinity="1")
    marker_m = min(0.012, width_m * 0.12)

    thigh = ET.SubElement(pelvis, "body", name=f"{side}_thigh", pos=f"0 {y_sign * dims['hip_spacing_m'] / 2} 0")
    for name in ("hip_external", "hip_abduction", "hip_flexion"):
        _add_joint(thigh, side, name, human)
    thigh_r_m = min(width_m * 0.44, thigh_m * 0.2, dims["hip_spacing_m"] * 0.4)
    ET.SubElement(
        thigh, "geom", name=f"{side}_thigh_geom", type="capsule", size=str(thigh_r_m),
        fromto=f"0 0 {-thigh_r_m} 0 0 {-thigh_m + thigh_r_m}", **shape,
    )

    shank = ET.SubElement(thigh, "body", name=f"{side}_shank", pos=f"0 0 {-thigh_m}")
    _add_joint(shank, side, "knee_flexion", human)
    shank_r_m = min(width_m * 0.32, shank_m * 0.18)
    ET.SubElement(
        shank, "geom", name=f"{side}_shank_geom", type="capsule", size=str(shank_r_m),
        fromto=f"0 0 {-shank_r_m} 0 0 {-shank_m + shank_r_m}", **shape,
    )

    foot = ET.SubElement(shank, "body", name=f"{side}_foot", pos=f"0 0 {-shank_m}")
    for name in ("ankle_dorsiflexion", "ankle_inversion"):
        _add_joint(foot, side, name, human)
    center_x_m = length_m / 2.0 - heel_m
    ET.SubElement(
        foot, "geom", name=f"{side}_foot_geom", type="box",
        size=_as_xml((length_m / 2.0, width_m / 2.0, sole_m / 2.0)), pos=f"{center_x_m} 0 {-sole_m / 2}",
        **shape,
    )
    _add_marker(foot, f"{side}_ankle_ref", (0, 0, 0), marker_m, "0.81 0.92 0.99 1")
    _add_marker(foot, f"{side}_sole_ref", (center_x_m, 0, -sole_m), marker_m, "0.81 0.92 0.99 1")
    _add_marker(foot, f"{side}_heel_ref", (-heel_m, 0, -sole_m), marker_m, "0.39 0.65 0.99 1")
    _add_marker(foot, f"{side}_forefoot_ref", (length_m - heel_m, 0, -sole_m), marker_m, "0.98 0.82 0.42 1")


def _add_upper_body(pelvis: ET.Element, config: dict) -> None:
    sacral_m = config["sacral_reference_m"]
    _add_marker(pelvis, SACRAL_REFERENCE_SITE, tuple(sacral_m), 0.009, "0.71 0.79 0.97 1")
    body = ET.SubElement(pelvis, "body", name="upper_body", pos=_as_xml(sacral_m))
    ET.SubElement(body, "joint", name=UPPER_BODY_PITCH_JOINT, type="hinge", axis="0 1 0",
                  limited="true", range=_as_xml(config["pitch_limits_deg"]))
    ET.SubElement(
        body, "geom", name="upper_body_vis", type="capsule", fromto=f"0 0 0 0 0 {config['visual_length_m']}",
        size="0.035", rgba="0.35 0.62 0.8 1", contype="0", conaffinity="0", group="2", mass="0",
    )
    _add_marker(body, UPPER_C7_SITE, tuple(config["c7_reference_m"]), 0.009, "0.97 0.80 0.47 1")

    for link in pelvis.iter("body"):
        values = config["inertials"][link.get("name")]
        ET.SubElement(link, "inertial", mass=str(values["mass_kg"]), pos=_as_xml(values["com_local_m"]),
                      fullinertia=_as_xml(values["inertia_kgm2"]))


def _sensor_rotation_xyz_deg(euler_deg) -> np.ndarray:
    roll, pitch, yaw = np.radians(np.asarray(euler_deg, dtype=float))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array((
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    ))


def _rotation_z_deg(angle_deg: float) -> np.ndarray:
    angle_rad = math.radians(angle_deg)
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))


def _matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array((
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ))
    else:
        diagonal = np.diag(rotation)
        axis = int(np.argmax(diagonal))
        if axis == 0:
            scale = math.sqrt(max(0.0, 1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])) * 2.0
            quaternion = np.array((
                (rotation[2, 1] - rotation[1, 2]) / scale,
                0.25 * scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
            ))
        elif axis == 1:
            scale = math.sqrt(max(0.0, 1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])) * 2.0
            quaternion = np.array((
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[0, 1] + rotation[1, 0]) / scale,
                0.25 * scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
            ))
        else:
            scale = math.sqrt(max(0.0, 1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])) * 2.0
            quaternion = np.array((
                (rotation[1, 0] - rotation[0, 1]) / scale,
                (rotation[0, 2] + rotation[2, 0]) / scale,
                (rotation[1, 2] + rotation[2, 1]) / scale,
                0.25 * scale,
            ))
    return quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)


def initialize_sensor_aim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sensor_config: dict,
    forward_world: np.ndarray | tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> None:
    """Initialize knee terrain aim and a one-time route-terrain target for the waist rig."""
    forward = np.asarray(forward_world, dtype=float).reshape(3).copy()
    forward[2] = 0.0
    forward_norm = float(np.linalg.norm(forward))
    if forward_norm <= 1e-10:
        forward[:] = (1.0, 0.0, 0.0)
    else:
        forward /= forward_norm
    lateral = np.cross(np.array((0.0, 0.0, 1.0)), forward)
    mujoco.mj_forward(model, data)
    pelvis_id = model.body("pelvis").id
    midline_position = data.xpos[pelvis_id].copy()
    reference_up = np.array((0.0, 0.0, 1.0))
    lateral_up = np.cross(reference_up, forward)
    lateral_norm = float(np.linalg.norm(lateral_up))
    if lateral_norm <= 1e-10:
        lateral_up = np.array((0.0, 1.0, 0.0))
    else:
        lateral_up /= lateral_norm

    for rig_id in ("knee", "waist"):
        rig = sensor_config[rig_id]
        anchor_id = model.body(rig["anchor_body"]).id
        anchor_position = data.xpos[anchor_id].copy()
        anchor_rotation = data.xmat[anchor_id].reshape(3, 3)
        target_xy = (
            midline_position[:2]
            + float(rig["aim_distance_m"]) * forward[:2]
            + float(rig["aim_lateral_m"]) * lateral[:2]
        )
        ceiling_m = max(
            float(model.stat.center[2]), float(anchor_position[2]), float(midline_position[2]),
        ) + float(model.stat.extent) + 1.0
        target_height_m, _ = sample_surface_height(
            model, data, target_xy[0], target_xy[1], ceiling_m,
        )
        target_position = np.array((
            target_xy[0], target_xy[1],
            midline_position[2] if target_height_m is None else target_height_m,
        ))

        def aim_rotation(sensor: dict, sensor_origin: np.ndarray, *, rgb_camera: bool) -> np.ndarray:
            if sensor["aim_mode"] == "angle":
                return _sensor_rotation_xyz_deg(sensor["euler_deg"])
            direction = target_position - sensor_origin
            direction_norm = float(np.linalg.norm(direction))
            direction = forward.copy() if direction_norm <= 1e-10 else direction / direction_norm
            camera_back = -direction
            right = np.cross(lateral_up, camera_back)
            right_norm = float(np.linalg.norm(right))
            if right_norm <= 1e-10:
                right = np.cross(reference_up, camera_back)
                right_norm = float(np.linalg.norm(right))
            right /= max(right_norm, 1e-12)
            up = np.cross(camera_back, right)
            up /= max(float(np.linalg.norm(up)), 1e-12)
            automatic_rotation = np.column_stack((right, up, camera_back))
            if rgb_camera:
                automatic_rotation = automatic_rotation @ _rotation_z_deg(-90.0)
            return anchor_rotation.T @ automatic_rotation

        rgb = rig["rgb"]
        rgb_origin = anchor_position + anchor_rotation @ np.asarray(rgb["position_m"], dtype=float)
        rgb_local_rotation = aim_rotation(rgb, rgb_origin, rgb_camera=True)
        camera_id = model.camera(f"sensor_{rig_id}_rgb_camera").id
        model.cam_quat[camera_id] = _matrix_to_quaternion_wxyz(rgb_local_rotation)

        tof = rig["tof"]
        tof_origin = anchor_position + anchor_rotation @ np.asarray(tof["position_m"], dtype=float)
        tof_local_sensor_rotation = aim_rotation(tof, tof_origin, rgb_camera=False)
        site_axes_from_sensor = np.diag((1.0, -1.0, -1.0))
        site_id = model.site(f"sensor_{rig_id}_tof_site").id
        model.site_quat[site_id] = _matrix_to_quaternion_wxyz(
            tof_local_sensor_rotation @ site_axes_from_sensor,
        )
    mujoco.mj_forward(model, data)


def trajectory_forward_direction(model: mujoco.MjModel, qpos_trajectory: np.ndarray) -> np.ndarray:
    """Get the initial course direction from horizontal pelvis displacement."""
    poses = np.asarray(qpos_trajectory, dtype=float)
    if poses.ndim == 2 and len(poses) >= 2:
        address = int(model.joint("pelvis_root").qposadr[0])
        net_displacement = poses[-1, address:address + 2] - poses[0, address:address + 2]
        net_length = float(np.linalg.norm(net_displacement))
        if net_length > 1e-8:
            return np.array((net_displacement[0], net_displacement[1], 0.0)) / net_length
        displacements = np.diff(poses[:, address:address + 2], axis=0)
        moving = np.flatnonzero(np.linalg.norm(displacements, axis=1) > 1e-8)
        if len(moving):
            displacement = displacements[moving[0]]
            return np.array((displacement[0], displacement[1], 0.0)) / np.linalg.norm(displacement)
    return np.array((1.0, 0.0, 0.0))


def _add_preview_sensors(root: ET.Element, terrain: TerrainPreviewConfig) -> None:
    sensors = terrain.values["sensors"]
    sensor_section = root.find("sensor")
    if sensor_section is None:
        sensor_section = ET.Element("sensor")
        keyframe = root.find("keyframe")
        insert_at = list(root).index(keyframe) if keyframe is not None else len(root)
        root.insert(insert_at, sensor_section)
    for rig_id in ("knee", "waist"):
        rig = sensors[rig_id]
        anchor = root.find(f".//body[@name='{rig['anchor_body'] }']")
        if anchor is None:
            raise ValueError(f"{rig_id} 传感器安装基准 {rig['anchor_body']} 对应的身体段不存在。")
        rgb = rig["rgb"]
        camera_rotation = _sensor_rotation_xyz_deg(rgb["euler_deg"])
        camera_xyaxes = np.concatenate((camera_rotation[:, 0], camera_rotation[:, 1]))
        ET.SubElement(
            anchor, "camera", name=f"sensor_{rig_id}_rgb_camera", pos=_as_xml(rgb["position_m"]),
            xyaxes=_as_xml(camera_xyaxes), fovy="45",
        )

        tof = rig["tof"]
        tof_rotation = _sensor_rotation_xyz_deg(tof["euler_deg"])
        tof_xyaxes = np.concatenate((tof_rotation[:, 0], -tof_rotation[:, 1]))
        site = ET.SubElement(
            anchor, "site", name=f"sensor_{rig_id}_tof_site", pos=_as_xml(tof["position_m"]),
            xyaxes=_as_xml(tof_xyaxes), size="0.004", rgba="0 0 0 0", group="3",
        )
        ET.SubElement(sensor_section, "rangefinder", name=f"sensor_{rig_id}_tof", site=site.get("name"))


def _build_human_xml(
    terrain: TerrainPreviewConfig, human: dict, *, include_preview_sensors: bool = False, three_axis_torso: bool = False,
) -> tuple[str, dict[str, bytes]]:
    xml, assets = build_course_scene_xml(terrain)
    root = ET.fromstring(xml)
    pelvis = ET.SubElement(root.find("worldbody"), "body", name="pelvis")
    dims = human["geometry"]
    hip_half_m = dims["hip_spacing_m"] / 2.0
    pelvis_height_m = dims["thigh_length_m"] * 0.17
    ET.SubElement(pelvis, "freejoint", name="pelvis_root")
    ET.SubElement(
        pelvis, "geom", name="pelvis_geom", type="ellipsoid",
        size=_as_xml((dims["thigh_length_m"] * 0.18, hip_half_m * 1.32, pelvis_height_m)),
        pos=f"{-dims['thigh_length_m'] * 0.05} 0 {pelvis_height_m * 0.32}",
        group="1", rgba="0.61 0.68 0.76 1",
    )
    _add_marker(pelvis, "pelvis_ref", (0, 0, 0), min(0.017, hip_half_m * 0.24), "0.88 0.92 1 1")
    _add_marker(pelvis, ASIS_MIDPOINT_SITE, tuple(human["pelvis_asis_midpoint_m"]), 0.006, "0 0 0 0")
    for side in SIDES:
        _add_leg(pelvis, side, human)
    _add_upper_body(pelvis, human["upper_body"])
    if three_axis_torso:
        upper = pelvis.find("body[@name='upper_body']")
        for index, (name, axis) in enumerate((("upper_body_roll", "1 0 0"), ("upper_body_yaw", "0 0 1")), 1):
            upper.insert(index, ET.Element("joint", name=name, axis=axis, type="hinge", limited="true", range="-90 90"))
    if include_preview_sensors:
        _add_preview_sensors(root, terrain)
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name=_STANDING_KEY)
    return ET.tostring(root, encoding="unicode"), assets


def _get_qpos_offset(model: mujoco.MjModel, joint_id: str) -> int:
    return int(model.joint(joint_id).qposadr[0])


def _has_upper_body_pitch(model: mujoco.MjModel) -> bool:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, UPPER_BODY_PITCH_JOINT) >= 0


def set_human_pose(
    model: mujoco.MjModel, data: mujoco.MjData, angles_deg: dict[str, float], root_pose: dict | None = None,
) -> None:
    """Validate a complete or partial pose before updating MuJoCo kinematics."""
    joint_ids = JOINT_IDS + tuple(name for name in TORSO_LABELS
                                  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0)
    if not isinstance(angles_deg, dict) or set(angles_deg).difference(joint_ids):
        raise ValueError("joint_angles_deg 需要使用已登记关节 ID")
    qpos = data.qpos.copy()
    if root_pose is not None:
        _check_fields(root_pose, {"pos_world_m", "quat_world_wxyz"}, "root_pose")
        pos_m = _read_pose_vector(root_pose["pos_world_m"], 3, "root_pose.pos_world_m")
        quat = _read_pose_vector(root_pose["quat_world_wxyz"], 4, "root_pose.quat_world_wxyz")
        norm = math.hypot(*quat)
        if norm < 1e-12 or not math.isfinite(norm):
            raise ValueError("骨盆四元数需要提供有效姿态")
        root_start = _get_qpos_offset(model, "pelvis_root")
        qpos[root_start:root_start + 3] = pos_m
        qpos[root_start + 3:root_start + 7] = quat / norm
    for joint_id, value in angles_deg.items():
        joint = model.joint(joint_id)
        angle_deg = _read_number(value, joint_id)
        lo_deg, hi_deg = np.rad2deg(joint.range)
        if not lo_deg - 1e-9 <= angle_deg <= hi_deg + 1e-9:
            raise ValueError(f"{joint_id} 超出 {lo_deg:g}° 至 {hi_deg:g}°")
        qpos[int(joint.qposadr[0])] = math.radians(min(hi_deg, max(lo_deg, angle_deg)))

    data.qpos[:] = qpos
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _read_pose_vector(value: object, size: int, field: str) -> np.ndarray:
    if isinstance(value, np.ndarray) and value.shape != (size,):
        raise ValueError(f"{field} 需要提供 {size} 个分量")
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != size:
        raise ValueError(f"{field} 需要提供 {size} 个分量")
    return np.array([_read_number(component, field) for component in value])


def _get_sole_corners(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    corners = []
    for side in SIDES:
        geom = data.geom(f"{side}_foot_geom")
        half_x_m, half_y_m, half_z_m = model.geom(f"{side}_foot_geom").size
        local_m = np.array([
            [-half_x_m, -half_y_m, -half_z_m], [-half_x_m, half_y_m, -half_z_m],
            [half_x_m, -half_y_m, -half_z_m], [half_x_m, half_y_m, -half_z_m],
        ])
        corners.extend(local_m @ geom.xmat.reshape(3, 3).T + geom.xpos)
    return np.array(corners)


def _list_support_surfaces(terrain: TerrainPreviewConfig) -> tuple[float, list[tuple[CourseSurface, float]]]:
    return terrain.values["origin_m"][1], [
        (surface, segment.width_m) for segment in build_course_layout(terrain) for surface in segment.surfaces
    ]


def _place_standing_pose(model: mujoco.MjModel, data: mujoco.MjData, terrain: TerrainPreviewConfig, human: dict) -> None:
    set_human_pose(model, data, {
        f"{side}_{name}": angle_deg for side in SIDES for name, angle_deg in human["standing_pose_deg"].items()
    })
    pos_m = _get_standing_position(terrain, _get_sole_corners(model, data))
    set_human_pose(model, data, {}, {"pos_world_m": pos_m, "quat_world_wxyz": [1, 0, 0, 0]})
    model.key(_STANDING_KEY).qpos[:] = data.qpos


def _get_standing_position(terrain: TerrainPreviewConfig, corners: np.ndarray) -> list[float]:
    min_x_m, min_y_m, min_z_m = corners.min(axis=0)
    max_x_m, max_y_m, _ = corners.max(axis=0)
    center_y_m, surfaces = _list_support_surfaces(terrain)
    margin_m = 0.01
    needed_width_m = 2 * (max(abs(min_y_m), abs(max_y_m)) + margin_m)
    for surface, width_m in surfaces:
        lo_m = surface.start_x_m - min_x_m + margin_m
        hi_m = surface.end_x_m - max_x_m - margin_m
        if lo_m <= hi_m and width_m >= needed_width_m and surface.start_z_m == surface.end_z_m:
            return [lo_m + min(0.05, (hi_m - lo_m) / 2.0), center_y_m, surface.start_z_m - min_z_m]
    if not surfaces:
        root_x_m, _, start_z_m = terrain.values["origin_m"]
        return [root_x_m, center_y_m, start_z_m - min_z_m]
    first, _ = surfaces[0]
    root_x_m = first.start_x_m + min(0.1, (first.end_x_m - first.start_x_m) / 2.0)
    top_heights_m = [
        max(surface.height_at(max(surface.start_x_m, root_x_m + min_x_m)),
            surface.height_at(min(surface.end_x_m, root_x_m + max_x_m)))
        for surface, _ in surfaces
        if root_x_m + min_x_m <= surface.end_x_m and root_x_m + max_x_m >= surface.start_x_m
    ]
    return [root_x_m, center_y_m, max(top_heights_m, default=first.start_z_m) - min_z_m]


def build_human_scene(
    terrain: TerrainPreviewConfig, human: dict, *, include_preview_sensors: bool = False, three_axis_torso: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the terrain and human together, then initialize the standing pose."""
    human = read_human_config(values=human)
    xml, assets = _build_human_xml(terrain, human, include_preview_sensors=include_preview_sensors, three_axis_torso=three_axis_torso)
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    data = mujoco.MjData(model)
    _place_standing_pose(model, data, terrain, human)
    if include_preview_sensors:
        initialize_sensor_aim(model, data, terrain.values["sensors"])
    return model, data


def reset_human_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Restore the configured standing position, joint angles and zero velocities."""
    mujoco.mj_resetDataKeyframe(model, data, model.key(_STANDING_KEY).id)
    mujoco.mj_forward(model, data)


def _inspect_standing_support(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    corners = _get_sole_corners(model, data)
    if np.ptp(corners[:, 2]) > _SUPPORT_TOLERANCE_M:
        return False
    ceiling_m = max(float(corners[:, 2].max()), float(model.stat.center[2] + model.stat.extent)) + 1.0
    for x_m, y_m, z_m in corners:
        height_m, _ = sample_surface_height(model, data, x_m, y_m, ceiling_m)
        if height_m is None or abs(height_m - z_m) > _SUPPORT_TOLERANCE_M:
            return False
    return True


def inspect_human_pose(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Return measured angles, centers, world axes and named reference poses."""
    joints = []
    sites = {}
    joint_labels = [(f"{side}_{name}", label, side)
                    for side in SIDES for name, (label, _, _) in _JOINTS.items()]
    site_ids = SITE_IDS
    if _has_upper_body_pitch(model):
        joint_labels.extend((name, label, "center") for name, label in TORSO_LABELS.items()
                            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0)
        site_ids += (SACRAL_REFERENCE_SITE, UPPER_C7_SITE)
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ASIS_MIDPOINT_SITE) >= 0:
        site_ids += (ASIS_MIDPOINT_SITE,)
    for joint_id, label, side in joint_labels:
        spec, state = model.joint(joint_id), data.joint(joint_id)
        lo_deg, hi_deg = np.rad2deg(spec.range)
        joints.append({
            "id": joint_id, "label": label, "side": side, "angle_deg": math.degrees(state.qpos[0]),
            "minimum_deg": float(lo_deg), "maximum_deg": float(hi_deg),
            "axis_world": state.xaxis.tolist(), "anchor_world_m": state.xanchor.tolist(),
        })
    for site_id in site_ids:
        state = data.site(site_id)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, state.xmat)
        sites[site_id] = {"pos_world_m": state.xpos.tolist(), "quat_world_wxyz": quat.tolist()}
    root_start = _get_qpos_offset(model, "pelvis_root")
    return {
        "root_pose": {
            "pos_world_m": data.qpos[root_start:root_start + 3].tolist(),
            "quat_world_wxyz": data.qpos[root_start + 3:root_start + 7].tolist(),
        },
        "joint_angles_deg": {joint["id"]: joint["angle_deg"] for joint in joints},
        "joints": joints,
        "sites": sites,
        "standing_supported": _inspect_standing_support(model, data),
    }
