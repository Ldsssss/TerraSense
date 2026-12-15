"""Shared gait data structures, parameter validation, and trajectory utilities."""

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from TerraSense.configuration import read_config_file

from .ik import FOOT_REFERENCES, SIDES
from .walk_errors import WalkParameterError


DEFAULT_WALK_CONFIG = read_config_file(Path(__file__).with_name("configs") / "workbench_walk.json")["parameters"]
POSE_RATE_HZ = 80.0

WALK_PARAMETER_LIMITS = {
    "speed_mps": (0.20, 2.20),
    "cadence_spm": (60.0, 160.0),
    "step_width_m": (0.0, 0.45),
    "swing_clearance_m": (0.01, 0.20),
    "toe_out_deg": (-35.0, 35.0),
    "heel_lift_deg": (0.0, 40.0),
}
_DWELL_S = 0.35
_DOUBLE_SUPPORT_FRACTION = 0.20
_FOOT_POSITION_TOLERANCE_M = 0.002
_FOOT_ROTATION_TOLERANCE_DEG = 0.8


def validate_walk_config(config):
    """Return complete walking parameters with finite, bounded values."""
    if not isinstance(config, dict):
        raise WalkParameterError("行走参数应为 JSON 对象", kind="type")
    unknown = set(config) - set(DEFAULT_WALK_CONFIG)
    if unknown:
        names = sorted(map(str, unknown))
        raise WalkParameterError(f"未识别的行走参数 {', '.join(names)}", kind="unknown_fields", fields=names)
    values = DEFAULT_WALK_CONFIG | config
    for name, (low, high) in WALK_PARAMETER_LIMITS.items():
        value = values[name]
        if name == "step_width_m" and isinstance(value,(float,int)) and value == 0:
            raise WalkParameterError("足心步宽须大于 0 m", kind="range", field=name, minimum=low, maximum=high)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not low <= value <= high or not math.isfinite(value)):
            raise WalkParameterError(f"{name} 应在 {low} 至 {high} 之间", kind="range", field=name,
                                     minimum=low, maximum=high)
        values[name] = float(value)
    return values


def _smooth_step(value):
    u = np.clip(value, 0.0, 1.0)
    return u ** 3 * (10.0 + u * (-15.0 + 6.0 * u))


def _rotation_y(angle_deg):
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


def _rotation_z(angle_deg):
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


@dataclass(frozen=True)
class FootPose:
    position_m: np.ndarray
    rotation: np.ndarray
    pitch_deg: float
    anchor_name: str | None
    anchor_position_m: np.ndarray | None
    surface_id: str | None = None


@dataclass(frozen=True)
class WalkTrajectory:
    time_s: np.ndarray
    qpos: np.ndarray
    joint_angles_deg: dict[str, np.ndarray]
    foot_targets_m: np.ndarray
    foot_positions_m: np.ndarray
    foot_target_rotations: np.ndarray
    foot_rotations: np.ndarray
    foot_pitch_deg: np.ndarray
    foot_contact: np.ndarray
    foot_anchor_names: np.ndarray
    foot_anchor_targets_m: np.ndarray
    foot_anchor_positions_m: np.ndarray
    foot_position_errors_m: np.ndarray
    foot_rotation_errors_deg: np.ndarray
    foot_clearances_m: np.ndarray
    foot_geom_clearances_m: np.ndarray
    stance_side: list[str]
    phase: list[str]
    pelvis_targets_m: np.ndarray
    pelvis_positions_m: np.ndarray
    footsteps: list[dict]
    report: dict
    liftoff_s: np.ndarray | None = None
    touchdown_s: np.ndarray | None = None
    landing_side: np.ndarray | None = None
    segment_indices: np.ndarray | None = None
    foot_surface_ids: np.ndarray | None = None


def _minimum_finite(values):
    finite = values[np.isfinite(values)]
    return float(np.min(finite)) if finite.size else None



def inspect_walk_trajectory(trajectory, references):
    time_s = trajectory.time_s
    foot_contact = trajectory.foot_contact
    foot_position_errors_m = trajectory.foot_position_errors_m
    foot_rotation_errors_deg = trajectory.foot_rotation_errors_deg
    touchdown_errors = []
    interior_swings = np.zeros_like(foot_contact)
    for step in trajectory.footsteps:
        side = SIDES.index(step["side"])
        liftoff_s, touchdown_s = step["liftoff_s"], step["touchdown_s"]
        frame = np.searchsorted(time_s, touchdown_s - 1e-9)
        touchdown_errors.append(foot_position_errors_m[frame, side])
        duration_s = touchdown_s - liftoff_s
        interior_swings[:, side] |= (
            (time_s >= liftoff_s + 0.2 * duration_s)
            & (time_s <= touchdown_s - 0.2 * duration_s)
        )
    anchor_targets_m = trajectory.foot_anchor_targets_m
    anchor_positions_m = trajectory.foot_anchor_positions_m
    contact_errors_m = np.linalg.norm(anchor_targets_m - anchor_positions_m, axis=-1)
    same_anchor = (
        foot_contact[:-1] & foot_contact[1:]
        & np.all(np.abs(np.diff(anchor_targets_m, axis=0)) < 1e-8, axis=-1)
    )
    anchor_motion_m = np.linalg.norm(np.diff(anchor_positions_m, axis=0), axis=-1)
    lower_clearance_m = trajectory.foot_geom_clearances_m
    over_tolerance = (
        (foot_position_errors_m > _FOOT_POSITION_TOLERANCE_M)
        | (foot_rotation_errors_deg > _FOOT_ROTATION_TOLERANCE_DEG)
    )
    failure_frames = np.flatnonzero(np.any(over_tolerance, axis=1))
    joint_qpos = trajectory.qpos[:, list(references.joint_qpos.values())]
    near_limit = ((joint_qpos <= references.lower_limits + np.deg2rad(0.02))
                  | (joint_qpos >= references.upper_limits - np.deg2rad(0.02)))
    pelvis_positions_m = trajectory.pelvis_positions_m
    pelvis_errors_m = np.linalg.norm(trajectory.pelvis_targets_m - pelvis_positions_m, axis=1)
    min_clearance_m = _minimum_finite(lower_clearance_m)
    return {
        "balance_reference": "pelvis_ref",
        "frames": int(len(time_s)),
        "duration_s": float(time_s[-1]),
        "distance_m": float(pelvis_positions_m[-1, 0] - pelvis_positions_m[0, 0]),
        "double_support_fraction": _DOUBLE_SUPPORT_FRACTION,
        "max_touchdown_error_m": float(max(touchdown_errors, default=0.)),
        "max_foot_position_error_m": float(np.max(foot_position_errors_m)),
        "max_foot_rotation_error_deg": float(np.max(foot_rotation_errors_deg)),
        "max_contact_anchor_error_m": float(np.max(contact_errors_m[foot_contact])),
        "max_contact_anchor_frame_motion_m": float(np.max(anchor_motion_m[same_anchor], initial=0)),
        "max_penetration_m": max(0.0, -(min_clearance_m or 0.0)),
        "min_swing_clearance_m": _minimum_finite(lower_clearance_m[interior_swings]),
        "min_all_swing_clearance_m": _minimum_finite(lower_clearance_m[~foot_contact]),
        "max_pelvis_tracking_error_m": float(np.max(pelvis_errors_m)),
        "joint_limit_frames": int(np.count_nonzero(np.any(near_limit, axis=1))),
        "max_joint_frame_change_deg": float(np.rad2deg(np.max(np.abs(np.diff(joint_qpos, axis=0))))),
        "ik_failed_frames": int(len(failure_frames)),
        "ik_position_tolerance_m": _FOOT_POSITION_TOLERANCE_M,
        "ik_rotation_tolerance_deg": _FOOT_ROTATION_TOLERANCE_DEG,
        "ik_first_failed_frames": [
            {
                "time_s": float(time_s[frame]),
                "sides": [SIDES[side] for side in np.flatnonzero(over_tolerance[frame])],
                "position_errors_m": foot_position_errors_m[frame].tolist(),
                "rotation_errors_deg": foot_rotation_errors_deg[frame].tolist(),
            }
            for frame in failure_frames[:10]
        ],
        "target_x_range_m": [
            float(trajectory.foot_targets_m[:, :, 0].min()),
            float(trajectory.foot_targets_m[:, :, 0].max()),
        ],
    }


def _sample_times(end_time_s, sample_rate_hz, footsteps):
    # Include the planned touchdown times and replace nearby base samples to
    # avoid almost coincident frames. Other base samples retain the period.
    regular_s = np.arange(math.ceil(end_time_s * sample_rate_hz)) / sample_rate_hz
    events_s = np.array([step.touchdown_s for step in footsteps] + [end_time_s])
    near_event = np.any(np.abs(regular_s[:, None] - events_s) < 0.25 / sample_rate_hz, axis=1)
    return np.sort(np.r_[regular_s[~near_event], events_s])



def track_walk_poses(model, pose, refs, strategy, footsteps, time_s, pelvis_targets_m,
                     ground_height_m=0.0, *, measure_clearance=None,
                     solve_frame, progress_callback=None):
    """Track planned sole poses in MuJoCo and record the common trajectory fields."""
    frames = len(time_s)
    qpos = np.empty((frames, model.nq))
    foot_targets_m = np.empty((frames, 2, 3))
    foot_positions_m = np.empty_like(foot_targets_m)
    foot_target_rotations = np.empty((frames, 2, 3, 3))
    foot_rotations = np.empty_like(foot_target_rotations)
    foot_contact = np.empty((frames, 2), dtype=bool)
    foot_surface_ids = np.full((frames, 2), "", dtype="<U64") if measure_clearance else None
    foot_pitch_deg = np.empty((frames, 2))
    foot_anchor_names = np.full((frames, 2), "", dtype="<U8")
    foot_anchor_targets_m = np.full((frames, 2, 3), np.nan)
    foot_anchor_positions_m = np.full_like(foot_anchor_targets_m, np.nan)
    foot_position_errors_m = np.empty((frames, 2))
    foot_rotation_errors_deg = np.empty((frames, 2))
    foot_clearances_m = np.empty((frames, 2, 3))
    foot_geom_clearances_m = np.empty((frames, 2))
    pelvis_positions_m = np.empty((frames, 3))
    stance_side = []
    phases = []
    for frame, timestamp_s in enumerate(time_s):
        for side in range(2):
            target = strategy.build_foot_trajectory(side, timestamp_s)
            foot_targets_m[frame, side] = target.position_m
            foot_target_rotations[frame, side] = target.rotation
            foot_pitch_deg[frame, side] = target.pitch_deg
            foot_contact[frame, side] = target.anchor_name is not None
            if target.anchor_name is not None:
                foot_anchor_names[frame, side] = target.anchor_name
                foot_anchor_targets_m[frame, side] = target.anchor_position_m
                if foot_surface_ids is not None:
                    foot_surface_ids[frame, side] = target.surface_id
        stance = foot_contact[frame]
        stance_side.append("both" if np.all(stance) else SIDES[int(stance[1])])
        phase = "double_support" if np.all(stance) else "single_support"
        if timestamp_s < _DWELL_S or (footsteps and timestamp_s >= footsteps[-1].touchdown_s):
            phase = "standing"
        phases.append(phase)
        targets = (foot_targets_m[frame], foot_target_rotations[frame], pelvis_targets_m[frame], stance)
        position_errors_m, rotation_errors_deg = solve_frame(pose, frame, *targets)
        qpos[frame] = pose.qpos
        foot_position_errors_m[frame] = position_errors_m
        foot_rotation_errors_deg[frame] = rotation_errors_deg
        foot_positions_m[frame] = pose.site_xpos[refs.feet[:, 0]]
        foot_rotations[frame] = pose.site_xmat[refs.feet[:, 0]].reshape(2, 3, 3)
        if measure_clearance is None:
            foot_clearances_m[frame] = pose.site_xpos[refs.feet, 2] - ground_height_m
            box_vertical_axes = pose.geom_xmat[refs.foot_geoms, 6:9]
            box_min_z_m = pose.geom_xpos[refs.foot_geoms, 2] - np.sum(
                np.abs(box_vertical_axes) * model.geom_size[refs.foot_geoms], axis=1,
            )
            foot_geom_clearances_m[frame] = box_min_z_m - ground_height_m
        else:
            foot_clearances_m[frame], foot_geom_clearances_m[frame] = measure_clearance(
                pose.site_xpos[refs.feet], foot_rotations[frame],
            )
        for side in np.flatnonzero(stance):
            if foot_anchor_names[frame, side] == "edge":
                local = foot_target_rotations[frame, side].T @ (foot_anchor_targets_m[frame, side] - foot_targets_m[frame, side])
                foot_anchor_positions_m[frame, side] = foot_positions_m[frame, side] + foot_rotations[frame, side] @ local
            else:
                ref = FOOT_REFERENCES.index(foot_anchor_names[frame, side])
                foot_anchor_positions_m[frame, side] = pose.site_xpos[refs.feet[side, ref]]
        pelvis_positions_m[frame] = pose.site_xpos[refs.pelvis]
        if progress_callback is not None:
            interval = max(1, frames // 100)
            if (frame + 1) % interval == 0 or frame + 1 == frames:
                progress_callback("pose_ik", (frame + 1) / frames)

    steps = []
    for step in footsteps:
        side = step.side_index
        landing = strategy.build_foot_trajectory(side, step.touchdown_s)
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, landing.rotation.reshape(9))
        event = {
            "side": SIDES[side],
            "liftoff_s": step.liftoff_s,
            "touchdown_s": step.touchdown_s,
            "pos_world_m": landing.position_m.tolist(),
            "quat_world_wxyz": quaternion.tolist(),
            "anchor_name": landing.anchor_name,
            "anchor_world_m": landing.anchor_position_m.tolist(),
            "level_sole_pos_world_m": step.end_m.tolist(),
        }
        if landing.surface_id is not None:
            event["surface_id"] = landing.surface_id
        steps.append(event)
    return WalkTrajectory(
        time_s=time_s,
        qpos=qpos,
        joint_angles_deg={name: np.rad2deg(qpos[:, index]) for name, index in refs.joint_qpos.items()},
        foot_targets_m=foot_targets_m,
        foot_positions_m=foot_positions_m,
        foot_target_rotations=foot_target_rotations,
        foot_rotations=foot_rotations,
        foot_pitch_deg=foot_pitch_deg,
        foot_contact=foot_contact,
        foot_anchor_names=foot_anchor_names,
        foot_anchor_targets_m=foot_anchor_targets_m,
        foot_anchor_positions_m=foot_anchor_positions_m,
        foot_position_errors_m=foot_position_errors_m,
        foot_rotation_errors_deg=foot_rotation_errors_deg,
        foot_clearances_m=foot_clearances_m,
        foot_geom_clearances_m=foot_geom_clearances_m,
        stance_side=stance_side,
        phase=phases,
        pelvis_targets_m=pelvis_targets_m,
        pelvis_positions_m=pelvis_positions_m,
        footsteps=steps,
        report={},
        foot_surface_ids=foot_surface_ids,
    )
