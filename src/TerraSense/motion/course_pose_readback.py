"""Read the solved poses, support anchors and collision geometry on the native clock."""

from dataclasses import replace

import mujoco
import numpy as np

from TerraSense.terrains.collision import get_world_collision_mask
from .course_gait import _summarize_course
from .course_pose import METHOD_ID
from .gait import track_walk_poses
from .ik import FOOT_REFERENCES, foot_rotation_error


class _RecordedFootPlan:
    def __init__(self, time_s, frame_targets):
        self.targets = dict(zip(time_s, frame_targets))

    def build_foot_trajectory(self, side, time_s):
        return self.targets[time_s][side]


def _trajectory_smoothness(time_s, qpos, indices):
    sample_dt_s = np.diff(time_s)
    velocities = np.diff(qpos[:, indices], axis=0) / sample_dt_s[:, None]
    acceleration = np.diff(velocities, axis=0) / (0.5 * (sample_dt_s[1:] + sample_dt_s[:-1]))[:, None]
    return {
        "max_pelvis_speed_mps": float(np.max(np.linalg.norm(velocities[:, :3], axis=1), initial=0)),
        "max_joint_speed_degps": float(np.rad2deg(np.max(np.abs(velocities[:, 3:]), initial=0))),
        "p95_pelvis_acceleration_mps2": float(np.quantile(np.linalg.norm(acceleration[:, :3], axis=1), 0.95)),
        "p95_joint_acceleration_degps2": float(np.rad2deg(np.quantile(np.abs(acceleration[:, 3:]), 0.95))),
    }


def _measure_trajectory(model, problem, seed):
    qpos, data, refs = seed.qpos, problem.pose, problem.refs
    joint_indices = tuple(refs.joint_qpos.values())
    human_geoms = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
    terrain_geoms = get_world_collision_mask(model, np.flatnonzero(human_geoms))
    foot_geoms = set(map(int, refs.foot_geoms))
    anchor_indices = np.zeros_like(seed.foot_contact, dtype=int)
    for index, name in enumerate(FOOT_REFERENCES):
        anchor_indices[seed.foot_anchor_names == name] = index
    foot_m = np.empty_like(seed.foot_positions_m)
    rotations = np.empty_like(seed.foot_rotations)
    rotations_error_deg = np.empty_like(seed.foot_rotation_errors_deg)
    site_clearance_m = np.empty_like(seed.foot_clearances_m)
    geom_clearance_m = np.empty_like(seed.foot_geom_clearances_m)
    anchor_m = np.full_like(seed.foot_anchor_positions_m, np.nan)
    pelvis_m = np.empty_like(seed.pelvis_positions_m)
    foot_collision_m = np.zeros(len(qpos))
    body_collision_m = np.zeros(len(qpos))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_collision(model, data)
        sites_m = data.site_xpos[refs.feet]
        foot_m[frame] = sites_m[:, 0]
        rotations[frame] = data.site_xmat[refs.feet[:, 0]].reshape(2, 3, 3)
        site_clearance_m[frame], geom_clearance_m[frame] = problem.geometry.measure_clearance(sites_m, rotations[frame])
        for side in range(2):
            orientation_error = foot_rotation_error(seed.foot_target_rotations[frame, side], rotations[frame, side])
            rotations_error_deg[frame, side] = np.rad2deg(np.linalg.norm(orientation_error))
            if seed.foot_contact[frame, side]:
                if seed.foot_anchor_names[frame, side] == "edge":
                    local = seed.foot_target_rotations[frame, side].T @ (
                        seed.foot_anchor_targets_m[frame, side] - seed.foot_targets_m[frame, side])
                    anchor_m[frame, side] = foot_m[frame, side] + rotations[frame, side] @ local
                else:
                    anchor_m[frame, side] = sites_m[side, anchor_indices[frame, side]]
        for contact in data.contact:
            a, b = contact.geom
            if min(a, b) < 0:
                continue
            if terrain_geoms[a] and human_geoms[b]:
                human = b
            elif terrain_geoms[b] and human_geoms[a]:
                human = a
            else:
                continue
            values = foot_collision_m if human in foot_geoms else body_collision_m
            values[frame] = max(values[frame], -float(contact.dist))
        pelvis_m[frame] = data.site_xpos[refs.pelvis]

    anchor_errors_m = np.linalg.norm(anchor_m - seed.foot_anchor_targets_m, axis=-1)
    clearances_m = geom_clearance_m[seed.foot_contact]
    angles_rad = qpos[:, joint_indices]
    measurements = {
        "terrain_body_frames_over_2mm": int(np.count_nonzero(body_collision_m > 0.002)),
        "max_terrain_body_penetration_m": float(body_collision_m.max(initial=0)),
        "foot_collision_frames_over_2mm": int(np.count_nonzero(foot_collision_m > 0.002)),
        "max_terrain_foot_penetration_m": float(foot_collision_m.max(initial=0)),
        "anchors_over_2mm": int(np.count_nonzero(anchor_errors_m[seed.foot_contact] > 0.002)),
        "support_frames_off_surface_over_2mm": int(np.count_nonzero(
            ~np.isfinite(clearances_m) | (np.abs(clearances_m) > 0.002)
        )),
        "joint_limits_respected": bool(np.all(angles_rad >= refs.lower_limits - 1e-9)
                                       and np.all(angles_rad <= refs.upper_limits + 1e-9)),
    }
    return replace(
        seed, qpos=qpos, foot_positions_m=foot_m, foot_rotations=rotations,
        foot_position_errors_m=np.linalg.norm(seed.foot_targets_m - foot_m, axis=-1),
        foot_rotation_errors_deg=rotations_error_deg, foot_clearances_m=site_clearance_m,
        foot_geom_clearances_m=geom_clearance_m, foot_anchor_positions_m=anchor_m,
        pelvis_positions_m=pelvis_m,
        joint_angles_deg={name: np.rad2deg(qpos[:, index]) for name, index in refs.joint_qpos.items()},
        footsteps=[event.copy() for event in seed.footsteps],
    ), measurements


def read_course_poses(model, problem, qpos, targets):
    plan = _RecordedFootPlan(problem.time_s, targets)

    def read_pose(pose, frame, feet_m, rotations, _pelvis, _contact):
        pose.qpos[:] = qpos[frame]
        mujoco.mj_kinematics(model, pose)
        mujoco.mj_comPos(model, pose)
        ids = problem.refs.feet[:, 0]
        errors_m = np.linalg.norm(pose.site_xpos[ids] - feet_m, axis=1)
        errors_deg = np.rad2deg([
            np.linalg.norm(foot_rotation_error(target, actual))
            for target, actual in zip(rotations, pose.site_xmat[ids].reshape(2, 3, 3))
        ])
        return errors_m, errors_deg

    walk = track_walk_poses(
        model, problem.pose, problem.refs, plan, problem.steps, problem.time_s,
        qpos[:, problem.root_qpos:problem.root_qpos + 3],
        measure_clearance=problem.geometry.measure_clearance, solve_frame=read_pose,
    )
    walk = _summarize_course(walk, problem.geometry, problem.refs, problem.parameters,
                             METHOD_ID)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "upper_body_pitch")
    if torso >= 0:
        walk.joint_angles_deg["upper_body_pitch"] = np.rad2deg(qpos[:, int(model.jnt_qposadr[torso])])
    walk, geometry = _measure_trajectory(model, problem, walk)
    indices = np.r_[np.arange(problem.root_qpos, problem.root_qpos + 3), tuple(problem.refs.joint_qpos.values())]
    walk.report["window_optimization"] = geometry | {
        "optimized_smoothness": _trajectory_smoothness(walk.time_s, walk.qpos, indices),
    }
    return walk
