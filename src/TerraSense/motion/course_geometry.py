"""Geometry, contact, and rate readbacks for formal course trajectories."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from TerraSense.motion.contact_dynamics import inspect_contact_dynamics
from TerraSense.terrains.collision import GeomDistanceQuery, get_world_collision_mask

GEOMETRY_SCAN_DT_S = 0.002

RATE_LIMIT_DEGPS = {
    "hip_external": 320.0, "hip_abduction": 320.0, "hip_flexion": 480.0,
    "knee_flexion": 580.0, "ankle_dorsiflexion": 460.0, "ankle_inversion": 320.0,
}

def interpolate_course_qpos(time_s, qpos, query_s) -> np.ndarray:
    result = np.column_stack([np.interp(query_s, time_s, qpos[:, index])
                              for index in range(qpos.shape[1])])
    source_rotation = Rotation.from_quat(qpos[:, 3:7][:, [1, 2, 3, 0]])
    result_rotation = Slerp(time_s, source_rotation)(np.clip(query_s, time_s[0], time_s[-1])).as_quat()
    result[:, 3:7] = result_rotation[:, [3, 0, 1, 2]]
    result[:, 3:7] /= np.linalg.norm(result[:, 3:7], axis=1, keepdims=True)
    return result

def scan_course_geometry(model, problem, trajectory, scan_dt_s=GEOMETRY_SCAN_DT_S, progress=None):
    references = problem.refs
    root_body = model.body("pelvis").id
    human = (model.body_rootid[model.geom_bodyid] == root_body)
    human_ids = np.flatnonzero(human & ((model.geom_contype | model.geom_conaffinity) != 0))
    foot_ids = set(map(int, references.foot_geoms))
    nonfoot_ids = np.asarray([geom for geom in human_ids if int(geom) not in foot_ids], dtype=int)
    world_mask = get_world_collision_mask(model, nonfoot_ids)
    world_ids = np.flatnonzero(world_mask)
    pairs = [(int(world), int(body)) for world in world_ids for body in nonfoot_ids]
    query = GeomDistanceQuery(model, pairs, cutoff_m=0.03)
    data = mujoco.MjData(model)
    sample_count = int(np.floor((trajectory.time_s[-1] - trajectory.time_s[0]) / scan_dt_s)) + 1
    scan_time_s = trajectory.time_s[0] + np.arange(sample_count) * scan_dt_s
    if scan_time_s[-1] < trajectory.time_s[-1] - 1e-9:
        scan_time_s = np.r_[scan_time_s, trajectory.time_s[-1]]
    min_nonfoot_clearance = np.inf
    nonfoot_penetration_frames = 0
    worst_nonfoot = None
    min_foot_clearance = np.full(2, np.inf)
    foot_penetration_m = np.zeros(2)
    foot_target_error_m = np.zeros(2)
    stance_anchor_error_m = np.zeros(2)
    stance_anchor_error_time_s = np.full(2, np.nan)
    sole_clearance_samples_m = np.full((len(scan_time_s), 2), np.nan)
    evaluated_nonfoot_pairs = len(pairs)
    for index, sample_time in enumerate(scan_time_s):
        state = interpolate_course_qpos(trajectory.time_s, trajectory.qpos, np.asarray([sample_time]))[0]
        data.qpos[:] = state
        mujoco.mj_forward(model, data)
        if pairs:
            distances = query.get_distances(data)
            local_min = float(np.min(distances, initial=np.inf))
            if local_min < min_nonfoot_clearance:
                min_nonfoot_clearance = local_min
                pair_index = int(np.argmin(distances))
                worst_nonfoot = {"time_s": float(sample_time), "geom_pair": list(pairs[pair_index]),
                                 "clearance_m": local_min}
            if np.any(distances < 0.0):
                nonfoot_penetration_frames += 1
        sites = data.site_xpos[references.feet]
        rotations = data.site_xmat[references.feet[:, 0]].reshape(2, 3, 3)
        lower_frame = max(0, int(np.searchsorted(trajectory.time_s, sample_time, side="right")) - 1)
        upper_frame = min(lower_frame + 1, len(trajectory.time_s) - 1)
        interval_s = trajectory.time_s[upper_frame] - trajectory.time_s[lower_frame]
        fraction = (0.0 if interval_s <= 0 else
                    float((sample_time - trajectory.time_s[lower_frame]) / interval_s))
        fraction = float(np.clip(fraction, 0.0, 1.0))
        target_positions = ((1.0 - fraction) * trajectory.foot_targets_m[lower_frame]
                            + fraction * trajectory.foot_targets_m[upper_frame])
        for side in range(2):
            clearance = problem.geometry.get_box_clearance(side, sites[side, 0], rotations[side])
            if np.isfinite(clearance):
                sole_clearance_samples_m[index, side] = float(clearance)
                min_foot_clearance[side] = min(min_foot_clearance[side], clearance)
                foot_penetration_m[side] = max(foot_penetration_m[side], -clearance)
            foot_target_error_m[side] = max(
                foot_target_error_m[side],
                float(np.linalg.norm(sites[side, 0] - target_positions[side])),
            )
            exact_lower = abs(sample_time - trajectory.time_s[lower_frame]) <= 1e-10
            stable_interval = (
                trajectory.foot_contact[lower_frame, side]
                and trajectory.foot_contact[upper_frame, side]
                and trajectory.foot_anchor_names[lower_frame, side]
                == trajectory.foot_anchor_names[upper_frame, side]
            )
            if exact_lower and trajectory.foot_contact[lower_frame, side]:
                anchor_name = str(trajectory.foot_anchor_names[lower_frame, side])
                anchor_target = trajectory.foot_anchor_targets_m[lower_frame, side]
            elif stable_interval:
                anchor_name = str(trajectory.foot_anchor_names[lower_frame, side])
                anchor_target = ((1.0 - fraction) * trajectory.foot_anchor_targets_m[lower_frame, side]
                                 + fraction * trajectory.foot_anchor_targets_m[upper_frame, side])
            else:
                continue
            if np.isfinite(anchor_target).all():
                anchor_id = references.feet[side, {"sole": 0, "heel": 1, "forefoot": 2}.get(anchor_name, 1)]
                error_m = float(np.linalg.norm(data.site_xpos[anchor_id] - anchor_target))
                if error_m > stance_anchor_error_m[side]:
                    stance_anchor_error_m[side] = error_m
                    stance_anchor_error_time_s[side] = float(sample_time)
        if progress is not None and (index == 0 or index % 250 == 0 or index + 1 == len(scan_time_s)):
            progress({"stage": "two_ms_geometry_scan", "samples_completed": index + 1,
                      "samples_total": len(scan_time_s), "elapsed_fraction": (index + 1) / len(scan_time_s)})
    if not np.isfinite(min_nonfoot_clearance):
        min_nonfoot_clearance = None
    foot_clearance_report = [float(value) if np.isfinite(value) else None
                             for value in min_foot_clearance]
    actual_contact_events = []
    minimum_airborne_s = 0.050
    for side in range(2):
        airborne_start_s = None
        previous_index = None
        for index, clearance_m in enumerate(sole_clearance_samples_m[:, side]):
            if not np.isfinite(clearance_m):
                previous_index = None
                airborne_start_s = None
                continue
            if clearance_m > 0.0:
                if airborne_start_s is None:
                    airborne_start_s = float(scan_time_s[index])
                previous_index = index
                continue
            if airborne_start_s is not None and previous_index is not None:
                before_m = float(sole_clearance_samples_m[previous_index, side])
                after_m = float(clearance_m)
                fraction = before_m / max(before_m - after_m, 1e-12)
                contact_time_s = float(
                    scan_time_s[previous_index]
                    + fraction * (scan_time_s[index] - scan_time_s[previous_index])
                )
                airborne_duration_s = contact_time_s - airborne_start_s
                future_clear = np.flatnonzero(
                    sole_clearance_samples_m[index + 1:, side] > 0.0
                )
                if len(future_clear):
                    clear_index = index + 1 + int(future_clear[0])
                    previous_clear_index = clear_index - 1
                    before_clear_m = float(sole_clearance_samples_m[previous_clear_index, side])
                    after_clear_m = float(sole_clearance_samples_m[clear_index, side])
                    leave_fraction = before_clear_m / (before_clear_m - after_clear_m)
                    leave_time_s = float(
                        scan_time_s[previous_clear_index]
                        + leave_fraction * (scan_time_s[clear_index] - scan_time_s[previous_clear_index])
                    )
                    postcontact_duration_s = max(0.0, leave_time_s - contact_time_s)
                    postcontact_right_censored = False
                else:
                    leave_time_s = None
                    postcontact_duration_s = max(0.0, float(scan_time_s[-1]) - contact_time_s)
                    postcontact_right_censored = True
                contact_state = interpolate_course_qpos(
                    trajectory.time_s, trajectory.qpos, np.asarray([contact_time_s])
                )[0]
                data.qpos[:] = contact_state
                mujoco.mj_forward(model, data)
                sole_site = int(references.feet[side, 0])
                sole_rotation = data.site_xmat[sole_site].reshape(3, 3)
                heel_site = int(references.feet[side, 1])
                forefoot_site = int(references.feet[side, 2])
                sole_world = data.site_xpos[sole_site].copy()
                heel_world = data.site_xpos[heel_site].copy()
                forefoot_world = data.site_xpos[forefoot_site].copy()
                point_clearance = {}
                for name, point in (("heel", heel_world), ("forefoot", forefoot_world)):
                    height = problem.geometry.get_point_height(float(point[0]), float(point[1]))
                    point_clearance[name] = (float(point[2] - height) if np.isfinite(height) else np.inf)
                if max(abs(point_clearance["heel"]), abs(point_clearance["forefoot"])) <= 0.002:
                    contact_region = "sole"
                    contact_world = sole_world
                else:
                    contact_region = min(point_clearance, key=point_clearance.get)
                    contact_world = heel_world if contact_region == "heel" else forefoot_world
                contact_local = sole_rotation.T @ (contact_world - sole_world)
                heel_local = sole_rotation.T @ (heel_world - sole_world)
                surface_clearance = problem.geometry.get_box_clearance_by_surface(
                    side, data.site_xpos[sole_site], sole_rotation,
                )
                contact_surface_names = sorted(
                    name for name, gap_m in surface_clearance.items() if abs(gap_m) <= 0.002
                )
                actual_contact_events.append({
                    "side": ("left", "right")[side],
                    "time_s": contact_time_s,
                    "heel_world_m": heel_world.tolist(),
                    "contact_region": contact_region,
                    "contact_point_world_m": contact_world.tolist(),
                    "contact_point_sole_local_m": contact_local.tolist(),
                    "heel_sole_local_m": heel_local.tolist(),
                    "foot_rotation_matrix": sole_rotation.tolist(),
                    "site_clearance_m": {
                        name: (value if np.isfinite(value) else None)
                        for name, value in point_clearance.items()
                    },
                    "airborne_duration_s": float(airborne_duration_s),
                    "leave_time_s": leave_time_s,
                    "postcontact_duration_s": float(postcontact_duration_s),
                    "postcontact_right_censored": bool(postcontact_right_censored),
                    "surface_names": contact_surface_names,
                    "surface_clearance_m": surface_clearance,
                    "classification": ("stable_touchdown" if airborne_duration_s >= minimum_airborne_s
                                       else "brief_recontact"),
                })
            airborne_start_s = None
            previous_index = index
    actual_contact_events.sort(key=lambda row: row["time_s"])
    return {
        "time_step_s": scan_dt_s, "samples": len(scan_time_s),
        "nonfoot_geometry_pairs": evaluated_nonfoot_pairs,
        "nonfoot_min_clearance_m": min_nonfoot_clearance,
        "nonfoot_penetration_samples": nonfoot_penetration_frames,
        "worst_nonfoot_pair": worst_nonfoot,
        "shoe_min_clearance_by_side_m": foot_clearance_report,
        "shoe_max_penetration_by_side_m": foot_penetration_m.tolist(),
        "max_sole_target_error_by_side_m": foot_target_error_m.tolist(),
        "max_stance_anchor_error_by_side_m": stance_anchor_error_m.tolist(),
        "max_stance_anchor_error_time_s_by_side": [
            float(value) if np.isfinite(value) else None for value in stance_anchor_error_time_s
        ],
        "target_sampling_policy": (
            "interpolate position and anchor targets between native poses; evaluate anchors only when "
            "support label is stable across the interval, plus exact native support frames"
        ),
        "sole_contact_event_detection": {
            "method": ("2 ms signed whole-sole distance crossings; event time is first geometric contact; "
                       "contact region and pivot-normalized landing heel are reported separately"),
            "minimum_airborne_s_for_stable_touchdown": minimum_airborne_s,
            "all_contact_crossings": actual_contact_events,
            "stable_touchdowns": sum(row["classification"] == "stable_touchdown"
                                      for row in actual_contact_events),
            "brief_recontacts": sum(row["classification"] == "brief_recontact"
                                     for row in actual_contact_events),
        },
    }

def rate_summary(model, time_s, qpos, segment_targets=None):
    from .individual_gait import get_rate_limits
    joints, translation, rotation = get_rate_limits(segment_targets)
    dt = np.diff(time_s)
    result = {}
    for side in ("left", "right"):
        for joint in ("hip_external", "hip_abduction", "hip_flexion", "knee_flexion",
                      "ankle_dorsiflexion", "ankle_inversion"):
            name = f"{side}_{joint}"
            index = int(model.joint(name).qposadr[0])
            rate = np.rad2deg(np.diff(qpos[:, index]) / dt)
            limit = joints[joint]
            result[name] = {"peak_abs_deg_s": float(np.max(np.abs(rate), initial=0.0)),
                            "samples_over_gate": int(np.count_nonzero(np.abs(rate) > limit)),
                            "gate_deg_s": limit}
    for joint in ("upper_body_pitch", "upper_body_roll", "upper_body_yaw"):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if joint_id < 0:
            continue
        index = int(model.jnt_qposadr[joint_id])
        rate = np.rad2deg(np.diff(qpos[:, index]) / dt)
        result[joint] = {"peak_abs_deg_s": float(np.max(np.abs(rate), initial=0.0)),
                         "samples_over_gate": None, "gate_deg_s": None}
    root_velocity = np.empty((len(qpos) - 1, model.nv))
    for frame, duration_s in enumerate(dt):
        mujoco.mj_differentiatePos(model, root_velocity[frame], duration_s,
                                   qpos[frame], qpos[frame + 1])
    root_translation_peak = np.max(np.abs(root_velocity[:, :3]), axis=0)
    root_rotation_peak = np.max(np.abs(np.rad2deg(root_velocity[:, 3:6])), axis=0)
    result["pelvis_root_translation"] = {
        "peak_abs_m_s": root_translation_peak.tolist(), "gate_m_s": translation.tolist(),
        "pass": bool(np.all(root_translation_peak <= translation))}
    root_rotation_limit = np.rad2deg(rotation)
    result["pelvis_root_rotation"] = {
        "peak_abs_deg_s": root_rotation_peak.tolist(), "gate_deg_s": root_rotation_limit.tolist(),
        "pass": bool(np.all(root_rotation_peak <= root_rotation_limit))}
    return result

def summarize_contact_dynamics(model, trajectory) -> dict:
    frames = inspect_contact_dynamics(model, trajectory.qpos, trajectory.time_s)
    evaluated = [frame for frame in frames if frame.status == "evaluated"]
    def stats(name):
        values = np.asarray([getattr(frame, name) for frame in evaluated], dtype=float)
        if not values.size:
            return {"median": None, "p90": None, "max": None}
        return {"median": float(np.median(values)), "p90": float(np.quantile(values, 0.9)),
                "max": float(np.max(values))}
    pelvis_mass = float(model.body_subtreemass[model.body("pelvis").id])
    bodyweight_n = pelvis_mass * float(np.linalg.norm(model.opt.gravity))
    force_residual_n = stats("wrench_force_residual_n")
    moment_residual_nm = stats("wrench_moment_residual_nm")
    return {"role": "简化质心支撑力学软诊断，不作为独立二值门槛",
            "evaluated_frames": len(evaluated),
            "status_counts": {status: sum(frame.status == status for frame in frames)
                              for status in sorted({frame.status for frame in frames})},
            "body_mass_kg": pelvis_mass, "bodyweight_n": bodyweight_n,
            "wrench_force_residual_n": force_residual_n,
            "wrench_force_residual_bodyweight_fraction": {
                key: (None if value is None else value / bodyweight_n)
                for key, value in force_residual_n.items()},
            "wrench_moment_residual_nm": moment_residual_nm,
            "source_method": "CoM加速度与角动量变化形成Newton-Euler需求；用实际几何支撑点和摩擦锥非负载荷拟合支撑合力/力矩；连续残差只用于软诊断"}
