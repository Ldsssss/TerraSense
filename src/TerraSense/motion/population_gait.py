"""Generate a course from a population phase prior and subject-specific contact geometry."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from .course_gait import FlatFootCourseGait, place_contact_on_surface, _measure_foot_pitch
from .individual_gait import build_segment_priors, coordinate_pelvis, get_prior_key, get_rate_limits
from .course_pose_readback import read_course_poses
from .exact_leg_ik import AnalyticLegIK
from .gait import FootPose, _DWELL_S, _smooth_step


def _phase_poses(model, problem, atlas):
    times = problem.time_s
    strikes = np.array([step.touchdown_s for step in problem.steps])
    half = 60 / problem.parameters["cadence_spm"]
    # The first planned touchdown is right. Extend the phase clock into entry and exit.
    coordinate = (times - strikes[0]) / half
    envelope = _smooth_step((times - _DWELL_S) / (1.3 * half)) * _smooth_step((strikes[-1] - times) / (1.4 * half))
    if problem.segment_targets is not None:
        periods = np.diff(np.r_[_DWELL_S, strikes])
        coordinate = np.interp(times, np.r_[0., strikes, times[-1]], np.r_[
            -strikes[0]/periods[0], np.arange(len(strikes)), len(strikes)-1+(times[-1]-strikes[-1])/periods[-1]])
        envelope = (_smooth_step((times - _DWELL_S) / (1.3 * periods[0]))
                    * _smooth_step((strikes[-1] - times) / (1.4 * periods[-1])))
    q = np.tile(problem.initial_qpos, (len(times), 1))
    phase_axis = np.linspace(0, 1, 101)
    curves = {}
    for kind, samples in atlas["terrains"].items():
        values = np.asarray(samples, dtype=float)[:8].copy()
        # Join the observed start and finish of the periodic angles continuously.
        for channel in (0, 1, 2, 6, 7):
            error = values[channel, -1] - values[channel, 0]
            values[channel] -= error * (phase_axis - .5)
        curves[kind] = PchipInterpolator(phase_axis, values, axis=-1)
    terrain = [get_prior_key(s, atlas) for s in problem.steps]
    left = np.clip(np.floor(coordinate).astype(int), 0, len(terrain) - 1)
    right = np.clip(left + 1, 0, len(terrain) - 1)
    blend = _smooth_step(np.clip(coordinate - left, 0, 1))
    left_names = np.asarray(terrain)[left]
    right_names = np.asarray(terrain)[right]
    for side, name in enumerate(("left", "right")):
        phase = np.mod(.5 * coordinate + (.5 if side == 0 else 0), 1)
        body = np.zeros((len(times), 8))
        for kind, spline in curves.items():
            weight = (left_names == kind) * (1 - blend) + (right_names == kind) * blend
            body += weight[:, None] * spline(phase).T
        for j, field in enumerate(("hip_flexion", "knee_flexion", "ankle_dorsiflexion")):
            joint = model.joint(f"{name}_{field}")
            address = int(joint.qposadr[0])
            q[:, address] += envelope * (np.clip(np.deg2rad(body[:, j]), *joint.range) - q[:, address])
        if side == 1:
            pitch = np.deg2rad(envelope * body[:, 6])
            q[:, 3:7] = np.column_stack([np.cos(pitch / 2), np.zeros_like(pitch), np.sin(pitch / 2), np.zeros_like(pitch)])
            torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "upper_body_pitch")
            if torso_id >= 0:
                torso = model.joint(torso_id)
                from TerraSense.models.human_7link.model import UPPER_C7_SITE
                c7 = model.site(UPPER_C7_SITE).pos
                offset_deg = np.rad2deg(np.arctan2(c7[0], c7[2]))
                q[:, int(torso.qposadr[0])] = np.clip(envelope * np.deg2rad(body[:, 7] - body[:, 6] - offset_deg), *torso.range)
    q[:, :3] = 0.
    return q


def _target_pelvis(problem, atlas, marker_offset, anchored):
    """Place the optical ASIS prior between successive planned same-side contacts."""
    result = anchored.copy()
    length = problem.leg_length_m.sum(axis=1).mean()
    events = [s for s in problem.steps if s.side_index == 1 and not s.final]
    clock = problem.time_s
    phase = np.linspace(0, 1, 101)
    stride = 120 * problem.parameters["speed_mps"] / problem.parameters["cadence_spm"]
    for first, last in zip(events, events[1:]):
        a = np.asarray(atlas["terrains"][get_prior_key(first, atlas)])
        b = np.asarray(atlas["terrains"][get_prior_key(last, atlas)])
        low, high = first.touchdown_s, last.touchdown_s
        here = np.flatnonzero((clock >= low - 1e-8) & (clock <= high + 1e-8))
        u = np.clip((clock[here] - low) / (high - low), 0, 1)
        blend = _smooth_step(u)
        span = np.array([stride, length, length])
        for axis in range(3):
            av = a[3 + axis] - phase * a[3 + axis, -1]
            bv = b[3 + axis] - phase * b[3 + axis, -1]
            cycle = (1 - blend) * np.interp(u, phase, av) + blend * np.interp(u, phase, bv)
            p0 = first.end_m[axis] + a[8 + axis, 0] * span[axis]
            p1 = last.end_m[axis] + b[8 + axis, 0] * span[axis]
            result[here, axis] = (1 - u) * p0 + u * p1 + cycle / 1000 - marker_offset[here, axis]
    if len(events) < 2:
        return anchored
    half = 60 / problem.parameters["cadence_spm"]
    taper = _smooth_step((clock - events[0].touchdown_s) / half) * _smooth_step((events[-1].touchdown_s - clock) / half)
    reference = anchored + taper[:, None] * (result - anchored)
    return coordinate_pelvis(problem, reference, anchored)


def _fit_pose_prior(model, problem, seed, positions, rotations, swing_gain,
                    progress_callback=None, pelvis_follow_axes=(1.0, 1.0, 1.0)):
    """Fit both sagittal chains to the phase prior at fixed native contact times."""
    ik = AnalyticLegIK(model)
    desired = seed[:, ik.joint_indices[:, 2:5]]
    free = swing_gain[:, :, None]
    count = len(seed)
    pelvis_follow_axes = np.asarray(pelvis_follow_axes, dtype=float)
    if (pelvis_follow_axes.shape != (3,) or not np.isfinite(pelvis_follow_axes).all()
            or np.any((pelvis_follow_axes < 0.0) | (pelvis_follow_axes > 1.0))):
        raise ValueError("骨盆跟随摆足的三轴系数必须在 0 到 1 之间")
    ref = Rotation.from_quat(seed[:, 3:7], scalar_first=True)
    lower, upper = ik.lower_rad, ik.upper_rad
    radius = np.sqrt(ik.thigh_m ** 2 + ik.shank_m ** 2 + 2 * ik.thigh_m * ik.shank_m * np.cos(np.deg2rad(5)))
    ankle_shift = np.einsum("nsij,sj->nsi", rotations, ik.sole_offsets_m)

    def evaluate(delta):
        q = seed.copy()
        q[:, :3] += delta[:, :3]
        angles = np.zeros((count, 3))
        angles[:, 1] = delta[:, 3]
        body = ref * Rotation.from_rotvec(angles)
        q[:, 3:7] = body.as_quat(scalar_first=True)
        feet = positions + free * (delta[:, None, :3] * pelvis_follow_axes)
        hips = np.einsum("nij,sj->nsi", body.as_matrix(), ik.hip_offsets_m)
        rel = feet - ankle_shift - hips - q[:, None, :3]
        # Only prescribed support or near-touchdown poses constrain the root height.
        cap = np.sqrt(np.maximum(1e-7, radius ** 2 - np.sum(rel[:, :, :2] ** 2, axis=2))) + rel[:, :, 2]
        down = np.minimum(0., np.where(free[:, :, 0] < .1, cap, np.inf).min(axis=1))
        q[:, 2] += down
        feet[:, :, 2] += free[:, :, 0] * down[:, None]
        # Keep a swinging sole clear of the same physical surface after root fitting.
        feet[:, :, 2] = np.maximum(feet[:, :, 2], positions[:, :, 2])
        pose = ik.solve_batch(q, feet, rotations, validate_inputs=False)
        actual = pose.qpos[:, ik.joint_indices]
        limit = np.maximum(actual - upper, 0) + np.minimum(actual - lower, 0)
        correction = q[:, :3] - seed[:, :3]
        residual = np.column_stack([
            ((actual[:, :, 2:5] - desired) / np.deg2rad([7, 9, 7])).reshape(count, -1),
            limit.reshape(count, -1) / .004, pose.reach_violation_m / .001,
            correction / [.016, .020, .025], delta[:, 3] / .16,
        ])
        return residual, pose, feet

    delta = np.zeros((count, 4))
    distances = np.array([.00025, .00025, .00025, .0008])
    for iteration in range(7):
        residual, _, _ = evaluate(delta)
        jacobian = np.stack([(evaluate(delta + step)[0] - residual) / distances[j]
                             for j, step in enumerate(np.diag(distances))], axis=-1)
        transpose = np.swapaxes(jacobian, 1, 2)
        lhs = transpose @ jacobian + np.diag([70., 120., 80., 6.])
        rhs = -np.einsum("nij,nj->ni", transpose, residual)
        update = np.linalg.solve(lhs, rhs[:, :, None])[:, :, 0]
        delta += gaussian_filter1d(np.clip(update, [-.015, -.008, -.012, -.06], [.015, .008, .012, .06]),
                                   sigma=1.4, axis=0, mode="nearest") * .65
        if progress_callback is not None:
            progress_callback(.05 + .55 * (iteration + 1) / 7)
    # Flat dwell is an exact closed-chain condition for both feet.
    active = (problem.time_s >= _DWELL_S) & (problem.time_s <= problem.steps[-1].touchdown_s + 1e-9)
    delta[~active] = 0.
    # Remove the remaining closed-chain bound error for load-bearing legs only.
    # The free swing leg has a direct projection after the pelvis is fixed.
    active_legs = swing_gain < 1e-7
    def stance_constraints(adjustment):
        _, pose, _ = evaluate(adjustment)
        actual = pose.qpos[:, ik.joint_indices]
        limit = np.maximum(actual - upper + .0005, 0) + np.minimum(actual - lower - .0005, 0)
        return np.column_stack([(active_legs[:, :, None] * limit).reshape(count, -1),
                                active_legs * pose.reach_violation_m * 8])
    for iteration in range(10):
        residual = stance_constraints(delta)
        if np.max(np.abs(residual)) < 1e-5:
            if progress_callback is not None:
                progress_callback(.60 + .35 * (iteration + 1) / 10)
            break
        jac = np.stack([(stance_constraints(delta + step) - residual) / distances[j]
                        for j, step in enumerate(np.diag(distances))], axis=-1)
        jt = np.swapaxes(jac, 1, 2)
        lhs = jt @ jac + np.diag([.007, .014, .005, .002])
        step = np.linalg.solve(lhs, -np.einsum("nij,nj->ni", jt, residual)[:, :, None])[:, :, 0]
        delta += np.clip(step, [-.015, -.006, -.012, -.06], [.015, .006, .012, .06]) * .85
        if progress_callback is not None:
            progress_callback(.60 + .35 * (iteration + 1) / 10)
    _, pose, feet = evaluate(delta)
    q = pose.qpos.copy()
    projection_ids = np.flatnonzero(np.any(active_legs & ((pose.limit_violation_rad.max(axis=2) > 1e-8)
                                                           | (pose.reach_violation_m > 1e-8)), axis=1))
    projection_interval = max(1, len(projection_ids) // 50)
    for projection_index, i in enumerate(projection_ids):
        active = active_legs[i]
        original = q[i].copy()
        initial_rotation = Rotation.from_quat(original[3:7], scalar_first=True)

        def project(change):
            state = original.copy()
            state[:3] += change[:3]
            state[3:7] = (initial_rotation * Rotation.from_rotvec([0., change[3], 0.])).as_quat(scalar_first=True)
            return ik.solve(state, feet[i], rotations[i])

        def constraint_error(change):
            fit = project(change)
            actual = fit.qpos[ik.joint_indices][active]
            joint_error = np.maximum(0, actual - upper[active] + .0002) + np.minimum(0, actual - lower[active] - .0002)
            return np.r_[joint_error.ravel() * 500, fit.reach_violation_m[active] * 6000,
                         change / [.10, .05, .08, .4]]

        adjusted = least_squares(constraint_error, np.zeros(4), bounds=([-.05, -.025, -.05, -.18],
                                 [.05, .025, .04, .18]), max_nfev=22)
        q[i] = project(adjusted.x).qpos
        if progress_callback is not None and ((projection_index + 1) % projection_interval == 0
                                               or projection_index + 1 == len(projection_ids)):
            progress_callback(.95 + .05 * (projection_index + 1) / max(1, len(projection_ids)))
    if progress_callback is not None:
        progress_callback(1.0)
    return q, feet


def _redistribute_step_time(problem, q):
    """Keep the planned event clock fixed and report its native-rate demand."""
    clock = problem.time_s
    orientation = np.unwrap(Rotation.from_quat(q[:, 3:7], scalar_first=True).as_euler("XYZ"), axis=0)
    pose = np.column_stack([q[:, :3], orientation, q[:, list(problem.refs.joint_qpos.values())]])
    rates, translation, rotation = get_rate_limits(problem.segment_targets)
    limits = np.r_[translation, rotation, np.deg2rad(list(rates.values()) * 2)]
    dt = np.diff(clock)
    required = np.max(np.abs(np.diff(pose, axis=0)) / limits, axis=1)
    ratios = required / np.maximum(dt, 1e-12)
    return problem, {
        "time_policy": "planned_touchdown_and_liftoff_times_fixed",
        "retimed_samples": 0,
        "maximum_required_extra_s": float(np.max(required - dt, initial=0.0)),
        "maximum_rate_interval_ratio": float(np.max(ratios, initial=0.0)),
        "maximum_native_dt_s": float(np.max(dt, initial=0.0)),
    }


def generate_population_course_walk(model, data, parameters, atlas, *, torso_atlas,
                                    prepared_problem, com_soft_sigma_m, refine_contacts=False,
                                    first_update_osqp_iterations=None, later_update_osqp_iterations=None,
                                    active_set_tolerance=None, progress_callback=None):
    """Track the same bilateral phase rule on every surface and return a replayable route."""
    if progress_callback is not None:
        progress_callback(0.0)
    problem = prepared_problem
    atlas, torso_atlas = build_segment_priors(atlas, torso_atlas, problem.segment_targets)
    if progress_callback is not None:
        progress_callback(.03)
    q = _phase_poses(model, problem, atlas)
    from .centroidal_course import _set_torso_prior, set_pelvis_orientation_prior
    set_pelvis_orientation_prior(problem, q, torso_atlas)
    _set_torso_prior(model, problem, q, torso_atlas)
    clock, refs = problem.time_s, problem.refs
    gait = FlatFootCourseGait(problem.parameters, problem.geometry, problem.initial, problem.steps, problem.foot_offsets_m)
    step_indices_by_id = {id(step): index for index, step in enumerate(problem.steps)}
    free = np.empty((len(clock), 2, 3))
    marker_offset = np.empty((len(clock), 3))
    from TerraSense.models.human_7link.model import ASIS_MIDPOINT_SITE
    asis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ASIS_MIDPOINT_SITE)
    free_rot = np.empty((len(clock), 2, 3, 3))
    frame_interval = max(1, len(q) // 100)
    for frame, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        free[frame] = data.site_xpos[refs.feet[:, 0]]
        if asis >= 0:
            marker_offset[frame] = data.site_xpos[asis]
        free_rot[frame] = data.site_xmat[refs.feet[:, 0]].reshape(2, 3, 3)
        if progress_callback is not None and ((frame + 1) % frame_interval == 0 or frame + 1 == len(q)):
            progress_callback(.03 + .09 * (frame + 1) / max(1, len(q)))
    targets = [[None, None] for _ in clock]
    root_options = np.zeros_like(free)
    weights = np.ones((len(clock), 2))
    swing_clearance_profiles = []
    for side in range(2):
        holds = [(0., problem.initial[side])]
        holds.extend((s.touchdown_s, s.end) for s in gait.steps[side])
        for j, (start, hold) in enumerate(holds):
            stop = gait.steps[side][j].liftoff_s if j < len(gait.steps[side]) else clock[-1]
            if j < len(gait.steps[side]):
                here = np.flatnonzero((clock >= start - 1e-8) & (clock < stop - 1e-8))
            else:
                here = np.flatnonzero((clock >= start - 1e-8) & (clock <= stop + 1e-8))
            rocker = None
            if j < len(gait.steps[side]):
                transfer = next((s for s in gait.steps[1-side] if start < s.touchdown_s < stop), None)
                if transfer is not None:
                    span = transfer.end_m - hold.center_m
                    descent = np.rad2deg(np.arctan2(max(0., -span[2]), max(.05, span[0])))
                    rocker = (transfer.touchdown_s, min(55., parameters["heel_lift_deg"] + descent))
            # At a route boundary the standing foot has no preceding landing or following lift.
            landing_s = -np.inf if refine_contacts and j == 0 else start
            liftoff_s = np.inf if refine_contacts and j == len(gait.steps[side]) else stop
            for i in here:
                gain = 1 - _smooth_step(min(clock[i] - landing_s, liftoff_s - clock[i]) / (.15 * 120 / parameters["cadence_spm"]))
                pitch = (_measure_foot_pitch(free_rot[i, side]) - hold.surface.pitch_deg) * gain
                if rocker is not None:
                    progress = (clock[i] - start) / (rocker[0] - start)
                    pitch += max(0., rocker[1] - pitch) * _smooth_step((progress - .28) / .72)
                foot = place_contact_on_surface(gait, side, hold, pitch, reserve_riser_margin=refine_contacts)
                targets[i][side] = foot
                root_options[i, side] = foot.position_m - free[i, side]
            if j:
                next_lift = next((s.liftoff_s for s in gait.steps[1 - side] if s.liftoff_s >= start), None)
                if next_lift is not None and next_lift > start:
                    a = np.flatnonzero((clock >= start - 1e-8) & (clock <= next_lift + 1e-8))
                    weights[a, side] *= _smooth_step((clock[a] - start) / (next_lift - start))
            if j < len(gait.steps[side]):
                other_touch = max((s.touchdown_s for s in gait.steps[1 - side] if s.touchdown_s <= stop), default=_DWELL_S)
                if stop > other_touch:
                    a = np.flatnonzero((clock >= other_touch - 1e-8) & (clock <= stop + 1e-8))
                    weights[a, side] *= 1 - _smooth_step((clock[a] - other_touch) / (stop - other_touch))
    planted = np.array([[f is not None and f.anchor_name is not None for f in pair]
                        for pair in targets])
    target_present = np.array([[f is not None for f in pair] for pair in targets])
    weights *= planted
    no_support = weights.sum(axis=1) < 1e-6
    weights[no_support] = target_present[no_support]
    weight_sum = weights.sum(axis=1)
    q[:, :3] = np.divide(
        np.sum(root_options * weights[:, :, None], axis=1), weight_sum[:, None],
        out=q[:, :3].copy(), where=weight_sum[:, None] > 1e-6,
    )
    if asis >= 0:
        q[:, :3] = _target_pelvis(problem, atlas, marker_offset, q[:, :3])
    swing_gain = np.zeros((len(clock), 2))
    liftoff_target_adjustments = []
    liftoff_target_transfer_continuity = []
    for side in range(2):
        for step in gait.steps[side]:
            a, b = np.searchsorted(clock, [step.liftoff_s - 1e-8, step.touchdown_s - 1e-8])
            if a + 1 >= b:
                continue
            if targets[a][side] is None:
                previous_pose = targets[a - 1][side] if a > 0 else None
                if previous_pose is not None and previous_pose.anchor_name is not None:
                    start_pose = replace(previous_pose, surface_id=step.start.surface.shape.name)
                    targets[a][side] = start_pose
                    liftoff_target_transfer_continuity.append({
                        "side": ("left", "right")[side],
                        "liftoff_s": float(step.liftoff_s),
                        "previous_target_time_s": float(clock[a - 1]),
                        "pitch_deg": float(previous_pose.pitch_deg),
                        "position_m": previous_pose.position_m.tolist(),
                        "surface_id": step.start.surface.shape.name,
                    })
                else:
                    pitch = _measure_foot_pitch(free_rot[a, side]) - step.start.surface.pitch_deg
                    start_pose = gait._pose_on_support(
                        side, step.start, pitch,
                        "forefoot" if pitch > 0 else "heel" if pitch < 0 else "sole",
                    )
                    targets[a][side] = place_contact_on_surface(
                        gait, side, step.start, pitch, reserve_riser_margin=refine_contacts,
                    )
                adjusted_pitch = _measure_foot_pitch(targets[a][side].rotation)
                position_shift_m = float(np.linalg.norm(targets[a][side].position_m - start_pose.position_m))
                if abs(adjusted_pitch - _measure_foot_pitch(start_pose.rotation)) > 0.1 or position_shift_m > 0.0005:
                    liftoff_target_adjustments.append({
                        "side": ("left", "right")[side],
                        "liftoff_s": float(step.liftoff_s),
                        "touchdown_s": float(step.touchdown_s),
                        "raw_pitch_deg": float(_measure_foot_pitch(start_pose.rotation)),
                        "placed_pitch_deg": float(adjusted_pitch),
                        "position_shift_m": position_shift_m,
                    })
            targets[a][side] = replace(targets[a][side], anchor_name=None, anchor_position_m=None)
            swing_gain[a, side] = max(swing_gain[a, side], 1e-3)
            if targets[b][side] is None:
                targets[b][side] = place_contact_on_surface(
                    gait, side, step.end, 0.0, reserve_riser_margin=refine_contacts,
                )
            desired = free[a:b + 1, side] + q[a:b + 1, :3]
            begin = targets[a][side].position_m - desired[0]
            end = targets[b][side].position_m - desired[-1]
            u = (clock[a:b + 1] - clock[a]) / (clock[b] - clock[a])
            swing_gain[a:b + 1, side] = _smooth_step(np.minimum(u, 1 - u) / .2)
            blend = _smooth_step(u)
            desired += (1 - blend[:, None]) * begin + blend[:, None] * end
            swing_rotations = np.empty((b - a + 1, 3, 3))
            swing_rotations[:] = free_rot[a:b + 1, side]
            from .course_spline import correct_swing_endpoint_rotations
            swing_rotations = correct_swing_endpoint_rotations(
                u, swing_rotations,
                targets[a][side].rotation, targets[b][side].rotation,
            )
            endpoint_error_deg = np.rad2deg(np.array([
                (Rotation.from_matrix(free_rot[a, side]).inv()
                 * Rotation.from_matrix(swing_rotations[0])).magnitude(),
                (Rotation.from_matrix(free_rot[b, side]).inv()
                 * Rotation.from_matrix(swing_rotations[-1])).magnitude(),
            ]))
            if step.step_over:
                from .course_spline import fit_swing_path
                swing_phase = (clock[a:b + 1] - clock[a]) / max(clock[b] - clock[a], 1e-12)
                desired, profile = fit_swing_path(
                    problem.geometry, side, clock[a:b + 1], swing_phase, desired,
                    swing_rotations, parameters["swing_clearance_m"],
                    retime_upward=True,
                    joint_swing_clearance=True,
                )
                swing_clearance_profiles.append({
                    "step_index": int(step_indices_by_id[id(step)]),
                    "side": ("left", "right")[side],
                    "destination_terrain": step.end.surface.segment.terrain,
                    "liftoff_s": float(step.liftoff_s),
                    "touchdown_s": float(step.touchdown_s),
                    "endpoint_rotation_correction_deg": endpoint_error_deg.tolist(),
                    **profile,
                })
            for j, i in enumerate(range(a + 1, b), 1):
                rot = swing_rotations[j]
                position = desired[j].copy()
                targets[i][side] = FootPose(position, rot.copy(), _measure_foot_pitch(rot), None, None)
    positions = np.array([[f.position_m for f in pair] for pair in targets])
    rotations = np.array([[f.rotation for f in pair] for pair in targets])
    if progress_callback is not None:
        progress_callback(.15)
    warm_q, fitted_feet = _fit_pose_prior(
        model, problem, q, positions, rotations, swing_gain,
        progress_callback=(None if progress_callback is None else
                           lambda fraction: progress_callback(.15 + .30 * fraction)),
        pelvis_follow_axes=(0.0, 0.0, 1.0),
    )
    from .whole_body_contact_qp import solve_whole_body_contact_course
    anchor_names = np.asarray([
        [foot.anchor_name or "" for foot in pair] for pair in targets
    ], dtype=str)
    anchor_targets_m = np.asarray([
        [foot.anchor_position_m if foot.anchor_position_m is not None else foot.position_m
         for foot in pair]
        for pair in targets
    ], dtype=float)
    surface_names = np.asarray([
        [foot.surface_id or "" for foot in pair] for pair in targets
    ], dtype=str)
    swing_reference_positions_m = None
    swing_reference_source = "terrain_adjusted_fitted_motion_path"
    q_out, whole_body_report = solve_whole_body_contact_course(
        model, problem, warm_q, q, positions, rotations, planted,
        anchor_names, anchor_targets_m, surface_names,
        atlas, torso_atlas, parameters, com_soft_sigma_m,
        refine_contacts=refine_contacts,
        swing_reference_positions_m=swing_reference_positions_m,
        swing_reference_source=swing_reference_source,
        osqp_iterations=(240 if later_update_osqp_iterations is None
                         else later_update_osqp_iterations),
        first_update_osqp_iterations=first_update_osqp_iterations,
        active_set_tolerance=active_set_tolerance,

        progress_callback=(None if progress_callback is None else
                           lambda fraction: progress_callback(.45 + .30 * fraction)),
    )
    whole_body_report["initialization"] = {
        "source": "live population phase and one warm _fit_pose_prior solve",
        "pelvis_to_swing_foot_follow_axes": [0.0, 0.0, 1.0],
        "feet_horizontal_world_targets_retained": True,
    }
    whole_body_report["centroidal_reference"] = (
        "runtime event-body prior; fixed soft CoM position and nonuniform-time acceleration residual"
    )
    whole_body_report["swing_center_tracking"]["geometry_seed_source"] = (
        "terrain-adjusted fitted-motion path; used for collision feature selection and warm start"
    )
    if progress_callback is not None:
        progress_callback(.75)
    problem, allocation = _redistribute_step_time(problem, q_out)
    walk = read_course_poses(model, problem, q_out, targets)
    walk.report["whole_body_event_constraints"] = {
        "enabled": True,
        "foothold_positions": "fixed planned heel point at touchdown; event clock retained",
        "swing_rotation": ("jointly determined by the articulated whole-body solve"),
        "swing_vertical_path": ("terrain-aware seed with weak vertical tracking; whole-sole clearance is constrained in the full-body solve"),
        "weight_transfer": ("jointly determined by pelvis, thorax, bilateral legs and the dataset-scaled "
                            "centroidal support residual across overlapping contact windows"),
        "swing_center_translation": (
            "xyz follows articulated whole-body qpos; fitted action prior is a soft residual"
        ),
        "planned_liftoff_touchdown_schedule": "retained as contact-window labels; actual events are independently rescored",
    }
    walk.report["population_phase"] = {"source": atlas["source"], "version": atlas["version"],
                                      "time_allocation": allocation,
                                      "liftoff_target_geometry_adjustments": liftoff_target_adjustments,
                                      "liftoff_target_transfer_continuity": liftoff_target_transfer_continuity,
                                      "swing_clearance_profile_method": (
                                          "whole-sole geometry spline used as weakly tracked full-body initialization"
                                      ),
                                      "swing_clearance_profiles": swing_clearance_profiles,
                                      "dataset_swing_center_soft_reference": False,
                                      "swing_target_adjustment_peak_m": float(np.max(
                                          np.linalg.norm(walk.foot_positions_m - fitted_feet, axis=2)[~planted], initial=0))}
    walk.report["whole_body_solve"] = whole_body_report
    if progress_callback is not None:
        progress_callback(1.0)
    return walk
