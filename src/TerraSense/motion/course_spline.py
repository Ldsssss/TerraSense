"""Fit terrain-constrained splines to the swing foot path and sole orientation."""


import numpy as np
from scipy.spatial.transform import Rotation, Slerp


from .gait import _smooth_step


_SWING_DEGREE = 5
_SWING_CONTROL_POINTS = 19
_SWING_CHECK_SAMPLES = 401
_ROOT_ANGLE_RATE_RADPS = np.array((2.2, 2.2, 1.65))
_ROOT_RATE_MPS = np.array((1.65, 0.55, 1.10))
_JOINT_RATE_RADPS = np.deg2rad([320, 320, 480, 580, 460, 320] * 2)


def _spline_basis(parameters, knots, degree):
    """Evaluate the local B-spline basis, including the closed right endpoint."""
    points = np.asarray(parameters).reshape(-1, 1)
    basis = ((knots[:-1] <= points) & (points < knots[1:])).astype(float)
    for order in range(1, degree + 1):
        spans = knots[order:-1] - knots[:-(order + 1)]
        next_spans = knots[order + 1:] - knots[1:-order]
        left = np.divide(points - knots[:-(order + 1)], spans,
                         out=np.zeros_like(basis[:, :-1]), where=spans > 0)
        right = np.divide(knots[order + 1:] - points, next_spans,
                          out=np.zeros_like(basis[:, 1:]), where=next_spans > 0)
        basis = left * basis[:, :-1] + right * basis[:, 1:]
    basis[points[:, 0] >= knots[-1], -1] = 1.0
    return basis


def _clamped_knots(end, control_points, degree):
    interior = np.linspace(0.0, end, control_points - degree + 1)
    return np.r_[np.zeros(degree), interior, np.full(degree, end)]


def correct_swing_endpoint_rotations(phase, base_rotations, start_rotation,
                                     end_rotation):
    """Apply a smooth endpoint correction while preserving the input swing rotation path."""
    phase = np.asarray(phase, dtype=float)
    base_rotations = np.asarray(base_rotations, dtype=float)
    if (phase.ndim != 1 or base_rotations.shape != (len(phase), 3, 3)
            or len(phase) < 2 or np.any(np.diff(phase) <= 0)
            or phase[0] < -1e-10 or phase[-1] > 1.0 + 1e-10):
        raise ValueError("摆动旋转端点校正须提供递增的 [0, 1] 相位与对应旋转矩阵")

    endpoint_rotations = Rotation.from_matrix(np.asarray([start_rotation, end_rotation], dtype=float))
    base_endpoints = Rotation.from_matrix(base_rotations[[0, -1]])
    correction_endpoints = endpoint_rotations * base_endpoints.inv()
    smooth_phase = np.clip(phase, 0.0, 1.0)
    blend = smooth_phase ** 3 * (10.0 + smooth_phase * (-15.0 + 6.0 * smooth_phase))
    correction = Slerp([0.0, 1.0], correction_endpoints)(blend)
    base_path = Slerp(phase, Rotation.from_matrix(base_rotations))(phase)
    corrected = (correction * base_path).as_matrix()
    corrected[0] = np.asarray(start_rotation, dtype=float)
    corrected[-1] = np.asarray(end_rotation, dtype=float)
    return corrected


def _solve_clearance_qp(normal, rhs, constraints, heights, *, row_metadata=None,
                        allowed_residual_m=None, tolerance_m=1e-6):
    """Minimize the smooth-path objective and report every fixed-row conflict."""
    constraints = np.asarray(constraints, dtype=float)
    heights = np.asarray(heights, dtype=float)
    if constraints.ndim != 2 or heights.shape != (constraints.shape[0],):
        raise ValueError("净空 QP 约束矩阵与高度向量尺寸不一致")
    allowed = (np.zeros_like(heights) if allowed_residual_m is None
               else np.asarray(allowed_residual_m, dtype=float))
    if allowed.shape != heights.shape or np.any(allowed < 0) or not np.isfinite(allowed).all():
        raise ValueError("净空 QP 容许残差须与约束行一一对应且有限非负")
    metadata = ([{} for _ in heights] if row_metadata is None else list(row_metadata))
    if len(metadata) != len(heights):
        raise ValueError("净空 QP 约束行元数据长度不匹配")

    coefficients = np.linalg.solve(normal, rhs)
    initial_residual = heights - constraints @ coefficients
    influence = np.linalg.solve(normal, constraints.T).T
    diagonal = np.einsum("ij,ij->i", constraints, influence)
    zero_dof = diagonal <= 1e-11
    zero_conflicts = zero_dof & (initial_residual - allowed > tolerance_m)

    def row_record(index, residual, *, true_conflict=False):
        return {
            "row": int(index),
            **metadata[index],
            "required_correction_m": float(heights[index]),
            "unmet_requirement_m": float(residual),
            "allowed_residual_m": float(allowed[index]),
            "incompatibility_beyond_allowance_m": float(max(0.0, residual - allowed[index])),
            "true_incompatibility": bool(true_conflict),
        }

    zero_rows = [row_record(i, initial_residual[i], true_conflict=zero_conflicts[i])
                 for i in np.flatnonzero(zero_dof)
                 if initial_residual[i] > tolerance_m or allowed[i] > 0.0]
    report = {
        "feasible": True,
        "iterations": 0,
        "zero_dof_row_count": int(np.count_nonzero(zero_dof)),
        "zero_dof_positive_requirement_count": int(np.count_nonzero(
            zero_dof & (initial_residual > tolerance_m))),
        "zero_dof_microbias_within_allowance_count": int(np.count_nonzero(
            zero_dof & (initial_residual > tolerance_m) & ~zero_conflicts)),
        "zero_dof_conflict_count": int(np.count_nonzero(zero_conflicts)),
        "zero_dof_rows": zero_rows,
        "skipped_due_to_fixed_row_conflict": bool(np.any(zero_conflicts)),
        "max_raw_residual_m": float(np.max(initial_residual, initial=0.0)),
        "max_residual_beyond_allowance_m": float(np.max(initial_residual - allowed, initial=0.0)),
        "residual_tolerance_m": float(tolerance_m),
        "iteration_limit": 50000,
    }
    if np.any(zero_conflicts):
        report["feasible"] = False
        report["failure"] = "fixed zero-degree-of-freedom rows require clearance beyond the endpoint allowance"
        report["incompatible_rows"] = [zero_rows_i for zero_rows_i in zero_rows
                                        if zero_rows_i["true_incompatibility"]]
        return coefficients, report

    usable = ~zero_dof
    if np.any(usable):
        usable_constraints = constraints[usable]
        usable_heights = heights[usable]
        usable_influence = influence[usable]
        usable_diagonal = diagonal[usable]
        dual = np.zeros(len(usable_heights))
        converged = False
        for iteration in range(50000):
            maximum_dual_change = 0.0
            violation = usable_heights - usable_constraints @ coefficients
            for row in np.flatnonzero((violation > -1e-5) | (dual > 0)):
                residual = usable_heights[row] - usable_constraints[row] @ coefficients
                amount = max(-dual[row], residual / usable_diagonal[row])
                if amount:
                    dual[row] += amount
                    coefficients += amount * usable_influence[row]
                    maximum_dual_change = max(maximum_dual_change, abs(amount))
            violation = usable_heights - usable_constraints @ coefficients
            if (np.max(violation, initial=0.0) <= tolerance_m
                    and maximum_dual_change <= 1e-8):
                converged = True
                break
        report["iterations"] = int(iteration + 1)
    else:
        converged = True

    residual = heights - constraints @ coefficients
    excess = residual - allowed
    failing = excess > tolerance_m
    report.update({
        "feasible": bool(converged and not np.any(failing)),
        "converged": bool(converged),
        "max_raw_residual_m": float(np.max(residual, initial=0.0)),
        "max_residual_beyond_allowance_m": float(np.max(excess, initial=0.0)),
        "failing_row_count": int(np.count_nonzero(failing)),
        "failing_rows": [row_record(i, residual[i], true_conflict=True)
                         for i in np.flatnonzero(failing)],
    })
    if not converged:
        report["failure"] = "clearance QP did not converge"
    elif np.any(failing):
        report["failure"] = "clearance QP leaves original sampled constraints unsatisfied"
    return coefficients, report


class SwingPathInfeasibleError(ValueError):
    """Raised when every rising-edge path violates whole-shoe clearance."""


class SwingClearanceInfeasibleError(RuntimeError):
    """Raised when a swing path cannot satisfy its full sampled clearance envelope."""

    def __init__(self, report):
        self.report = report
        super().__init__(
            "摆动净空样条不可行："
            f"固定端点冲突 {report.get('zero_dof_conflict_count', 0)} 行，"
            f"全采样约束残差 {report.get('max_residual_beyond_allowance_m', 0.0) * 1000:.3f} mm"
        )


def fit_swing_clearance_profile(geometry, side, time_s, phase, base_positions_m,
                                base_rotations, swing_clearance_m, *,
                                start_rotation=None, end_rotation=None,
                                endpoint_tolerance_m=0.002, strict=True,
                                joint_swing_clearance=False):
    """Fit a smooth vertical swing target along the supplied, endpoint-matched foot path."""
    time_s = np.asarray(time_s, dtype=float)
    phase = np.asarray(phase, dtype=float)
    base_positions_m = np.asarray(base_positions_m, dtype=float)
    base_rotations = np.asarray(base_rotations, dtype=float)
    if (time_s.ndim != 1 or phase.shape != time_s.shape
            or base_positions_m.shape != (len(time_s), 3)
            or base_rotations.shape != (len(time_s), 3, 3)
            or len(time_s) < 2 or np.any(np.diff(time_s) <= 0)
            or np.any(np.diff(phase) <= 0)):
        raise ValueError("摆动净空样条须提供严格递增的时间与相位，以及同长度的足部位姿")
    if not np.isfinite(endpoint_tolerance_m) or endpoint_tolerance_m < 0:
        raise ValueError("摆动端点净空容差须为有限非负值")
    endpoint_rotations_corrected = start_rotation is not None or end_rotation is not None
    if endpoint_rotations_corrected and (start_rotation is None or end_rotation is None):
        raise ValueError("端点旋转校正须同时提供起点与终点旋转")
    if endpoint_rotations_corrected:
        base_rotations = correct_swing_endpoint_rotations(
            phase, base_rotations, start_rotation, end_rotation,
        )

    knots = _clamped_knots(1.0, _SWING_CONTROL_POINTS, _SWING_DEGREE)
    sample_phase = np.linspace(0.0, 1.0, _SWING_CHECK_SAMPLES)
    basis = _spline_basis(sample_phase, knots, _SWING_DEGREE)
    sample_positions = np.column_stack([
        np.interp(sample_phase, phase, base_positions_m[:, axis]) for axis in range(3)
    ])
    rotation_path = Slerp(phase, Rotation.from_matrix(base_rotations))
    sample_rotations = rotation_path(sample_phase).as_matrix()

    floor_m = np.full(len(sample_phase), -np.inf)
    limiting_surfaces = [None] * len(sample_phase)
    for index, (position_m, rotation) in enumerate(zip(sample_positions, sample_rotations)):
        clearances = geometry.get_box_clearance_by_surface(side, position_m, rotation)
        if clearances:
            surface_name, clearance_m = min(clearances.items(), key=lambda item: item[1])
            floor_m[index] = position_m[2] - clearance_m
            limiting_surfaces[index] = str(surface_name)

    clearance_floor_m = floor_m.copy()
    clearance_source_index = np.arange(len(sample_phase), dtype=int)
    projected_foot_length_m = max(
        float(np.ptp(geometry.feet_corners_m[side] @ rotation.T[:, 0]))
        for rotation in sample_rotations
    )
    ramped_transitions = 0
    maximum_ramped_rise_m = 0.0
    for index in range(1, len(sample_phase)):
        if not np.isfinite(floor_m[index]):
            continue
        previous_m = (clearance_floor_m[index - 1] if np.isfinite(clearance_floor_m[index - 1])
                      else sample_positions[index - 1, 2])
        rise_m = float(floor_m[index] - previous_m)
        if rise_m <= 0.025:
            continue
        direction = np.sign(sample_positions[index, 0] - sample_positions[index - 1, 0])
        if direction == 0:
            continue
        start = index - 1
        while (start > 0
               and direction * (sample_positions[index, 0] - sample_positions[start, 0])
               < projected_foot_length_m):
            start -= 1
        travel_m = direction * (sample_positions[index, 0] - sample_positions[start, 0])
        if travel_m <= 1e-9:
            continue
        start_floor_m = (clearance_floor_m[start] if np.isfinite(clearance_floor_m[start])
                         else sample_positions[start, 2])
        phase_ramp = np.clip(
            direction * (sample_positions[start:index + 1, 0] - sample_positions[start, 0]) / travel_m,
            0.0, 1.0,
        )
        ramp = start_floor_m + rise_m * _smooth_step(phase_ramp)
        existing = clearance_floor_m[start:index + 1]
        existing = np.where(np.isfinite(existing), existing, -np.inf)
        replace_rows = ramp > existing
        clearance_floor_m[start:index + 1] = np.maximum(existing, ramp)
        source_rows = clearance_source_index[start:index + 1]
        source_rows[replace_rows] = index
        clearance_source_index[start:index + 1] = source_rows
        ramped_transitions += 1
        maximum_ramped_rise_m = max(maximum_ramped_rise_m, rise_m)

    lift = (4.0 * sample_phase * (1.0 - sample_phase)) ** 3
    desired_m = sample_positions[:, 2] + float(swing_clearance_m) * lift
    control_m = np.zeros(_SWING_CONTROL_POINTS)
    control_m[0] = base_positions_m[0, 2]
    control_m[-1] = base_positions_m[-1, 2]
    fixed_m = basis @ control_m
    free = basis[:, 1:-1]
    smooth = np.diff(np.eye(_SWING_CONTROL_POINTS), n=3, axis=0)
    smooth_free = smooth[:, 1:-1]
    normal = free.T @ free + 5.0 * smooth_free.T @ smooth_free
    rhs = free.T @ (desired_m - fixed_m) - 5.0 * smooth_free.T @ (smooth @ control_m)
    actual_finite = np.isfinite(floor_m)
    finite = np.isfinite(clearance_floor_m)
    if np.any(finite):
        required_m = clearance_floor_m[finite] + min(0.009, float(swing_clearance_m)) * lift[finite]
        row_indices = np.flatnonzero(finite)
        sample_time_s = np.interp(sample_phase, phase, time_s)
        row_metadata = [{
            "phase": float(sample_phase[index]),
            "time_s": float(sample_time_s[index]),
            "limiting_surface": limiting_surfaces[index],
            "envelope_source_phase": float(sample_phase[clearance_source_index[index]]),
            "envelope_source_time_s": float(sample_time_s[clearance_source_index[index]]),
            "envelope_source_surface": limiting_surfaces[clearance_source_index[index]],
            "row_region": ("endpoint" if index in (0, len(sample_phase) - 1) else "swing_interior"),
        } for index in row_indices]
        allowed_residual_m = np.zeros(len(row_indices))
        endpoint_rows = (row_indices == 0) | (row_indices == len(sample_phase) - 1)
        allowed_residual_m[endpoint_rows] = float(endpoint_tolerance_m)
        if joint_swing_clearance:
            from .joint_swing_clearance import solve_swing_clearance_qp
            solve_clearance = solve_swing_clearance_qp
        else:
            solve_clearance = _solve_clearance_qp
        solved, qp_report = solve_clearance(
            normal, rhs, free[finite], required_m - fixed_m[finite],
            row_metadata=row_metadata, allowed_residual_m=allowed_residual_m,
        )
        if not qp_report["feasible"] and strict:
            raise SwingClearanceInfeasibleError(qp_report)
        control_m[1:-1] = solved
    else:
        control_m[1:-1] = np.linalg.solve(normal, rhs)
        qp_report = {
            "feasible": True, "iterations": 0, "zero_dof_row_count": 0,
            "zero_dof_positive_requirement_count": 0,
            "zero_dof_microbias_within_allowance_count": 0,
            "zero_dof_conflict_count": 0, "zero_dof_rows": [],
            "max_raw_residual_m": 0.0,
            "max_residual_beyond_allowance_m": 0.0,
            "failing_row_count": 0, "failing_rows": [],
        }

    sample_height_m = basis @ control_m
    target_height_m = _spline_basis(phase, knots, _SWING_DEGREE) @ control_m
    margin_m = sample_height_m[actual_finite] - floor_m[actual_finite]
    velocity_mps = np.diff(target_height_m) / np.diff(time_s)
    acceleration_mps2 = np.diff(velocity_mps) / (0.5 * (np.diff(time_s)[:-1] + np.diff(time_s)[1:]))
    return target_height_m, {
        "geometry_samples": int(_SWING_CHECK_SAMPLES),
        "minimum_target_clearance_m": float(np.min(margin_m)) if margin_m.size else None,
        "minimum_base_clearance_m": float(np.min(
            sample_positions[actual_finite, 2] - floor_m[actual_finite]))
        if np.any(actual_finite) else None,
        "clearance_envelope_samples": int(np.count_nonzero(finite)),
        "peak_added_height_m": float(np.max(sample_height_m - sample_positions[:, 2], initial=0.0)),
        "minimum_added_height_m": float(np.min(sample_height_m - sample_positions[:, 2])),
        "projected_foot_length_m": projected_foot_length_m,
        "ramped_clearance_transition_count": ramped_transitions,
        "maximum_ramped_clearance_rise_m": maximum_ramped_rise_m,
        "max_native_vertical_step_mm": float(1000.0 * np.max(np.abs(np.diff(target_height_m)), initial=0.0)),
        "max_native_vertical_speed_mps": float(np.max(np.abs(velocity_mps), initial=0.0)),
        "max_native_vertical_acceleration_mps2": float(np.max(np.abs(acceleration_mps2), initial=0.0)),
        "endpoint_rotations_corrected": bool(endpoint_rotations_corrected),
        "endpoint_penetration_allowance_m": float(endpoint_tolerance_m),
        "clearance_qp": qp_report,
    }


def _minimum_swing_gap(geometry, side, time_s, positions_m, rotations):
    """Check the native samples and their 2 ms interpolants, including both endpoints."""
    query = np.unique(np.r_[time_s, np.arange(time_s[0], time_s[-1], 0.002)])
    points = np.column_stack([np.interp(query, time_s, x) for x in positions_m.T])
    frames = Slerp(time_s, Rotation.from_matrix(rotations))(query).as_matrix()
    gaps = np.array([geometry.get_box_clearance(side, p, r) for p, r in zip(points, frames)])
    return float(np.min(gaps[np.isfinite(gaps)], initial=np.inf))


def fit_swing_path(geometry, side, time_s, phase, base_positions_m, rotations,
                   swing_clearance_m, *, retime_upward=False, joint_swing_clearance=False):
    """Couple toe progression to foot orientation and vertical clearance on rising edges.

    The original motion and a family of delayed forefoot paths share the same
    contact poses and event clock. Rank feasible paths by peak 3-D center speed.
    """
    def solve_height(positions):
        height, report = fit_swing_clearance_profile(
            geometry, side, time_s, phase, positions, rotations, swing_clearance_m,
            **({"joint_swing_clearance": True} if joint_swing_clearance else {}),
        )
        path = positions.copy()
        path[:, 2] = height
        return path, report

    if not retime_upward:
        return solve_height(base_positions_m)
    # Corner projections change with pitch, yaw and roll. The leading corner
    # may change during swing even if the shoe center has not moved.
    offsets = np.max(rotations[:, 0, :] @ geometry.feet_corners_m[side].T, axis=1)
    front = base_positions_m[:, 0] + offsets
    edges = [after.shape.start_x_m for before, after in zip(geometry.surfaces, geometry.surfaces[1:])
             if after.shape.start_z_m > before.shape.end_z_m + 1e-8
             and front[0] < after.shape.start_x_m < front[-1]]
    if not edges:
        return solve_height(base_positions_m)

    dt = np.diff(time_s)
    best = None
    best_speed = np.inf
    evaluated = 0
    original_speed = None
    failures = 0
    original_error = None
    for onset in (None, *range(len(time_s) - 1)):
        positions = base_positions_m.copy()
        if onset is not None:
            fraction = (time_s - time_s[onset]) / (time_s[-1] - time_s[onset])
            leading = front[0] + (front[-1] - front[0]) * _smooth_step(fraction)
            positions[1:-1, 0] = leading[1:-1] - offsets[1:-1]
            # Horizontal speed alone bounds the achievable 3-D speed from below.
            if np.max(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1) / dt) >= best_speed:
                continue
        evaluated += 1
        try:
            path, report = solve_height(positions)
        except SwingClearanceInfeasibleError as exc:
            if onset is None:
                original_error = exc
            failures += 1
            continue
        speed = float(np.max(np.linalg.norm(np.diff(path, axis=0), axis=1) / dt))
        if onset is None:
            original_speed = speed
        if speed >= best_speed:
            continue
        gap = _minimum_swing_gap(geometry, side, time_s, path, rotations)
        if not np.isfinite(gap) or gap < -0.002:
            failures += 1
            continue
        best_speed = speed
        best = path, report, onset, gap
    if best is None:
        if original_error is not None:
            raise original_error
        raise SwingPathInfeasibleError("上行摆动的全部推进候选均未满足整鞋净空要求")
    path, report, onset, gap = best
    report["forefoot_timing"] = {
        "upward_edges_m": [float(x) for x in edges],
        "evaluated_paths": evaluated, "rejected_clearance": failures,
        "retimed": onset is not None,
        "onset_s": None if onset is None else float(time_s[onset]),
        "original_peak_speed_mps": original_speed,
        "peak_speed_mps": best_speed, "minimum_interpolated_gap_m": gap,
    }
    return path, report
