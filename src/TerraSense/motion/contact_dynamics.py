"""Offline centroidal contact diagnostics for replayed TerraSense poses.

The wrench check uses an inscribed polygonal approximation of Coulomb friction
at the measured near-contact foot loci. It checks whole-body Newton–Euler
balance for a prescribed motion. Joint actuation, compliance, impacts, and
closed-loop stability are outside this calculation.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.optimize import nnls

from TerraSense.motion.support_polygon import get_support_horizontal_slice
from TerraSense.motion.support_polygon import _get_model_refs, _get_terrain_tops, inspect_support_trajectory


_CONE_SIDES = 8
_CONTACT_MATCH_TOLERANCE_M = 1e-7
_WRENCH_RESIDUAL_LIMIT = 0.001
_WRENCH_LENGTH_SCALE_M = 1.0


@dataclass(frozen=True)
class ContactDynamicsFrame:
    """Native-clock diagnostic values. A skipped result retains its reason."""

    time_s: float
    status: str
    support_mode: str
    required_force_n: tuple[float, float, float] | None = None
    required_moment_nm: tuple[float, float, float] | None = None
    force_only_residual_n: float | None = None
    wrench_force_residual_n: float | None = None
    wrench_moment_residual_nm: float | None = None
    force_only_feasible: bool | None = None
    wrench_feasible: bool | None = None
    xcom_world_xy_m: tuple[float, float] | None = None
    xcom_rear_margin_m: float | None = None


def _central_difference(values, time_s):
    """Differentiate at native nonuniform times with three-point quadratic weights."""
    dt_before_s, dt_after_s = np.diff(time_s)[:-1, None], np.diff(time_s)[1:, None]
    before = (values[1:-1] - values[:-2]) / dt_before_s
    after = (values[2:] - values[1:-1]) / dt_after_s
    derivatives = np.full_like(values, np.nan)
    derivatives[1:-1] = (dt_after_s * before + dt_before_s * after) / (dt_before_s + dt_after_s)
    return derivatives


def _get_centroidal_state(model, qpos, time_s, pelvis):
    """Get CoM velocity and angular momentum about CoM in global coordinates."""
    data = mujoco.MjData(model)
    velocity = np.full((len(time_s), 3), np.nan)
    momentum = velocity.copy()
    backward = np.empty(model.nv)
    forward = np.empty(model.nv)
    for i in range(1, len(time_s) - 1):
        dt_before_s = time_s[i] - time_s[i - 1]
        dt_after_s = time_s[i + 1] - time_s[i]
        # Both secants originate at the current pose, in its generalized velocity tangent.
        mujoco.mj_differentiatePos(model, backward, dt_before_s, qpos[i], qpos[i - 1])
        mujoco.mj_differentiatePos(model, forward, dt_after_s, qpos[i], qpos[i + 1])
        data.qpos[:] = qpos[i]
        data.qvel[:] = (dt_before_s * forward - dt_after_s * backward) / (dt_before_s + dt_after_s)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_subtreeVel(model, data)
        velocity[i] = data.subtree_linvel[pelvis]
        momentum[i] = data.subtree_angmom[pelvis]
    return velocity, momentum


def _get_contact_friction(model, geom_a, geom_b, named_pairs):
    named = named_pairs.get(tuple(sorted((geom_a, geom_b))))
    if named is not None:
        return float(min(model.pair_friction[named, :2])) if model.pair_dim[named] > 1 else 0.0
    priority_a, priority_b = model.geom_priority[[geom_a, geom_b]]
    active = [geom_a, geom_b] if priority_a == priority_b else [geom_a if priority_a > priority_b else geom_b]
    return float(max(model.geom_friction[active, 0])) if max(model.geom_condim[active]) > 1 else 0.0


def _point_belongs_to_top(point, top):
    if abs(point[2] - top.height_at(point[:2])) > _CONTACT_MATCH_TOLERANCE_M:
        return False
    if top.border_xy_m is None:
        return True
    border = top.border_xy_m
    edges = np.roll(border, -1, axis=0) - border
    delta = point[:2] - border
    area_m2 = edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0]
    return bool(np.all(area_m2 >= -_CONTACT_MATCH_TOLERANCE_M * np.linalg.norm(edges, axis=1)))


def _build_wrench_columns(point_m, center_m, normal, friction):
    """Return normalized-force rays and their moments around the measured CoM."""
    axis = np.eye(3)[int(abs(normal).argmin())]
    tangent = axis - normal * (normal @ axis)
    tangent /= np.linalg.norm(tangent)
    across = np.cross(normal, tangent)
    angles_rad = np.arange(_CONE_SIDES) * (2 * np.pi / _CONE_SIDES)
    tangent_rays = np.cos(angles_rad)[:, None] * tangent + np.sin(angles_rad)[:, None] * across
    rays = normal + friction * tangent_rays if friction > 0 else normal[None, :]
    moments_m = np.cross(point_m - center_m, rays)
    return np.column_stack((rays, moments_m / _WRENCH_LENGTH_SCALE_M)).T


def _build_contact_matrix(frame, foot_ids, tops_by_geom, pair_friction):
    columns = []
    seen = set()
    for patch, foot_id in zip(frame.feet, foot_ids, strict=True):
        for geom_id in patch.terrain_geom_ids:
            for top in tops_by_geom[geom_id]:
                friction = pair_friction[foot_id, geom_id]
                for point_m in map(np.asarray, patch.points_world_m):
                    if not _point_belongs_to_top(point_m, top):
                        continue
                    key = tuple(np.round(np.r_[point_m, top.normal, friction], 9))
                    if key not in seen:
                        columns.append(_build_wrench_columns(point_m, frame.com_world_m, top.normal, friction))
                        seen.add(key)
    return np.column_stack(columns) if columns else None


def _get_residual(columns, target):
    loads, _ = nnls(columns, target, maxiter=20 * columns.shape[1])
    return columns @ loads - target


def _get_phase_signature(frame):
    return tuple((patch.mode, patch.terrain_geom_ids) for patch in frame.feet)


def inspect_contact_dynamics(model, qpos, time_s, *, support_frames=None, pendulum_length_m=None):
    """Read native poses, support and contact Newton–Euler residuals.

    Forces act only at foot support points with non-negative normal loads.
    Geometric foot gaps use the same admission tolerance as the support audit.
    Each contact's max isotropic tangential-to-normal ratio is its MuJoCo slide
    friction (the lesser slide coefficient for an anisotropic explicit pair).
    Residual pass uses 0.1% of model bodyweight for force and 0.1% of bodyweight
    times 1 m for moment. This tests a candidate load distribution offline.

    A centered estimate uses two neighbor poses on each side when acceleration
    and momentum changes are formed. Five-frame stencils spanning a change in
    contact mode or supporting geom IDs are held out because point accelerations
    across an impulsive transition depend on the derivative window. Optional
    XCoM uses the stated effective pendulum length on horizontal coplanar support.
    """
    qpos, time_s = np.asarray(qpos, dtype=float), np.asarray(time_s, dtype=float)
    if (time_s.ndim != 1 or qpos.shape != (len(time_s), model.nq) or len(time_s) < 5
            or not np.all(np.isfinite(qpos)) or not np.all(np.isfinite(time_s))
            or not np.all(np.diff(time_s) > 0)):
        raise ValueError("动力学读回需要至少五帧有限姿态及严格递增原生时钟。")
    if pendulum_length_m is not None and (not np.isfinite(pendulum_length_m) or pendulum_length_m <= 0):
        raise ValueError("倒立摆有效长度须为正的有限米数。")
    gravity = model.opt.gravity.copy()
    g = np.linalg.norm(gravity)
    if g <= 0:
        raise ValueError("动力学读回需要非零模型重力。")
    pelvis, foot_ids = _get_model_refs(model)
    mass = float(model.body_subtreemass[pelvis])
    weight_n = mass * g
    support = inspect_support_trajectory(model, qpos, time_s=time_s) if support_frames is None else support_frames
    if len(support) != len(time_s) or any(frame.time_s != time for frame, time in zip(support, time_s, strict=True)):
        raise ValueError("动力学读回的支撑域与轨迹原生时钟须逐帧一致。")
    static = mujoco.MjData(model)
    mujoco.mj_kinematics(model, static)
    tops_by_geom = {}
    for top in _get_terrain_tops(model, static, foot_ids):
        tops_by_geom.setdefault(top.geom_id, []).append(top)
    named_pairs = {tuple(sorted((int(a), int(b)))): i
                   for i, (a, b) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True))}
    pair_friction = {(foot_id, geom_id): _get_contact_friction(model, foot_id, geom_id, named_pairs)
                     for foot_id in foot_ids for geom_id in tops_by_geom}
    velocity, momentum = _get_centroidal_state(model, qpos, time_s, pelvis)
    acceleration = _central_difference(velocity, time_s)
    angular_rate = _central_difference(momentum, time_s)
    signatures = [_get_phase_signature(frame) for frame in support]

    out = []
    for i, frame in enumerate(support):
        common = {"time_s": float(time_s[i]), "support_mode": frame.support_mode}
        if pendulum_length_m is not None and frame.coplanar_horizontal and np.all(np.isfinite(velocity[i])):
            xcom = np.asarray(frame.com_world_m[:2]) + velocity[i, :2] * np.sqrt(pendulum_length_m / g)
            interval = get_support_horizontal_slice(frame.vertices_world_xy_m, xcom[1])
            common["xcom_world_xy_m"] = tuple(map(float, xcom))
            common["xcom_rear_margin_m"] = float(xcom[0] - interval[0]) if interval is not None else None
        if not frame.vertices_world_xy_m:
            out.append(ContactDynamicsFrame(status="no_geometric_support", **common))
            continue
        if i < 2 or i >= len(time_s) - 2:
            out.append(ContactDynamicsFrame(status="endpoint", **common))
            continue
        if any(signature != signatures[i] for signature in signatures[i - 2:i + 3]):
            out.append(ContactDynamicsFrame(status="contact_transition", **common))
            continue
        columns = _build_contact_matrix(frame, foot_ids, tops_by_geom, pair_friction)
        if columns is None:
            out.append(ContactDynamicsFrame(status="unmatched_contact_top", **common))
            continue

        force_n = mass * (acceleration[i] - gravity)
        target = np.r_[force_n / weight_n, angular_rate[i] / (weight_n * _WRENCH_LENGTH_SCALE_M)]
        try:
            force_only_error = np.linalg.norm(_get_residual(columns[:3], target[:3]))
            residual = _get_residual(columns, target)
        except (RuntimeError, np.linalg.LinAlgError):
            out.append(ContactDynamicsFrame(status="contact_load_solver_failed", **common))
            continue
        force_error, moment_error = np.linalg.norm(residual[:3]), np.linalg.norm(residual[3:])
        out.append(ContactDynamicsFrame(
            status="evaluated", required_force_n=tuple(map(float, force_n)),
            required_moment_nm=tuple(map(float, angular_rate[i])),
            force_only_residual_n=float(weight_n * force_only_error),
            wrench_force_residual_n=float(weight_n * force_error),
            wrench_moment_residual_nm=float(weight_n * _WRENCH_LENGTH_SCALE_M * moment_error),
            force_only_feasible=bool(force_only_error <= _WRENCH_RESIDUAL_LIMIT),
            wrench_feasible=bool(max(force_error, moment_error) <= _WRENCH_RESIDUAL_LIMIT), **common,
        ))
    return tuple(out)
