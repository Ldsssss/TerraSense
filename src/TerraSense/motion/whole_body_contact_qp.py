"""Full-route whole-body pose QP with articulated foot contact and terrain sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .individual_gait import get_prior_key, get_rate_limits
from .gait import POSE_RATE_HZ, _DWELL_S, _smooth_step
from .ik import FOOT_REFERENCES
from .reference_smoothing import relative_velocity_error
from .thorax_marker_alignment import align_thorax_marker_pitch


_TORSO_JOINTS = ("upper_body_pitch", "upper_body_roll", "upper_body_yaw")
_JOINT_RATE_DEGPS_BY_SUFFIX = {
    "hip_external": 320.0,
    "hip_abduction": 320.0,
    "hip_flexion": 480.0,
    "knee_flexion": 580.0,
    "ankle_dorsiflexion": 460.0,
    "ankle_inversion": 320.0,
}
_POSE_ANGLE_SCALE_DEGPS_BY_SUFFIX = {
    "hip_external": 12.0,
    "hip_abduction": 12.0,
    "hip_flexion": 7.0,
    "knee_flexion": 9.0,
    "ankle_dorsiflexion": 7.0,
    "ankle_inversion": 12.0,
}
_MAX_KKT_PASSES = 120


def _pose_tracking_weights(scalar_joint_names):
    """Return prototype pose-error scales in the model's scalar-joint order."""
    weights = np.r_[1.0 / np.array([0.016, 0.020, 0.025]),
                    1.0 / np.array([0.08, 0.12, 0.12]),
                    np.empty(len(scalar_joint_names))]
    for order, joint_name in enumerate(scalar_joint_names):
        suffix = joint_name.split("_", 1)[1] if "_" in joint_name else joint_name
        if suffix in _POSE_ANGLE_SCALE_DEGPS_BY_SUFFIX:
            angle_scale_rad = np.deg2rad(_POSE_ANGLE_SCALE_DEGPS_BY_SUFFIX[suffix])
        elif joint_name in _TORSO_JOINTS:
            angle_scale_rad = 0.3
        else:
            raise ValueError(f"未登记关节姿态误差尺度：{joint_name}")
        weights[6 + order] = 1.0 / angle_scale_rad
    weights[:3] *= [2.2, 1.6, 1.]
    weights[3:6] *= 7.
    for i, name in enumerate(scalar_joint_names):
        if name.split("_", 1)[-1] in ("hip_flexion", "knee_flexion", "ankle_dorsiflexion"):
            weights[6 + i] *= 4.5
    return weights


def _assemble_temporal_objective(
        *, frame_count, weight_matrix, target_difference, objective, target, scaled_differences,
        scaled_increment, smooth_multiplier, second_difference,
        acceleration_scale, com_jacobian, current_com, fitted_az,
        increments, rate_bound, reference_qpos, scalar_qpos, scalar_joint_names):
    """Assemble temporal QP rows with the fitted motion and CoM targets."""
    rows = [weight_matrix, objective, 0.5 * scaled_differences]
    targets = [
        weight_matrix @ np.asarray(target_difference).ravel(),
        target,
        -0.5 * scaled_increment,
    ]
    if frame_count < 3:
        return sparse.vstack(rows, format="csr"), np.concatenate(targets)

    relative_error = relative_velocity_error(
        increments, rate_bound, reference_qpos, scalar_qpos, scalar_joint_names,
    )
    rows.extend((
        smooth_multiplier * (second_difference @ scaled_differences),
        acceleration_scale @ com_jacobian,
    ))
    acceleration_target = -acceleration_scale @ current_com
    fitted_az = np.asarray(fitted_az, dtype=float)
    expected_az_count = frame_count - 2
    if fitted_az.shape != (expected_az_count,) or not np.isfinite(fitted_az).all():
        raise ValueError(
            f"拟合质心竖直加速度应为 {expected_az_count} 个有限目标，实际为 {fitted_az.shape}"
        )
    # The z acceleration scale is 1 m/s², so the target is in the same
    # normalized coordinates as the existing third block of acceleration rows.
    acceleration_target[-3 * expected_az_count + 2::3] += fitted_az
    targets.extend((
        -smooth_multiplier * (second_difference @ relative_error),
        acceleration_target,
    ))
    return sparse.vstack(rows, format="csr"), np.concatenate(targets)


def _prioritize_active_set_updates(violations, add, signed_dual, drop_local, iteration, *,
                                   single_change=False):
    """Use one eligible change after the initial batch passes or throughout a retry."""
    add = np.asarray(add, dtype=bool).copy()
    drop_local = np.asarray(drop_local, dtype=bool).copy()
    if single_change or iteration >= 6:
        if np.any(add):
            worst = int(np.argmax(np.where(add, violations, -np.inf)))
            add[:] = False
            add[worst] = True
            drop_local[:] = False
        elif np.any(drop_local):
            worst = int(np.argmin(np.where(drop_local, signed_dual, np.inf)))
            drop_local[:] = False
            drop_local[worst] = True
    return add, drop_local


def _should_retry_failed_update(completed_updates, iteration_limit, retry_limit, failure):
    """Retry one failed post-initial QP when its original budget is 240."""
    return bool(
        completed_updates > 0 and iteration_limit == 240
        and retry_limit is not None and failure is not None
    )


@dataclass(frozen=True)
class EventBodyPrior:
    qpos: np.ndarray
    chest_rotation: np.ndarray
    report: dict


def _pelvis_stride_offsets(problem, motion_atlas, nominal_stride_m):
    """Use a shared anatomical offset within each uninterrupted steady section.

    The pelvis prior already advances by each right-to-right footprint span.
    Only the anatomical offset depends on the typical stride. A crossing or
    inserted approach step may connect offsets, never estimate them.
    """
    from .terrain_step_limits import stair_transition_indices

    steps = problem.steps
    ids = [i for i, step in enumerate(steps) if step.side_index == 1 and not step.final]
    times = np.asarray(problem.time_s)
    correction = np.zeros(len(times))
    offsets = np.zeros(len(ids))
    spans = np.diff([steps[i].end.center_m[0] for i in ids])
    excluded = stair_transition_indices(problem)
    targets = getattr(problem, "step_targets", ())
    if targets:
        excluded.update(i for i, target in enumerate(targets) if target["phase"] != "steady")
    segments = [step.end.surface.segment.index for step in steps]
    steady = [
        b == a + 2 and steps[a+1].side_index == 0
        and all(segments[i] == segments[a] and i not in excluded for i in range(a+1, b+1))
        for a, b in zip(ids, ids[1:])
    ]
    # At a shared touchdown both adjacent steady strides must use the same
    # offset. The mean is the distance travelled in this section / stride count.
    first = 0
    while first < len(steady):
        if not steady[first]:
            first += 1
            continue
        end = first + 1
        while end < len(steady) and steady[end]:
            end += 1
        kind = steps[ids[first]].end.surface.segment.terrain
        scale = float(motion_atlas["terrains"][kind][8][0])
        offsets[first:end + 1] = (float(np.mean(spans[first:end])) - nominal_stride_m) * scale
        first = end

    if any(steady):
        # Include the original start and end stands. The same quintic blend as
        # the gait clock keeps position, velocity and acceleration continuous.
        knots = np.array([_DWELL_S, *[steps[i].touchdown_s for i in ids], steps[-1].touchdown_s])
        values = np.r_[0., offsets, 0.]
        if np.any(np.diff(knots) <= 0):
            raise ValueError("骨盆推进的起步、同脚触地与收步时钟必须严格递增")
        indices = np.clip(np.searchsorted(knots, times, side="right") - 1, 0, len(knots) - 2)
        u = (times - knots[indices]) / (knots[indices + 1] - knots[indices])
        correction = values[indices] + _smooth_step(u) * (values[indices + 1] - values[indices])
    return correction, {
        "same_side_event_count": len(ids),
        "applied": bool(any(steady)),
        "reason": "按同段稳态跨距计算骨盆相对足部偏置" if any(steady) else "没有同段完整稳态跨步",
        "nominal_stride_m": float(nominal_stride_m),
        "measured_same_side_spans_m": spans.tolist(),
        "right_touchdown_step_indices": ids,
        "steady_span_mask": steady,
        "event_offsets_m": offsets.tolist(),
        "max_root_x_correction_m": float(np.max(np.abs(correction), initial=0.0)),
    }


def _sample_thorax_marker_pitch(samples, phase):
    """Use the same closed right-stride C7 curve as the fitted gait prior."""
    curve = np.asarray(samples, dtype=float)
    if curve.shape != (101,) or not np.isfinite(curve).all():
        raise ValueError("骶骨到 C7 的倾角先验需要 101 个有限的角度值")
    axis = np.linspace(0., 1., len(curve))
    closed = curve - (curve[-1] - curve[0]) * (axis - 0.5)
    return np.deg2rad(PchipInterpolator(axis, closed)(phase))


def build_event_body_prior(model, problem, reference_qpos, motion_atlas, orientation_atlas,
                           motion_preferences) -> EventBodyPrior:
    """Retarget deployed pelvis/chest orientation curves on this route's event clock."""
    reference_qpos = np.asarray(reference_qpos, dtype=float)
    time_s = np.asarray(problem.time_s, dtype=float)
    if reference_qpos.shape != (len(time_s), model.nq):
        raise ValueError("事件人体先验需要与当前路线同长度的全身 qpos")
    steps = tuple(problem.steps)
    if not steps:
        raise ValueError("路线没有足印事件，无法建立事件时钟的人体先验")
    terrains = np.asarray([get_prior_key(step, motion_atlas) for step in steps], dtype=object)
    hits = np.asarray([step.touchdown_s for step in steps], dtype=float)
    if np.any(np.diff(hits) <= 0):
        raise ValueError("计划触地时钟必须严格递增")
    periods = np.diff(np.r_[_DWELL_S, hits])
    if np.any(periods <= 0):
        raise ValueError("触地事件与起步保持时长之间存在非正周期")

    clock_x = np.r_[0.0, hits, time_s[-1]]
    clock_y = np.r_[-hits[0] / periods[0], np.arange(len(hits)),
                    len(hits) - 1 + (time_s[-1] - hits[-1]) / periods[-1]]
    unique_x, unique_indices = np.unique(clock_x, return_index=True)
    coordinate = np.interp(time_s, unique_x, clock_y[unique_indices])
    envelope = (_smooth_step((time_s - _DWELL_S) / (1.3 * periods[0]))
                * _smooth_step((hits[-1] - time_s) / (1.4 * periods[-1])))
    left = np.clip(np.floor(coordinate).astype(int), 0, len(hits) - 1)
    right = np.minimum(left + 1, len(hits) - 1)
    fraction = _smooth_step(coordinate - left)
    phase = (coordinate * 0.5) % 1.0

    deployed_terrains = orientation_atlas.get("terrains", {})
    missing = sorted(set(terrains) - set(deployed_terrains))
    if missing:
        raise ValueError(f"胸廓方向先验缺少本路线地形：{', '.join(missing)}")
    orientation_values = np.zeros((len(time_s), 6))
    marker_pitch = np.zeros(len(time_s))
    curve_phase = np.linspace(0.0, 1.0, 101)
    for terrain_name, curve in deployed_terrains.items():
        curve = np.asarray(curve, dtype=float)
        if curve.shape != (6, len(curve_phase)):
            raise ValueError(f"地形 {terrain_name} 的胸廓/骨盆先验应为 6×101，实际为 {curve.shape}")
        weight = ((1.0 - fraction) * (terrains[left] == terrain_name)
                  + fraction * (terrains[right] == terrain_name))
        if not np.any(weight):
            continue
        marker_pitch += weight * _sample_thorax_marker_pitch(
            motion_atlas["terrains"][terrain_name][7], phase,
        )
        sampled = PchipInterpolator(curve_phase, curve, axis=1)(phase).T
        orientation_values += weight[:, None] * sampled
    orientation_values *= envelope[:, None]
    chest_rotation = Rotation.from_euler("YXZ", orientation_values[:, :3])
    pelvis_rotation = Rotation.from_euler("YXZ", orientation_values[:, 3:])
    # The upper-body origin is the sacrum. Its C7 vector has a subject-specific
    # neutral pitch, even when all three thorax joints have zero displacement.
    from TerraSense.models.human_7link.model import UPPER_C7_SITE
    c7_local = model.site(UPPER_C7_SITE).pos.copy()
    neutral_pitch = float(np.arctan2(c7_local[0], c7_local[2]))
    target_pitch = neutral_pitch + envelope * (marker_pitch - neutral_pitch)
    chest_rotation = align_thorax_marker_pitch(chest_rotation, c7_local, target_pitch)
    measured = chest_rotation.apply(c7_local)
    marker_error = np.arctan2(measured[:, 0], measured[:, 2]) - target_pitch

    root_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_root"))
    root_qpos = int(model.jnt_qposadr[root_id])
    calibrated = reference_qpos.copy()
    old_pelvis = Rotation.from_quat(
        reference_qpos[:, root_qpos + 3:root_qpos + 7], scalar_first=True,
    )
    asis_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pelvis_asis_ref"))
    if asis_id < 0:
        raise ValueError("人模缺少 pelvis_asis_ref，无法按骨盆标记校准事件方向")
    pelvis_body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
    if int(model.site_bodyid[asis_id]) != pelvis_body:
        raise ValueError("pelvis_asis_ref 必须固定在 pelvis 体段上")
    asis_local = model.site_pos[asis_id].copy()
    calibrated[:, root_qpos:root_qpos + 3] += old_pelvis.apply(asis_local) - pelvis_rotation.apply(asis_local)
    calibrated[:, root_qpos + 3:root_qpos + 7] = pelvis_rotation.as_quat(scalar_first=True)

    torso_qpos = []
    for name in _TORSO_JOINTS:
        joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"人模缺少铰链关节 {name}")
        torso_qpos.append(int(model.jnt_qposadr[joint_id]))
    relative_euler = (pelvis_rotation.inv() * chest_rotation).as_euler("YXZ")
    calibrated[:, torso_qpos] = relative_euler

    nominal_stride_m = 120.0 * float(motion_preferences["speed_mps"]) / float(motion_preferences["cadence_spm"])
    stride_correction, stride_report = _pelvis_stride_offsets(problem, motion_atlas, nominal_stride_m)
    calibrated[:, root_qpos] += stride_correction
    report = {
        "source": "runtime fitted multi-terrain orientation prior on the planned touchdown clock",
        "touchdown_event_count": len(steps), "terrain_names": sorted(set(terrains)),
        "pelvis_marker": "pelvis_asis_ref", "relative_torso_order": list(_TORSO_JOINTS),
        "pelvis_x_stride_correction": stride_report,
        "thorax_marker_pitch": {
            "source": "fitted gait prior channel 7, closed on right touchdown",
            "definition": "sacrum to C7, atan2(world x, world z)",
            "neutral_deg": float(np.rad2deg(neutral_pitch)),
            "max_projection_error_deg": float(np.rad2deg(np.max(np.abs(marker_error)))),
        },
    }
    return EventBodyPrior(calibrated, chest_rotation.as_matrix(), report)


def _cross3(a, b):
    """Cross product for individual 3D contact axes."""
    x, y, z = a
    u, v, w = b
    return np.array((y * w - z * v, z * u - x * w, x * v - y * u))


class _SparseRows:
    def __init__(self, frame_count: int, width: int):
        self.frame_count = frame_count
        self.width = width
        self.rows: list[np.ndarray] = []
        self.lower: list[np.ndarray] = []
        self.upper: list[np.ndarray] = []
        self.frame_indices: list[int] = []
        self.labels: list[str] = []

    def add(self, frame: int, row, lower, upper=None, label: str = "constraint") -> None:
        matrix = np.asarray(row, dtype=float).reshape(-1, self.width)
        self.rows.append(matrix)
        bound = self._bound(lower, len(matrix))
        self.lower.append(bound)
        self.upper.append(bound if upper is None else self._bound(upper, len(matrix)))
        self.frame_indices.extend([int(frame)] * len(matrix))
        self.labels.extend([str(label)] * len(matrix))

    @staticmethod
    def _bound(value, count):
        values = np.asarray(value, dtype=float).reshape(-1)
        return values if values.size == count else np.broadcast_to(values, (count,))

    def matrix(self):
        if not self.rows:
            return (sparse.csr_matrix((0, self.frame_count * self.width)),
                    np.empty(0), np.empty(0), [], np.empty(0, dtype=int))
        dense_rows = np.concatenate(self.rows, axis=0)
        frame_index = np.asarray(self.frame_indices, dtype=int)
        column_index = (np.arange(self.width)[None, :]
                        + frame_index[:, None] * self.width).ravel()
        matrix = sparse.csr_matrix((dense_rows.ravel(), column_index,
                                    np.arange(len(dense_rows) + 1) * self.width),
                                   shape=(len(dense_rows), self.frame_count * self.width))
        matrix.eliminate_zeros()
        return matrix, np.concatenate(self.lower), np.concatenate(self.upper), self.labels, frame_index


class WholeBodyContactCourseQp:
    """Linearized full-course pose solve using live route and fitted-prior inputs."""

    def __init__(self, model, problem, initial_qpos, reference_qpos, chest_goal_rotation,
                 foot_positions_m, foot_rotations, foot_contact, anchor_names,
                 anchor_targets_m, surface_names, com_soft_sigma_m, *, sample_rate_hz,
                 swing_reference_positions_m=None,
                 swing_reference_source="terrain_adjusted_fitted_motion_path",
                 osqp_iterations=240, first_update_osqp_iterations=None,
                 retry_failed_update_osqp_iterations=None,
                 active_set_tolerance=None, refine_contacts=False,
                 tolerance=1e-5):
        self.model = model
        self.problem = problem
        self.joint_rates, translation, rotation = get_rate_limits(problem.segment_targets)
        self.geometry = problem.geometry
        self.time_s = np.asarray(problem.time_s, dtype=float)
        self.initial_qpos = np.asarray(initial_qpos, dtype=float)
        self.reference_qpos = np.asarray(reference_qpos, dtype=float)
        self.chest_goal_rotation = np.asarray(chest_goal_rotation, dtype=float)
        self.foot_positions_m = np.asarray(foot_positions_m, dtype=float)
        self.swing_reference_positions_m = np.asarray(
            self.foot_positions_m if swing_reference_positions_m is None
            else swing_reference_positions_m,
            dtype=float,
        )
        self.swing_reference_source = str(swing_reference_source)
        self.foot_rotations = np.asarray(foot_rotations, dtype=float)
        self.foot_contact = np.asarray(foot_contact, dtype=bool)
        self.refine_contacts = refine_contacts
        self.anchor_names = np.asarray(anchor_names).astype(str)
        self.anchor_targets_m = np.asarray(anchor_targets_m, dtype=float)
        self.surface_names = np.asarray(surface_names).astype(str)
        self.com_sigma_m = np.asarray(com_soft_sigma_m, dtype=float)
        self.sample_rate_hz = float(sample_rate_hz)
        self.osqp_iterations = int(osqp_iterations)
        self.first_update_osqp_iterations = int(
            self.osqp_iterations if first_update_osqp_iterations is None
            else first_update_osqp_iterations
        )
        self.retry_failed_update_osqp_iterations = (
            None if retry_failed_update_osqp_iterations is None
            else int(retry_failed_update_osqp_iterations)
        )
        self.active_set_primal_tolerance = float(
            1e-7 if active_set_tolerance is None else active_set_tolerance
        )
        self.active_set_constraint_tolerance = float(
            1e-8 if active_set_tolerance is None else active_set_tolerance
        )
        self.tolerance = float(tolerance)
        if not np.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0:
            raise ValueError("运动偏好中的 sample_rate_hz 必须为正有限值")
        if (self.osqp_iterations <= 0 or self.first_update_osqp_iterations <= 0
                or (self.retry_failed_update_osqp_iterations is not None
                    and self.retry_failed_update_osqp_iterations <= 0)
                or not np.isfinite(self.active_set_primal_tolerance)
                or self.active_set_primal_tolerance <= 0
                or not np.isfinite(self.active_set_constraint_tolerance)
                or self.active_set_constraint_tolerance <= 0):
            raise ValueError("QP 迭代预算须为正整数，活动集容差须为正有限值")
        self.root_joint_id = int(mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_root",
        ))
        if self.root_joint_id < 0 or model.jnt_type[self.root_joint_id] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("whole-body course QP requires a free pelvis_root")
        self.root_qpos = int(model.jnt_qposadr[self.root_joint_id])
        self.root_dof = int(model.jnt_dofadr[self.root_joint_id])
        self.scalar_joint_ids = [
            joint for joint in range(model.njnt)
            if joint != self.root_joint_id and model.jnt_type[joint] in (
                mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE,
            )
        ]
        self.scalar_joint_ids.sort(key=lambda joint: int(model.jnt_qposadr[joint]))
        self.scalar_qpos = np.asarray([model.jnt_qposadr[j] for j in self.scalar_joint_ids], dtype=int)
        self.scalar_dofs = np.asarray([model.jnt_dofadr[j] for j in self.scalar_joint_ids], dtype=int)
        self.width = 6 + len(self.scalar_qpos)
        self.dof_indices = np.r_[np.arange(self.root_dof, self.root_dof + 6), self.scalar_dofs]
        self.lower = np.asarray([model.jnt_range[j, 0] for j in self.scalar_joint_ids])
        self.upper = np.asarray([model.jnt_range[j, 1] for j in self.scalar_joint_ids])
        if np.any(model.jnt_limited[self.scalar_joint_ids] == 0):
            raise ValueError("all scalar whole-body QP joints must have explicit range limits")
        self.torso_qpos = np.asarray([
            int(model.jnt_qposadr[int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))])
            for name in _TORSO_JOINTS
        ], dtype=int)
        lower_names = tuple(problem.refs.joint_qpos)
        expected = tuple(
            f"{side}_{joint}"
            for side in ("left", "right")
            for joint in _JOINT_RATE_DEGPS_BY_SUFFIX
        )
        if set(lower_names) != set(expected) or len(lower_names) != 12:
            raise ValueError(f"下肢关节引用与速率口径不匹配：{lower_names}")
        self.lower_qpos = {name: int(index) for name, index in problem.refs.joint_qpos.items()}
        self.lower_rate_by_qpos = {
            self.lower_qpos[name]: np.deg2rad(self.joint_rates[name.split("_", 1)[1]])
            for name in lower_names
        }
        dt = np.diff(self.time_s)
        if (self.initial_qpos.shape != (len(dt) + 1, model.nq)
                or self.reference_qpos.shape != self.initial_qpos.shape
                or self.chest_goal_rotation.shape != (len(dt) + 1, 3, 3)
                or self.foot_positions_m.shape != (len(dt) + 1, 2, 3)
                or self.swing_reference_positions_m.shape != (len(dt) + 1, 2, 3)
                or self.foot_rotations.shape != (len(dt) + 1, 2, 3, 3)
                or self.foot_contact.shape != (len(dt) + 1, 2)
                or self.anchor_names.shape != self.foot_contact.shape
                or self.anchor_targets_m.shape != (len(dt) + 1, 2, 3)
                or self.surface_names.shape != self.foot_contact.shape):
            raise ValueError("whole-body QP 的人体、时间、足底和接触数组必须与当前路线逐帧同长")
        if not np.isfinite(self.swing_reference_positions_m).all():
            raise ValueError("摆动足心软参考必须为有限世界坐标")
        if np.any(dt <= 0) or not np.isfinite(self.initial_qpos).all():
            raise ValueError("whole-body QP 路线时间或初值无效")
        if self.com_sigma_m.shape != (3,) or not np.isfinite(self.com_sigma_m).all() or np.any(self.com_sigma_m <= 0):
            raise ValueError("质心软尺度必须是正有限的三轴长度")
        if self.width != model.nv or self.root_qpos != 0:
            raise ValueError(f"当前七连杆全身坐标映射未覆盖完整 qvel：width={self.width}, nv={model.nv}")
        scalar_rate = []
        torso_rate = self._torso_rate_scales()
        torso_rate_by_qpos = dict(zip(self.torso_qpos.tolist(), torso_rate.tolist(), strict=True))
        for qpos_index in self.scalar_qpos:
            if int(qpos_index) in self.lower_rate_by_qpos:
                scalar_rate.append(self.lower_rate_by_qpos[int(qpos_index)])
            elif int(qpos_index) in torso_rate_by_qpos:
                scalar_rate.append(torso_rate_by_qpos[int(qpos_index)])
            else:
                raise ValueError(f"未登记人体铰链 qpos 索引 {qpos_index} 的速率来源")
        self.rate_limits = np.r_[translation, rotation, scalar_rate]
        self.hard_rate_mask = np.zeros(self.width, dtype=bool)
        self.hard_rate_mask[:6] = True
        self.hard_rate_mask[6:] = [int(qpos) in self.lower_rate_by_qpos for qpos in self.scalar_qpos]
        if np.count_nonzero(self.hard_rate_mask) != 18:
            raise ValueError("骨盆与双下肢硬速率门应恰含 18 个通道")
        self.torso_rate_scales = torso_rate
        self.data = mujoco.MjData(model)
        self.body_id = int(model.body("pelvis").id)
        self.chest_body_id = int(model.body("upper_body").id)
        self.foot_sites = np.asarray(problem.refs.feet[:, 0], dtype=int)
        self.times_from, self.times_to = self._build_swing_times()
        self.strikes, self.flat_transition = self._build_contact_transitions()
        self.pivot_alignment = np.zeros_like(self.foot_contact)
        if refine_contacts:
            for side in range(2):
                edges = np.flatnonzero(np.diff(np.r_[False, self.foot_contact[:, side], False]))
                for start, stop in edges.reshape(-1, 2):
                    anchors = self.anchor_names[start:stop, side]
                    if anchors[0] != "sole" and np.all(anchors == anchors[0]):
                        # A stance entirely on one pivot needs one measured full-pose target.
                        self.pivot_alignment[(start + stop) // 2, side] = True
        self.surface_ids = np.asarray([
            [self.geometry.surface_indices.get(value, -1) if value else -1 for value in row]
            for row in self.surface_names
        ], dtype=int)

    def _torso_rate_scales(self):
        dt = np.diff(self.time_s)
        values = self.reference_qpos[:, self.torso_qpos]
        rates = np.abs(np.diff(values, axis=0) / dt[:, None])
        return np.maximum(np.quantile(rates, 0.90, axis=0), 1e-6)

    def _build_swing_times(self):
        from_time = np.full(self.foot_contact.shape, np.inf)
        to_time = np.full(self.foot_contact.shape, np.inf)
        for step in self.problem.steps:
            use = ((self.time_s >= step.liftoff_s - 1e-9)
                   & (self.time_s < step.touchdown_s - 1e-9))
            from_time[use, step.side_index] = self.time_s[use] - step.liftoff_s
            to_time[use, step.side_index] = step.touchdown_s - self.time_s[use]
        return from_time, to_time

    def _build_contact_transitions(self):
        strikes = np.zeros_like(self.foot_contact)
        transitions = np.zeros_like(self.foot_contact)
        for step in self.problem.steps:
            frame = int(np.argmin(np.abs(self.time_s - step.touchdown_s)))
            strikes[frame, step.side_index] = True
        for side in range(2):
            changes = np.flatnonzero(
                self.foot_contact[:-1, side] & self.foot_contact[1:, side]
                & (self.anchor_names[1:, side] != self.anchor_names[:-1, side])
            )
            for index in changes:
                surface_name = self.surface_names[index + 1, side] or self.surface_names[index, side]
                surface_index = self.geometry.surface_indices.get(surface_name)
                if surface_index is None:
                    raise ValueError(f"接触支点转换缺少地形面 {surface_name}")
                surface = self.geometry.surfaces[surface_index]
                normal = np.array([-surface.slope, 0.0, 1.0])
                normal /= np.linalg.norm(normal)
                chosen = index + int(np.argmin(np.abs(
                    self.foot_rotations[index:index + 2, side, :, 0] @ normal
                )))
                transitions[chosen, side] = True
        return strikes, transitions

    def _qpos_delta(self, before, after, duration_s=1.0):
        tangent = np.empty(self.model.nv)
        mujoco.mj_differentiatePos(self.model, tangent, float(duration_s), before, after)
        return tangent[self.dof_indices]

    def _apply_delta(self, qpos, delta):
        output = np.asarray(qpos, dtype=float).copy()
        for frame in range(len(output)):
            tangent = np.zeros(self.model.nv)
            tangent[self.dof_indices] = delta[frame]
            mujoco.mj_integratePos(self.model, output[frame], tangent, 1.0)
        return output

    def _log_difference(self, original, target):
        return np.asarray([
            self._qpos_delta(first, second, 1.0)
            for first, second in zip(original, target, strict=True)
        ])

    @staticmethod
    def _skew(vector):
        x, y, z = vector
        return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    @classmethod
    def _so3_left_inverse(cls, vector):
        angle = float(np.linalg.norm(vector))
        factor = (1.0 / 12.0 if angle < 1e-5 else
                  (1.0 - 0.5 * angle / np.tan(angle / 2.0)) / angle ** 2)
        cross = cls._skew(vector)
        return np.eye(3) - 0.5 * cross + factor * (cross @ cross)

    def _adjacent_difference_matrix(self, qpos):
        increments = self._log_difference(qpos[:-1], qpos[1:])
        interval_count = len(increments)
        blocks = np.zeros((2 * interval_count, self.width, self.width))
        blocks[::2] = -np.eye(self.width)
        blocks[1::2] = np.eye(self.width)
        for index, increment in enumerate(increments):
            inverse = self._so3_left_inverse(increment[3:6])
            blocks[2 * index, 3:6, 3:6] = -inverse
            blocks[2 * index + 1, 3:6, 3:6] = inverse.T
        columns = np.column_stack((np.arange(interval_count), np.arange(1, interval_count + 1))).ravel()
        matrix = sparse.bsr_matrix(
            (blocks, columns, 2 * np.arange(interval_count + 1)),
            shape=(interval_count * self.width, len(qpos) * self.width),
        ).tocsr()
        matrix.eliminate_zeros()
        return matrix, increments

    def _forward_kinematics(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def _site_jacobian(self, site_id):
        jacobian_position = np.empty((3, self.model.nv))
        jacobian_rotation = np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacobian_position, jacobian_rotation, int(site_id))
        return jacobian_position[:, self.dof_indices], jacobian_rotation[:, self.dof_indices]

    def _body_rotation_jacobian(self, body_id):
        jacobian_rotation = np.empty((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, None, jacobian_rotation, int(body_id))
        return jacobian_rotation[:, self.dof_indices]

    def _subtree_com_jacobian(self):
        jacobian = np.empty((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, self.data, jacobian, self.body_id)
        return jacobian[:, self.dof_indices]

    def _separating_plane(self, center_m, rotation, side, surface):
        corners = self.geometry.feet_corners_m[side] @ rotation.T + center_m
        slope = surface.slope
        elevation = surface.offset_z_m
        candidates = [
            [-slope, 0.0, 1.0, elevation],
            [-1.0, 0.0, 0.0, -surface.shape.start_x_m],
            [1.0, 0.0, 0.0, surface.shape.end_x_m],
        ]
        for vx, _vy, vz in rotation.T:
            if abs(vx) < 1e-8:
                continue
            candidate_slope = vz / vx
            edge = (surface.shape.start_x_m if candidate_slope > slope
                    else surface.shape.end_x_m)
            candidates.append([-candidate_slope, 0.0, 1.0,
                               elevation + (slope - candidate_slope) * edge])
        planes = np.asarray(candidates, dtype=float)
        planes /= np.linalg.norm(planes[:, :3], axis=1)[:, None]
        residuals = (planes[:, :3] @ corners.T - planes[:, 3, None]).min(axis=1)
        index = int(np.argmax(residuals))
        return planes[index], float(residuals[index])

    def _prepare_features(self, frame_ids):
        features = {}
        for frame in frame_ids:
            for side in range(2):
                center = self.foot_positions_m[frame, side]
                rotation = self.foot_rotations[frame, side]
                box = self.geometry.feet_corners_m[side] @ rotation.T + center
                near = np.flatnonzero(
                    (self.geometry.ends_m > box[:, 0].min() - 0.08)
                    & (self.geometry.starts_m < box[:, 0].max() + 0.08)
                )
                planes = []
                for surface_index in near:
                    surface = self.geometry.surfaces[int(surface_index)]
                    plane, gap = self._separating_plane(center, rotation, side, surface)
                    if gap < 0.13:
                        planes.append((plane, gap, surface))
                features[(int(frame), side)] = planes
        return features

    def _swept_constraints(self, qpos, frame_ids, features):
        rows, lower, columns, labels = [], [], [], []
        for local_index, frame in enumerate(frame_ids[:-1]):
            next_frame = frame_ids[local_index + 1]
            for side in range(2):
                if self.foot_contact[frame, side] or self.foot_contact[next_frame, side]:
                    continue
                left = {surface.shape.name: (plane, surface)
                        for plane, _gap, surface in features[(int(frame), side)]}
                right = {surface.shape.name: (plane, surface)
                         for plane, _gap, surface in features[(int(next_frame), side)]}
                changed = [left[name][1] for name in sorted(left.keys() & right.keys())
                           if np.linalg.norm(left[name][0][:3] - right[name][0][:3]) > 1e-5]
                if not changed:
                    continue
                start_s, end_s = self.time_s[frame], self.time_s[next_frame]
                ticks = np.arange(np.floor(start_s / 0.002) + 1,
                                  np.ceil(end_s / 0.002), dtype=float) * 0.002
                interval_rows = []
                increment = self._qpos_delta(qpos[local_index], qpos[local_index + 1])
                for sample_s in ticks:
                    fraction = (sample_s - start_s) / (end_s - start_s)
                    if not 0.0 < fraction < 1.0:
                        continue
                    sample_qpos = self._apply_delta(
                        qpos[local_index:local_index + 1],
                        (fraction * increment)[None, :],
                    )[0]
                    self._forward_kinematics(sample_qpos)
                    foot_position = self.data.site_xpos[self.foot_sites[side]].copy()
                    foot_rotation = self.data.site_xmat[self.foot_sites[side]].reshape(3, 3).copy()
                    jacobian_position, jacobian_rotation = self._site_jacobian(self.foot_sites[side])
                    reference_center = ((1.0 - fraction) * self.foot_positions_m[frame, side]
                                         + fraction * self.foot_positions_m[next_frame, side])
                    reference_rotation = (Rotation.from_matrix(self.foot_rotations[frame, side])
                                          * (Rotation.from_matrix(self.foot_rotations[frame, side]).inv()
                                             * Rotation.from_matrix(self.foot_rotations[next_frame, side]))
                                          ** fraction).as_matrix()
                    corners = self.geometry.feet_corners_m[side] @ foot_rotation.T
                    for surface in changed:
                        plane, _reference_gap = self._separating_plane(
                            reference_center, reference_rotation, side, surface,
                        )
                        normal = plane[:3]
                        gaps = (foot_position + corners) @ normal - plane[3]
                        active_corner = int(np.argmin(gaps))
                        gap = float(gaps[active_corner])
                        if gap >= 0.04:
                            continue
                        margin = min(0.002, max(0.0002, 0.5 * _reference_gap))
                        residual = margin - gap
                        jacobian = normal @ jacobian_position + _cross3(corners[active_corner], normal) @ jacobian_rotation
                        row = np.r_[(1.0 - fraction) * jacobian, fraction * jacobian]
                        if residual > -0.002:
                            interval_rows.append((residual, row, sample_s, surface.shape.name))
                if interval_rows and not self.refine_contacts:
                    interval_rows = [max(interval_rows, key=lambda item: item[0])]
                for residual, row, sample_s, surface_name in interval_rows:
                    rows.append(row)
                    lower.append(residual)
                    columns.append(local_index)
                    labels.append(f"swept_{side}_{surface_name}_{sample_s:.6f}s")
        if not rows:
            return None
        matrix_rows = np.asarray(rows)
        indices = np.asarray(columns, dtype=int)
        matrix_columns = (np.arange(2 * self.width)[None, :]
                          + indices[:, None] * self.width).ravel()
        matrix = sparse.csr_matrix(
            (matrix_rows.ravel(), matrix_columns,
             np.arange(len(rows) + 1) * 2 * self.width),
            shape=(len(rows), len(qpos) * self.width),
        )
        matrix.eliminate_zeros()
        return matrix, np.asarray(lower), labels, indices

    def _foot_acceleration_cost(self, qpos, frame_ids):
        """Linearize three-axis acceleration of both heels and forefeet at actual knots."""
        n, width = len(qpos), self.width
        dt = np.diff(self.time_s[frame_ids])
        a, b = dt[:-1], dt[1:]
        second = sparse.diags([2 / (a * (a + b)), -2 / (a * b), 2 / (b * (a + b))],
                              [0, 1, 2], shape=(n - 2, n), format="csr")
        operator = sparse.kron(second, sparse.eye(12), format="csr") / 9.81
        sites = np.asarray(self.problem.refs.feet)[:, 1:3].ravel()
        positions = np.empty((n, 4, 3))
        jac = np.empty((n, 4, 3, self.model.nv))
        for i, pose in enumerate(qpos):
            self._forward_kinematics(pose)
            positions[i] = self.data.site_xpos[sites]
            for j, site in enumerate(sites):
                mujoco.mj_jacSite(self.model, self.data, jac[i, j], None, int(site))
        blocks = jac.reshape(n, 12, self.model.nv)[:, :, self.dof_indices]
        jacobian = sparse.bsr_matrix((blocks, np.arange(n), np.arange(n + 1)),
                                     shape=(n * 12, n * width)).tocsr()
        jacobian.eliminate_zeros()
        derivative = operator @ jacobian
        return derivative.T @ derivative, derivative.T @ (operator @ positions.ravel())

    def _swing_margin(self, frame, side, surface, normal, margin, features):
        if self.foot_contact[frame, side] or min(self.times_from[frame, side], self.times_to[frame, side]) < .035:
            return margin
        for near in (frame - 1, frame + 1):
            for plane, _, other in features.get((int(near), side), ()):
                if surface is other and np.linalg.norm(plane[:3] - normal) > .05:
                    return max(margin, .006)
        return margin

    @staticmethod
    def _step_fraction(update, previous, count):
        if count <= 1 or previous is None:
            return 1.
        curvature = float(update @ (update - previous))
        norm = float(update @ update)
        scale = float(np.clip(norm / curvature, .22, 1.)) if curvature > norm else 1.
        return min(.74, scale) if count >= 22 else scale

    def _restore_initial(self, qpos, frame_ids, features, com_reference):
        """Reduce contact residuals with the joint and velocity constraints still active."""
        hard = len(qpos) * self.width + (len(qpos) - 1) * int(self.hard_rate_mask.sum())
        history = []
        for iteration in range(3):
            h, g, a, lower, upper, labels, *_ = self._build_qp(
                qpos, frame_ids, features, com_reference, smooth_multiplier=2., dynamic_touchdown_margin=True)
            if not labels[hard - 1].startswith("rate_") or labels[hard].startswith("rate_"):
                raise ValueError("初值求解时速率约束行与预期顺序不符。")
            take = np.flatnonzero(((lower == upper) | (lower > 0) | (upper < 0)) & (np.arange(len(lower)) >= hard))
            if not len(take):
                break
            contacts = a[take]
            desired = np.clip(np.zeros(len(take)), lower[take], upper[take])
            solver = osqp.OSQP()
            solver.setup(P=(h + 1.e7 * (contacts.T @ contacts)).tocsc(),
                         q=g - 1.e7 * (contacts.T @ desired), A=a[:hard].tocsc(),
                         l=lower[:hard], u=upper[:hard], verbose=False, polishing=True,
                         max_iter=4000, eps_abs=1.e-6, eps_rel=1.e-6)
            result = solver.solve(raise_error=False)
            history.append({"iteration": iteration, "status": result.info.status,
                            "residual": float(np.max(np.abs(desired)))})
            delta = result.x
            if delta is None or not np.isfinite(delta).all() or "infeasible" in result.info.status:
                break
            applied = a[:hard] @ delta
            if np.max(np.maximum(lower[:hard] - applied, applied - upper[:hard])) > 1.e-5:
                break
            qpos = self._apply_delta(qpos, delta.reshape(len(qpos), self.width))
            history[-1]["increment"] = float(np.max(np.abs(delta)))
        return qpos, history

    def _build_qp(self, qpos, frame_ids, features, com_reference, *,
                  smooth_multiplier, dynamic_touchdown_margin):
        frame_count = len(qpos)
        dt = np.diff(self.time_s[frame_ids])
        objective_rows = _SparseRows(frame_count, self.width)
        constraint_rows = _SparseRows(frame_count, self.width)
        com_rows = _SparseRows(frame_count, self.width)
        for local_frame, frame in enumerate(frame_ids):
            self._forward_kinematics(qpos[local_frame])
            current_com = self.data.subtree_com[self.body_id].copy()
            com_jacobian = self._subtree_com_jacobian()
            com_rows.add(local_frame, com_jacobian, current_com, label="com_acceleration_linearization")
            objective_rows.add(
                local_frame, com_jacobian / self.com_sigma_m[:, None],
                (com_reference[local_frame] - current_com) / self.com_sigma_m,
                label="soft_com",
            )
            current_chest = self.data.xmat[self.chest_body_id].reshape(3, 3)
            orientation_error = Rotation.from_matrix(
                self.chest_goal_rotation[frame] @ current_chest.T, assume_valid=True,
            ).as_rotvec()
            torso_jacobian = self._body_rotation_jacobian(self.chest_body_id)
            torso_scale = np.array([0.08, 0.12, 0.12])
            objective_rows.add(local_frame, torso_jacobian / torso_scale[:, None],
                               orientation_error / torso_scale, label="world_chest_orientation")

            for side in range(2):
                site_id = int(self.foot_sites[side])
                center = self.data.site_xpos[site_id].copy()
                rotation = self.data.site_xmat[site_id].reshape(3, 3).copy()
                jac_position, jac_rotation = self._site_jacobian(site_id)
                planted = bool(self.foot_contact[frame, side])
                target_position = self.swing_reference_positions_m[frame, side]
                anchor_index = None
                flat = False
                normal = None
                if planted:
                    anchor_name = self.anchor_names[frame, side]
                    if anchor_name not in FOOT_REFERENCES:
                        raise ValueError(f"已支撑足缺少有效支点名称：{anchor_name!r}")
                    anchor_index = FOOT_REFERENCES.index(anchor_name)
                    surface_name = self.surface_names[frame, side]
                    surface_index = self.geometry.surface_indices.get(surface_name)
                    if surface_index is None:
                        raise ValueError(f"已支撑足缺少有效支撑地形：{surface_name!r}")
                    surface = self.geometry.surfaces[surface_index]
                    normal = np.array([-surface.slope, 0.0, 1.0])
                    normal /= np.linalg.norm(normal)
                    arm = rotation @ self.problem.foot_offsets_m[side, anchor_index]
                    support_point = center + arm
                    point_jacobian = jac_position - self._skew(arm) @ jac_rotation
                    constraint_rows.add(
                        local_frame, point_jacobian,
                        self.anchor_targets_m[frame, side] - support_point,
                        label=f"support_anchor_{side}_{anchor_name}_{self.time_s[frame]:.6f}s",
                    )
                    flat = self.flat_transition[frame, side] or anchor_index == FOOT_REFERENCES.index("sole")
                    constraint_rows.add(
                        local_frame, _cross3(rotation[:, 1], normal) @ jac_rotation,
                        -float(rotation[:, 1] @ normal),
                        label=f"support_plane_rotation_{side}_{self.time_s[frame]:.6f}s",
                    )
                    alignment = float(rotation[:, 2] @ normal)
                    if not flat and alignment < .5:
                        constraint_rows.add(local_frame, _cross3(rotation[:, 2], normal) @ jac_rotation,
                                            -alignment, np.inf, label=f"support_box_normal_{side}_{self.time_s[frame]:.6f}s")
                    if flat or self.strikes[frame, side] or self.pivot_alignment[frame, side]:
                        forward = _cross3(self.foot_rotations[frame, side, :, 1], normal)
                        constraint_rows.add(
                            local_frame, _cross3(rotation[:, 1], forward) @ jac_rotation,
                            -float(rotation[:, 1] @ forward),
                            label=f"support_flat_transition_{side}_{self.time_s[frame]:.6f}s",
                        )
                    if self.pivot_alignment[frame, side]:
                        constraint_rows.add(
                            local_frame, _cross3(rotation[:, 0], normal) @ jac_rotation,
                            float((self.foot_rotations[frame, side, :, 0] - rotation[:, 0]) @ normal),
                            label=f"support_pivot_pitch_{side}_{self.time_s[frame]:.6f}s",
                        )
                else:
                    objective_rows.add(local_frame, jac_position / 0.018,
                                       (target_position - center) / 0.018,
                                       label=f"swing_center_{side}_{self.time_s[frame]:.6f}s")
                    if (frame + 1 < len(self.time_s) and self.strikes[frame + 1, side]
                            and self.foot_contact[frame + 1, side]):
                        next_anchor_name = self.anchor_names[frame + 1, side]
                        if next_anchor_name not in FOOT_REFERENCES:
                            raise ValueError(f"计划触地缺少有效支点名称：{next_anchor_name!r}")
                        next_anchor_index = FOOT_REFERENCES.index(next_anchor_name)
                        arm = rotation @ self.problem.foot_offsets_m[side, next_anchor_index]
                        tangent_axis = self.foot_rotations[frame + 1, side, :, 1]
                        normal_next = np.array([0.0, 0.0, 1.0])
                        tangent_forward = _cross3(tangent_axis, normal_next)
                        norm = np.linalg.norm(tangent_forward)
                        if norm > 1e-8:
                            tangent_forward /= norm
                        tangent_basis = np.stack((tangent_forward, tangent_axis))
                        point_jacobian = jac_position - self._skew(arm) @ jac_rotation
                        objective_rows.add(
                            local_frame, tangent_basis @ point_jacobian / 0.001,
                            tangent_basis @ (self.anchor_targets_m[frame + 1, side] - center - arm) / 0.001,
                            label=f"touchdown_tangent_{side}_{self.time_s[frame + 1]:.6f}s",
                        )

                orientation_error = Rotation.from_matrix(
                    self.foot_rotations[frame, side] @ rotation.T, assume_valid=True,
                ).as_rotvec()
                objective_rows.add(local_frame, jac_rotation / 0.15,
                                   orientation_error / 0.15,
                                   label=f"foot_orientation_{side}_{self.time_s[frame]:.6f}s")
                corners = self.geometry.feet_corners_m[side] @ rotation.T
                for plane, separation, surface in features[(int(frame), side)]:
                    normal_plane = plane[:3]
                    gaps = (center + corners) @ normal_plane - plane[3]
                    if (planted and abs(separation) < 0.0005
                            and normal_plane[2] > 0.9 and normal is not None):
                        if flat:
                            constraint_rows.add(
                                local_frame, _cross3(rotation[:, 0], normal) @ jac_rotation,
                                -float(rotation[:, 0] @ normal),
                                label=f"stance_flat_roll_{side}_{surface.shape.name}",
                            )
                        else:
                            direction = rotation[:, 0] * (1.0 if anchor_index == 1 else -1.0)
                            constraint_rows.add(
                                local_frame, _cross3(direction, normal) @ jac_rotation,
                                -float(direction @ normal), np.inf,
                                label=f"stance_free_roll_{side}_{surface.shape.name}",
                            )
                        continue
                    margin = 0.00045 if planted else 0.002
                    if not planted:
                        margin *= min(1.0, max(0.0, min(
                            self.times_to[frame, side], self.times_from[frame, side],
                        ) / 0.025))
                        if frame + 1 < len(self.time_s) and self.strikes[frame + 1, side]:
                            if dynamic_touchdown_margin:
                                interval_s = self.time_s[frame + 1] - self.time_s[frame]
                                margin = 0.003 * min(1.0, (interval_s * self.sample_rate_hz) ** 2)
                            else:
                                margin = 0.003
                    if abs(normal_plane[2]) < 1e-6:
                        margin = max(margin, min(0.00045, separation * 0.5))
                    margin = self._swing_margin(frame, side, surface, normal_plane, margin, features)
                    active_corners = np.flatnonzero(gaps < 0.055)
                    if len(active_corners):
                        jacobian = (normal_plane @ jac_position
                                    + np.cross(corners[active_corners], normal_plane) @ jac_rotation)
                        constraint_rows.add(
                            local_frame, jacobian, margin - gaps[active_corners], np.inf,
                            label=f"shoe_surface_{side}_{surface.shape.name}_{self.time_s[frame]:.6f}s",
                        )

        objective, target, _objective_upper, _, _ = objective_rows.matrix()
        constraints, lower, upper, labels, label_frames = constraint_rows.matrix()
        com_jacobian, current_com, _, _, _ = com_rows.matrix()
        differences, increments = self._adjacent_difference_matrix(qpos)
        rate_bound = self.rate_limits[None, :] * dt[:, None]
        target_difference = self._log_difference(qpos, self.reference_qpos[frame_ids])
        scalar_joint_names = [self.model.joint(joint).name for joint in self.scalar_joint_ids]
        weights = _pose_tracking_weights(scalar_joint_names)
        weight_matrix = sparse.diags(np.tile(weights, frame_count))
        rate_scale = sparse.diags(1.0 / rate_bound.ravel())
        scaled_differences = rate_scale @ differences
        scaled_increment = (increments / rate_bound).ravel()
        if frame_count >= 3:
            second_difference = sparse.kron(
                sparse.diags([-1.0, 1.0], [0, 1], shape=(frame_count - 2, frame_count - 1)),
                sparse.eye(self.width), format="csr",
            )
            second_scale = sparse.diags(
                np.repeat(2.0 * np.median(dt) / (dt[1:] + dt[:-1]), self.width)
            )
            second_difference = second_scale @ second_difference
            before, after = dt[:-1], dt[1:]
            second_time_difference = sparse.diags(
                [2.0 / (before * (before + after)),
                 -2.0 / (before * after),
                 2.0 / (after * (before + after))],
                [0, 1, 2], shape=(frame_count - 2, frame_count), format="csr",
            )
            acceleration_scale = sparse.kron(
                second_time_difference,
                sparse.diags(1.0 / np.array([1.6, 2.0, 1.0])), format="csr",
            )
            if not np.array_equal(frame_ids, np.arange(len(self.time_s))):
                raise ValueError("拟合 CoM 加速度目标要求原始完整路线时钟")
            temporal_rows, temporal_targets = _assemble_temporal_objective(
                frame_count=frame_count,
                weight_matrix=weight_matrix,
                target_difference=target_difference,
                objective=objective,
                target=target,
                scaled_differences=scaled_differences,
                scaled_increment=scaled_increment,
                smooth_multiplier=smooth_multiplier,
                second_difference=second_difference,
                acceleration_scale=acceleration_scale,
                com_jacobian=com_jacobian,
                current_com=current_com,
                fitted_az=self.fitted_az,
                increments=increments,
                rate_bound=rate_bound,
                reference_qpos=self.reference_qpos[frame_ids],
                scalar_qpos=self.scalar_qpos,
                scalar_joint_names=scalar_joint_names,
            )
        else:
            temporal_rows = sparse.vstack(
                [weight_matrix, objective, 0.5 * scaled_differences], format="csr",
            )
            temporal_targets = np.r_[weight_matrix @ target_difference.ravel(), target,
                                     -0.5 * scaled_increment]
        hessian = (temporal_rows.T @ temporal_rows
                   + sparse.diags(np.tile(np.r_[np.full(3, 120.0),
                                                   np.full(self.width - 3, 25.0)] ** 2,
                                          frame_count))).tocsc()
        gradient = -temporal_rows.T @ temporal_targets

        joint_lower = np.asarray([self.model.jnt_range[joint, 0] for joint in self.scalar_joint_ids])
        joint_upper = np.asarray([self.model.jnt_range[joint, 1] for joint in self.scalar_joint_ids])
        bound_lower = np.full((frame_count, self.width), -np.inf)
        bound_upper = np.full((frame_count, self.width), np.inf)
        scalar_positions = np.arange(6, self.width)
        bound_lower[:, scalar_positions] = joint_lower[None, :] - qpos[:, self.scalar_qpos] + 1e-5
        bound_upper[:, scalar_positions] = joint_upper[None, :] - qpos[:, self.scalar_qpos] - 1e-5
        hard_mask = np.tile(self.hard_rate_mask, frame_count - 1)
        rate_matrix = differences[hard_mask]
        rate_lower = (-0.998 * rate_bound[:, self.hard_rate_mask]
                      - increments[:, self.hard_rate_mask]).ravel()
        rate_upper = (0.998 * rate_bound[:, self.hard_rate_mask]
                      - increments[:, self.hard_rate_mask]).ravel()
        qp_matrix = sparse.vstack([
            sparse.eye(frame_count * self.width, format="csr"),
            rate_matrix,
            constraints,
        ], format="csc")
        qp_lower = np.r_[bound_lower.ravel(), rate_lower, lower]
        qp_upper = np.r_[bound_upper.ravel(), rate_upper, upper]

        swept = self._swept_constraints(qpos, frame_ids, features)
        swept_labels = []
        swept_frames = np.empty(0, dtype=int)
        if swept is not None:
            swept_matrix, swept_lower, swept_labels, swept_frames = swept
            qp_matrix = sparse.vstack([qp_matrix, swept_matrix], format="csc")
            qp_lower = np.r_[qp_lower, swept_lower]
            qp_upper = np.r_[qp_upper, np.full_like(swept_lower, np.inf)]
        all_labels = ([f"coordinate_bound_{frame_ids[k]}_{coordinate}"
                       for k in range(frame_count) for coordinate in range(self.width)]
                      + [f"rate_{frame_ids[k]}_{coordinate}"
                         for k in range(frame_count - 1)
                         for coordinate in np.flatnonzero(self.hard_rate_mask)]
                      + labels + swept_labels)
        all_frames = np.r_[np.repeat(frame_ids, self.width),
                           np.repeat(frame_ids[:-1], np.count_nonzero(self.hard_rate_mask)),
                           label_frames + frame_ids[0], swept_frames + frame_ids[0]]
        foot_hessian, foot_gradient = self._foot_acceleration_cost(qpos, frame_ids)
        return ((hessian + foot_hessian).tocsc(), gradient + foot_gradient, qp_matrix, qp_lower, qp_upper,
                all_labels, all_frames, rate_bound, increments)

    @staticmethod
    def _polish_step(hessian, gradient, matrix, lower, upper, solution, *,
                     kkt_regularization, max_passes, single_change=False,
                     primal_tolerance=1e-7, constraint_tolerance=1e-8):
        equality = np.isfinite(lower) & np.isfinite(upper) & (np.abs(lower - upper) <= 1e-12)
        active = equality | (np.abs(solution.y) > 1e-6)
        upper_active = solution.y > 0.0
        scaled_hessian = hessian * 1e-3
        primal = np.inf
        dual = np.inf
        additions = 0
        removals = 0
        for iteration in range(max_passes):
            active_indices = np.flatnonzero(active)
            active_matrix = matrix[active_indices, :]
            kkt = sparse.bmat([
                [scaled_hessian, active_matrix.T],
                [active_matrix, -kkt_regularization * sparse.eye(len(active_indices))],
            ], format="csc")
            boundaries = np.where(upper_active[active_indices], upper[active_indices], lower[active_indices])
            rhs = np.r_[-gradient * 1e-3, boundaries]
            if not np.isfinite(rhs).all():
                raise ValueError("活动集 QP 边界包含非有限值")
            solution_vector = sparse.linalg.spsolve(kkt, rhs)
            primal_solution = solution_vector[:len(gradient)]
            dual_solution = solution_vector[len(gradient):]
            values = matrix @ primal_solution
            low_error = np.where(np.isfinite(lower), lower - values, -np.inf)
            high_error = np.where(np.isfinite(upper), values - upper, -np.inf)
            violations = np.maximum(low_error, high_error)
            primal = max(0.0, float(np.max(violations, initial=0.0)))
            stationarity = (scaled_hessian @ primal_solution + gradient * 1e-3
                            + active_matrix.T @ dual_solution)
            dual = float(np.max(np.abs(stationarity), initial=0.0))
            signed_dual = np.where(upper_active[active_indices], dual_solution, -dual_solution)
            drop_local = (signed_dual < -1e-8) & ~equality[active_indices]
            add = (violations > constraint_tolerance) & ~active
            if (not np.any(add) and not np.any(drop_local)
                    and primal < primal_tolerance and dual < 1e-7):
                return primal_solution, {
                    "active_passes": iteration + 1, "primal_residual": primal,
                    "dual_residual": dual, "active_constraint_count": int(len(active_indices)),
                    "active_additions": additions, "active_removals": removals,
                    "pending_additions": 0, "pending_removals": 0,
                }
            add, drop_local = _prioritize_active_set_updates(
                violations, add, signed_dual, drop_local, iteration,
                single_change=single_change,
            )
            additions += int(np.count_nonzero(add))
            removals += int(np.count_nonzero(drop_local))
            active[active_indices[drop_local]] = False
            active[add] = True
            upper_active[add] = values[add] > upper[add]
        worst_row = int(np.argmax(violations)) if len(violations) else None
        raise ValueError({
            "reason": "active_set_kkt_check_failed", "passes": max_passes,
            "primal_residual": primal, "dual_residual": dual,
            "pending_additions": int(np.count_nonzero(add)) if "add" in locals() else 0,
            "pending_removals": int(np.count_nonzero(drop_local)) if "drop_local" in locals() else 0,
            "pending_addition_indices": np.flatnonzero(add).astype(int).tolist()
            if "add" in locals() else [],
            "pending_removal_indices": active_indices[np.flatnonzero(drop_local)].astype(int).tolist()
            if "drop_local" in locals() and "active_indices" in locals() else [],
            "pending_addition_violations": [float(violations[index]) for index in np.flatnonzero(add)]
            if "add" in locals() else [],
            "pending_removal_signed_dual": [float(signed_dual[index])
                                            for index in np.flatnonzero(drop_local)]
            if "drop_local" in locals() else [],
            "worst_constraint_row": worst_row,
            "worst_constraint_violation": float(violations[worst_row])
            if worst_row is not None else None,
        })

    def _com_reference(self, qpos):
        body_id = self.body_id
        output = np.empty((len(qpos), 3))
        for index, pose in enumerate(qpos):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            output[index] = self.data.subtree_com[body_id]
        return output

    def _constraint_row_record(self, row_index, labels, frames, violations=None):
        if row_index is None or not 0 <= int(row_index) < len(labels):
            return None
        row_index = int(row_index)
        frame_index = int(frames[row_index])
        record = {
            "row_index": row_index,
            "frame_index": frame_index,
            "time_s": float(self.time_s[frame_index]),
            "label": str(labels[row_index]),
        }
        if violations is not None:
            record["violation"] = float(violations[row_index])
        return record

    def _polish_with_retry(self, hessian, gradient, matrix, lower, upper, solution,
                           stage, report):
        """Restart only failed KKT checks from the untouched OSQP multipliers."""
        args = (hessian, gradient, matrix, lower, upper, solution)
        regularization = stage["kkt_regularization"]
        primal_tolerance = getattr(self, "active_set_primal_tolerance", 1e-7)
        constraint_tolerance = getattr(self, "active_set_constraint_tolerance", 1e-8)
        tolerances = (
            {"primal_tolerance": primal_tolerance,
             "constraint_tolerance": constraint_tolerance}
            if primal_tolerance != 1e-7 or constraint_tolerance != 1e-8 else {}
        )
        try:
            update, polish = self._polish_step(
                *args, kkt_regularization=regularization,
                max_passes=stage["kkt_max_passes"], **tolerances,
            )
            return update, polish
        except ValueError as error:
            detail = error.args[0] if error.args else None
            if not isinstance(detail, dict) or detail.get("reason") != "active_set_kkt_check_failed":
                raise
            report["single_change_retry"] = {
                "first_failure": detail, "max_passes": _MAX_KKT_PASSES,
                "restart_from": "original_osqp_multipliers",
            }
        update, polish = self._polish_step(
            *args, kkt_regularization=regularization,
            max_passes=_MAX_KKT_PASSES, single_change=True, **tolerances,
        )
        return update, polish

    def _solve_qp_attempt(self, hessian, gradient, matrix, lower, upper, labels, frames,
                          stage, stage_iteration, iteration_limit):
        started = perf_counter()
        solver = osqp.OSQP()
        solver.setup(
            P=hessian, q=gradient, A=matrix, l=lower, u=upper, verbose=False,
            eps_abs=self.tolerance, eps_rel=self.tolerance,
            max_iter=int(iteration_limit), polishing=True,
            adaptive_rho=True, rho=1.0,
        )
        result = solver.solve(raise_error=False)
        info = result.info
        report = {
            "stage": stage["name"], "iteration": int(stage_iteration),
            "osqp_status": str(info.status),
            "osqp_iterations": int(info.iter),
            "osqp_iteration_limit": int(iteration_limit),
            "osqp_primal_residual": float(info.prim_res),
            "osqp_dual_residual": float(info.dual_res),
            "smooth_multiplier": float(stage["smooth_multiplier"]),
            "dynamic_touchdown_margin": bool(stage["dynamic_touchdown_margin"]),
            "elapsed_s": float(perf_counter() - started),
        }
        if (result.x is None or not np.isfinite(result.x).all()
                or "infeasible" in str(info.status).lower()):
            return None, report, {
                "reason": "osqp_returned_no_finite_feasible_iterate",
                "status": str(info.status),
            }

        candidate_values = matrix @ result.x
        low_error = np.where(np.isfinite(lower), lower - candidate_values, -np.inf)
        high_error = np.where(np.isfinite(upper), candidate_values - upper, -np.inf)
        residuals = np.maximum(low_error, high_error)
        worst_row = int(np.argmax(residuals)) if len(residuals) else None
        report["osqp_worst_original_constraint"] = self._constraint_row_record(
            worst_row, labels, frames, residuals,
        )
        try:
            update, polish = self._polish_with_retry(
                hessian, gradient, matrix, lower, upper, result, stage, report,
            )
        except Exception as error:
            detail = error.args[0] if error.args and isinstance(error.args[0], dict) else repr(error)
            if isinstance(detail, dict):
                worst = self._constraint_row_record(
                    detail.get("worst_constraint_row"), labels, frames,
                )
                if worst is not None:
                    worst["violation"] = detail.get("worst_constraint_violation")
                detail["worst_constraint"] = worst
                detail["pending_addition_rows"] = []
                for index, violation in zip(
                    detail.get("pending_addition_indices", []),
                    detail.get("pending_addition_violations", []), strict=True,
                ):
                    row = self._constraint_row_record(index, labels, frames)
                    row["violation"] = violation
                    detail["pending_addition_rows"].append(row)
                detail["pending_removal_rows"] = []
                for index, signed_dual in zip(
                    detail.get("pending_removal_indices", []),
                    detail.get("pending_removal_signed_dual", []), strict=True,
                ):
                    row = self._constraint_row_record(index, labels, frames)
                    row["signed_dual"] = signed_dual
                    detail["pending_removal_rows"].append(row)
            report["active_set_failure"] = detail
            return None, report, {"reason": "active_set_polish_failed", "detail": detail}

        independently_checked = matrix @ update
        final_low_error = np.where(np.isfinite(lower), lower - independently_checked, -np.inf)
        final_high_error = np.where(np.isfinite(upper), independently_checked - upper, -np.inf)
        final_residual = max(
            0.0,
            float(np.max(np.maximum(final_low_error, final_high_error), initial=0.0)),
        )
        if (final_residual >= self.active_set_primal_tolerance or polish["pending_additions"]
                or polish["pending_removals"]):
            failure = {
                "reason": "polished_solution_failed_original_constraint_check",
                "max_original_constraint_violation": final_residual,
                "pending_additions": polish["pending_additions"],
                "pending_removals": polish["pending_removals"],
            }
            report["polish"] = polish
            return None, report, failure
        report["polish"] = polish
        report["post_polish_original_constraint_violation"] = final_residual
        return update, report, None

    def _post_update_nonlinear_geometry(self, qpos):
        from types import SimpleNamespace
        from TerraSense.motion.course_geometry import scan_course_geometry

        trajectory = SimpleNamespace(
            time_s=self.time_s, qpos=qpos,
            foot_targets_m=self.foot_positions_m,
            foot_contact=self.foot_contact,
            foot_anchor_names=self.anchor_names,
            foot_anchor_targets_m=self.anchor_targets_m,
        )
        report = scan_course_geometry(
            self.model, self.problem, trajectory, scan_dt_s=0.002,
        )
        penetration = [float(value) for value in report["shoe_max_penetration_by_side_m"]]
        anchor_error = [float(value) for value in report["max_stance_anchor_error_by_side_m"]]
        return {
            "time_step_s": report["time_step_s"],
            "samples": report["samples"],
            "shoe_max_penetration_by_side_m": penetration,
            "shoe_max_penetration_m": max(penetration, default=0.0),
            "stance_anchor_error_by_side_m": anchor_error,
            "stance_anchor_error_max_m": max(anchor_error, default=0.0),
            "nonfoot_min_clearance_m": report["nonfoot_min_clearance_m"],
            "nonfoot_penetration_samples": report["nonfoot_penetration_samples"],
        }

    def solve(self, *, progress_callback=None):
        qpos = self.initial_qpos.copy()
        original_qpos = qpos.copy()
        frame_ids = np.arange(len(self.time_s), dtype=int)
        features = self._prepare_features(frame_ids)
        com_reference = self._com_reference(self.reference_qpos)
        from .reference_acceleration import compute_vertical_acceleration
        self.fitted_az = compute_vertical_acceleration(
            self.time_s, com_reference[:, 2], self.sample_rate_hz,
        )
        scalar_joint_names = [self.model.joint(joint).name for joint in self.scalar_joint_ids]
        sagittal_joint_names = [
            name for name in scalar_joint_names
            if name.endswith(("_hip_flexion", "_knee_flexion", "_ankle_dorsiflexion"))
        ]
        stages = (
            {"name": "com_acceleration_recovery", "iterations": 12,
             "smooth_multiplier": 2.0, "dynamic_touchdown_margin": False,
             "kkt_regularization": 1e-10, "kkt_max_passes": 60},
            {"name": "normalized_velocity_continuity", "iterations": 10,
             "smooth_multiplier": 50.0, "dynamic_touchdown_margin": False,
             "kkt_regularization": 1e-12, "kkt_max_passes": 60},
            {"name": "time_scaled_touchdown_corner_margin", "iterations": 10,
             "smooth_multiplier": 50.0, "dynamic_touchdown_margin": True,
             "kkt_regularization": 1e-12, "kkt_max_passes": 120},
        )
        history = []
        stage_reports = []
        failure = None
        started = perf_counter()
        total_budget = sum(stage["iterations"] for stage in stages)
        initial_history = []
        if self.refine_contacts:
            for side in range(2):
                edges = np.flatnonzero(np.diff(np.r_[False, self.foot_contact[:, side], False]))
                for start, stop in edges.reshape(-1, 2):
                    if start > 0 and stop < len(self.time_s):
                        self.pivot_alignment[(start + stop - 1) // 2, side] = True
            qpos, initial_history = self._restore_initial(qpos, frame_ids, features, com_reference)
            for stage in stages:
                stage["dynamic_touchdown_margin"] = True
        previous_update = None
        completed_updates = 0
        for stage in stages:
            stage_started = perf_counter()
            stage_history = []
            for stage_iteration in range(stage["iterations"]):
                (hessian, gradient, matrix, lower, upper, labels, frames,
                 _rate_bound, _increments) = self._build_qp(
                    qpos, frame_ids, features, com_reference,
                    smooth_multiplier=stage["smooth_multiplier"],
                    dynamic_touchdown_margin=stage["dynamic_touchdown_margin"],
                )
                original_limit = (
                    self.first_update_osqp_iterations if completed_updates == 0
                    else self.osqp_iterations
                )
                update, row_report, attempt_failure = self._solve_qp_attempt(
                    hessian, gradient, matrix, lower, upper, labels, frames,
                    stage, stage_iteration, original_limit,
                )
                attempts = [{
                    "iteration_limit": original_limit,
                    "osqp_status": row_report.get("osqp_status"),
                    "osqp_iterations": row_report.get("osqp_iterations"),
                    "osqp_primal_residual": row_report.get("osqp_primal_residual"),
                    "osqp_dual_residual": row_report.get("osqp_dual_residual"),
                    "osqp_worst_original_constraint": row_report.get("osqp_worst_original_constraint"),
                    "active_set_failure": row_report.get("active_set_failure"),
                    "failure": attempt_failure,
                }]
                retry_triggered = _should_retry_failed_update(
                    completed_updates, original_limit,
                    self.retry_failed_update_osqp_iterations, attempt_failure,
                )
                if retry_triggered:
                    retry_update, retry_report, retry_failure = self._solve_qp_attempt(
                        hessian, gradient, matrix, lower, upper, labels, frames,
                        stage, stage_iteration, self.retry_failed_update_osqp_iterations,
                    )
                    attempts.append({
                        "iteration_limit": self.retry_failed_update_osqp_iterations,
                        "osqp_status": retry_report.get("osqp_status"),
                        "osqp_iterations": retry_report.get("osqp_iterations"),
                        "osqp_primal_residual": retry_report.get("osqp_primal_residual"),
                        "osqp_dual_residual": retry_report.get("osqp_dual_residual"),
                        "osqp_worst_original_constraint": retry_report.get(
                            "osqp_worst_original_constraint"),
                        "active_set_failure": retry_report.get("active_set_failure"),
                        "failure": retry_failure,
                    })
                    retry_report["retry"] = {
                        "triggered": True,
                        "reason": "original 240-iteration QP or active-set check failed",
                        "attempts": attempts,
                        "failed_increment_applied_before_retry": False,
                    }
                    update, row_report, attempt_failure = retry_update, retry_report, retry_failure
                else:
                    row_report["retry"] = {
                        "triggered": False,
                        "reason": ("original QP passed" if attempt_failure is None else
                                   "retry policy disabled or original limit differs from 240"),
                        "attempts": attempts,
                        "failed_increment_applied_before_retry": False,
                    }

                if attempt_failure is not None:
                    failure = {"stage": stage["name"], **attempt_failure}
                    row_report["accepted_step_fraction"] = 0.0
                    failed_status = (
                        "failed_before_polish"
                        if attempt_failure.get("reason") == "osqp_returned_no_finite_feasible_iterate"
                        else "failed_during_polish"
                        if attempt_failure.get("reason") == "active_set_polish_failed"
                        else "failed_original_constraint_check"
                    )
                    stage_history.append(row_report | {"status": failed_status})
                    break

                scale = self._step_fraction(update, previous_update, completed_updates)
                previous_update = update.copy()
                qpos = self._apply_delta(qpos, scale * update.reshape(len(frame_ids), self.width))
                completed_updates += 1
                row_report.update({
                    "status": "active_set_checked_update",
                    "accepted_step_fraction": scale,
                    "max_abs_pose_increment": float(np.max(np.abs(update), initial=0.0)),
                    "trajectory_qpos_max_abs_change_from_initial": float(
                        np.max(np.abs(qpos - original_qpos), initial=0.0)),
                })
                if self.retry_failed_update_osqp_iterations is not None:
                    row_report["post_update_nonlinear_geometry"] = (
                        self._post_update_nonlinear_geometry(qpos)
                    )
                stage_history.append(row_report)
                history.append(row_report)
                if progress_callback is not None:
                    progress_callback(completed_updates / max(1, total_budget))
                if row_report["max_abs_pose_increment"] < 1e-5:
                    break
            stage_reports.append({
                "name": stage["name"],
                "status": "success" if failure is None and stage_history else "fail",
                "iterations_requested": int(stage["iterations"]),
                "iterations_completed": len(stage_history),
                "smooth_multiplier": float(stage["smooth_multiplier"]),
                "dynamic_touchdown_margin": bool(stage["dynamic_touchdown_margin"]),
                "kkt_regularization": float(stage["kkt_regularization"]),
                "kkt_max_passes": int(stage["kkt_max_passes"]),
                "initial_to_final_qpos_max_abs_change": float(
                    np.max(np.abs(qpos - original_qpos), initial=0.0)),
                "stage_elapsed_s": float(perf_counter() - stage_started),
                "history": stage_history,
            })
            if failure is not None:
                break

        output = {
            "method": "three_stage_full_route_mujoco_tangent_osqp_with_active_set_polish",
            "status": "success" if failure is None and history else "fail",
            "outer_loop_policy": "12 + 10 + 10 staged iterations; each stage starts from the prior in-memory result; no nonlinear global optimum claim",
            "frame_count": int(len(self.time_s)), "decision_width": int(self.width),
            "qpos_order": {
                "root_qpos_start": int(self.root_qpos),
                "root_dof_start": int(self.root_dof),
                "scalar_joints_by_qpos": [
                    {"name": self.model.joint(joint).name,
                     "qpos_index": int(self.model.jnt_qposadr[joint]),
                     "dof_index": int(self.model.jnt_dofadr[joint])}
                    for joint in self.scalar_joint_ids
                ],
                "tangent_order": ["pelvis_translation_xyz", "pelvis_rotation_local_xyz"]
                                 + [self.model.joint(joint).name for joint in self.scalar_joint_ids],
            },
            "hard_rate_channels": {
                "root_translation_m_s": self.rate_limits[:3].tolist(),
                "root_rotation_rad_s": self.rate_limits[3:6].tolist(),
                "lower_limb_joint_deg_s_by_name": self.joint_rates,
                "torso_soft_rate_p90_rad_s": self.torso_rate_scales.tolist(),
                "torso_rate_policy": "dataset-derived soft smoothness scale; reported independently",
            },
            "contact_schedule": {
                "planned_liftoff_touchdown_retained": True,
                "planned_touchdowns": len(self.problem.steps),
                "contact_frame_count_by_side": self.foot_contact.sum(axis=0).astype(int).tolist(),
                "support_pivot_transitions": int(np.count_nonzero(self.flat_transition)),
                "touchdown_frames": int(np.count_nonzero(self.strikes)),
            },
            "swing_center_tracking": {
                "decision_variables": "full-body qpos tangent; foot-center xyz follows forward kinematics",
                "soft_reference_source": self.swing_reference_source,
                "soft_reference_scale_m_by_axis": [0.018, 0.018, 0.018],
                "hard_constraints": [
                    "planned touchdown support anchor",
                    "stance support anchors",
                    "whole-shoe terrain clearance",
                ],
            },
            "com_reference": "runtime event-body prior, fixed for the full solve; data-derived three-axis sigma",
            "com_acceleration_objective": {
                "definition": "nonuniform-time three-point second derivative of the runtime whole-body CoM",
                "soft_scales_m_s2": [1.6, 2.0, 1.0],
                "vertical_target_source": "fitted reference qpos FK CoM height filtered by reference_acceleration.compute_vertical_acceleration",
                "vertical_target_count": int(len(self.fitted_az)),
                "gravity_feasibility_readout_is_separately_scored": True,
            },
            "velocity_continuity_objective": {
                "definition": "second difference of normalized adjacent posture-velocity error relative to fitted sagittal joint reference velocity, with remaining channels regularized by absolute increment",
                "stage_multipliers": [2.0, 50.0, 50.0],
                "reference_velocity_channels": sagittal_joint_names,
            },
            "touchdown_corner_clearance": {
                "stage3_rule": "0.003*min(1,(h*sample_rate_hz)^2) m",
                "h_source": "actual interval from last native swing frame to planned touchdown",
            },
            "stage_schedule": [
                {key: value for key, value in stage.items()}
                for stage in stages
            ],
            "stage_reports": stage_reports,
            "initialization": initial_history,
            "outer_iterations_requested": total_budget,
            "outer_iterations_completed": len(history),
            "kkt_regularization_by_stage": {
                stage["name"]: float(stage["kkt_regularization"]) for stage in stages
            },
            "osqp_iteration_limit": self.osqp_iterations,
            "osqp_first_update_iteration_limit": self.first_update_osqp_iterations,
            "osqp_later_update_iteration_limit": self.osqp_iterations,
            "active_set_primal_tolerance": self.active_set_primal_tolerance,
            "active_set_constraint_tolerance": self.active_set_constraint_tolerance,
            "osqp_failed_update_retry_iteration_limit": self.retry_failed_update_osqp_iterations,
            "osqp_retry_policy": {
                "enabled": self.retry_failed_update_osqp_iterations is not None,
                "trigger": "post-initial update with a 240-iteration QP/active-set failure",
                "same_linearization_reused": True,
                "failed_increment_applied_before_retry": False,
                "retry_attempts_per_qp_round": 1,
            },
            "osqp_tolerance": self.tolerance,
            "history": history,
            "failure": failure,
            "elapsed_s": float(perf_counter() - started),
        }
        final_com = self._com_reference(qpos)
        com_delta = final_com - com_reference
        normalized_com_error = np.linalg.norm(com_delta / self.com_sigma_m[None, :], axis=1)
        output["com_soft_tracking"] = {
            "normalized_vector_error_p90": float(np.quantile(normalized_com_error, 0.90)),
            "normalized_vector_error_max": float(np.max(normalized_com_error, initial=0.0)),
            "axis_mean_absolute_error_m": np.mean(np.abs(com_delta), axis=0).tolist(),
            "frame_count": int(len(qpos)),
            "scale_m": self.com_sigma_m.tolist(),
        }
        swing_positions = np.empty_like(self.foot_positions_m)
        for frame, pose in enumerate(qpos):
            self._forward_kinematics(pose)
            swing_positions[frame] = self.data.site_xpos[self.foot_sites]
        swing_mask = ~self.foot_contact
        swing_error = (swing_positions - self.swing_reference_positions_m)[swing_mask]
        tracking_readout = {"swing_frame_side_samples": int(np.count_nonzero(swing_mask))}
        if len(swing_error):
            tracking_readout.update({
                "axis_rmse_m": np.sqrt(np.mean(swing_error ** 2, axis=0)).tolist(),
                "axis_peak_abs_m": np.max(np.abs(swing_error), axis=0).tolist(),
                "vector_norm_p90_m": float(np.quantile(np.linalg.norm(swing_error, axis=1), 0.90)),
                "vector_norm_max_m": float(np.max(np.linalg.norm(swing_error, axis=1), initial=0.0)),
            })
        else:
            tracking_readout.update({
                "axis_rmse_m": None, "axis_peak_abs_m": None,
                "vector_norm_p90_m": None, "vector_norm_max_m": None,
            })
        output["swing_center_tracking"].update(tracking_readout)
        lower_limb_rmse = {}
        for name, qpos_index in self.lower_qpos.items():
            error_deg = np.rad2deg(qpos[:, qpos_index] - self.reference_qpos[:, qpos_index])
            lower_limb_rmse[name] = float(np.sqrt(np.mean(error_deg ** 2)))
        pelvis_delta = (Rotation.from_quat(
            self.reference_qpos[:, self.root_qpos + 3:self.root_qpos + 7], scalar_first=True,
        ).inv() * Rotation.from_quat(
            qpos[:, self.root_qpos + 3:self.root_qpos + 7], scalar_first=True,
        )).magnitude()
        descent_frames = np.zeros(len(self.time_s), dtype=bool)
        descent_terrains = {"stairs_down", "slope_down"}
        for step in self.problem.steps:
            if step.end.surface.segment.terrain in descent_terrains:
                descent_frames |= ((self.time_s >= step.liftoff_s - 1e-9)
                                   & (self.time_s <= step.touchdown_s + 1e-9))
        output["pose_fit_readout"] = {
            "lower_limb_joint_rmse_deg_to_event_body_prior": lower_limb_rmse,
            "lower_limb_all_channel_rmse_deg": float(np.sqrt(np.mean(np.square(
                [np.rad2deg(qpos[:, index] - self.reference_qpos[:, index])
                 for index in self.lower_qpos.values()]
            )))),
            "pelvis_orientation_error_to_event_body_prior_deg": {
                "route_rmse": float(np.rad2deg(np.sqrt(np.mean(pelvis_delta ** 2)))),
                "descent_step_intervals_rmse": (
                    float(np.rad2deg(np.sqrt(np.mean(pelvis_delta[descent_frames] ** 2))))
                    if np.any(descent_frames) else None
                ),
                "descent_frame_count": int(np.count_nonzero(descent_frames)),
                "descent_terrain_names": sorted(descent_terrains),
            },
        }
        return qpos, output


def solve_whole_body_contact_course(model, problem, initial_qpos, reference_qpos,
                                    foot_positions_m, foot_rotations, foot_contact,
                                    anchor_names, anchor_targets_m, surface_names,
                                    motion_atlas, orientation_atlas, motion_preferences,
                                    com_soft_sigma_m, *, swing_reference_positions_m=None,
                                    swing_reference_source="terrain_adjusted_fitted_motion_path",
                                    osqp_iterations=240,
                                    first_update_osqp_iterations=None,
                                    retry_failed_update_osqp_iterations=None,
                                    active_set_tolerance=None, refine_contacts=False,
                                    tolerance=1e-5,
                                    progress_callback=None):
    """Build route references from live inputs and run the three confirmed QP stages."""
    event_prior = build_event_body_prior(
        model, problem, reference_qpos, motion_atlas, orientation_atlas, motion_preferences,
    )
    optimizer = WholeBodyContactCourseQp(
        model, problem, initial_qpos, event_prior.qpos, event_prior.chest_rotation,
        foot_positions_m, foot_rotations, foot_contact, anchor_names,
        anchor_targets_m, surface_names, com_soft_sigma_m,
        sample_rate_hz=POSE_RATE_HZ,
        swing_reference_positions_m=swing_reference_positions_m,
        swing_reference_source=swing_reference_source,
        osqp_iterations=osqp_iterations,
        first_update_osqp_iterations=first_update_osqp_iterations,
        retry_failed_update_osqp_iterations=(12000 if refine_contacts and retry_failed_update_osqp_iterations is None
                                             else retry_failed_update_osqp_iterations),
        active_set_tolerance=active_set_tolerance, refine_contacts=refine_contacts,
        tolerance=tolerance,
    )
    qpos, report = optimizer.solve(progress_callback=progress_callback)
    report["event_body_prior"] = event_prior.report
    return qpos, report
