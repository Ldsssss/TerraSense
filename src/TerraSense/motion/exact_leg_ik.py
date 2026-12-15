"""Closed-form sole pose IK for the TerraSense six-hinge leg chain.

Foot goals are ordered left then right, in world meters and world rotation
matrices. The seed fixes the pelvis free joint and every non-leg coordinate.
The result preserves infeasible candidates for optimizer diagnostics.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from .ik import JOINT_NAMES, SIDES, get_gait_model_references


_TAU = 2.0 * np.pi
_REACH_TOLERANCE_M = 1e-10
_JOINT_TOLERANCE_RAD = 1e-9


@dataclass(frozen=True)
class AnalyticIKResult:
    """Generalized coordinates and per-leg reach and joint-limit diagnostics."""

    qpos: np.ndarray
    feasible: bool | np.ndarray
    limit_violation_rad: np.ndarray
    reach_violation_m: np.ndarray


def _matrix_from_quaternion(quaternion: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("骨盆姿态需要有效的 wxyz 四元数")
    w, x, y, z = np.moveaxis(quaternion / length, -1, 0)
    return np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), axis=-1).reshape(quaternion.shape[:-1] + (3, 3))


def _get_periodic_angles(angles, reference, lower_rad, upper_rad):
    nearest = np.rint((reference - angles) / _TAU)
    low_shift = np.ceil((lower_rad - _JOINT_TOLERANCE_RAD - angles) / _TAU)
    high_shift = np.floor((upper_rad + _JOINT_TOLERANCE_RAD - angles) / _TAU)
    best_shift = np.where(
        low_shift <= high_shift,
        np.clip(nearest, low_shift, high_shift),
        np.rint(((lower_rad + upper_rad) * 0.5 - angles) / _TAU),
    )
    return angles + _TAU * best_shift


class AnalyticLegIK:
    """Solve the seven-link model's two six-axis legs at a prescribed pelvis pose."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        refs = get_gait_model_references(model)
        root = model.joint("pelvis_root")
        pelvis = int(root.bodyid[0])
        self.root_index = int(root.qposadr[0])
        joint_ids = np.array([
            [model.joint(f"{side}_{name}").id for name in JOINT_NAMES] for side in SIDES
        ])
        body_ids = np.array([
            [model.body(f"{side}_{part}").id for part in ("thigh", "shank", "foot")] for side in SIDES
        ])
        expected_joint_bodies = body_ids[:, [0, 0, 0, 1, 2, 2]]
        expected_parent_bodies = np.column_stack((np.full(2, pelvis), body_ids[:, :2]))
        axis_indexes = np.array([2, 0, 1, 1, 1, 0])
        axes = model.jnt_axis[joint_ids]
        self.signs = np.take_along_axis(axes, axis_indexes[None, :, None], axis=-1)[..., 0]
        axis_basis = np.eye(3)[axis_indexes]
        if (
            not np.array_equal(model.jnt_bodyid[joint_ids], expected_joint_bodies)
            or not np.array_equal(model.body_parentid[body_ids], expected_parent_bodies)
            or not np.all(model.body_jntnum[body_ids] == [3, 1, 2])
            or not np.all(np.diff(joint_ids, axis=1) == 1)
            or not np.allclose(model.jnt_pos[joint_ids], 0, rtol=0, atol=1e-12)
            or not np.allclose(model.body_quat[body_ids], [1, 0, 0, 0], rtol=0, atol=1e-12)
            or not np.allclose(np.abs(self.signs), 1, rtol=0, atol=1e-12)
            or not np.allclose(axes, self.signs[..., None] * axis_basis, rtol=0, atol=1e-12)
            or not np.array_equal(model.site_bodyid[refs.feet[:, 0]], body_ids[:, 2])
        ):
            raise ValueError("解析 IK 需要七连杆定义的六轴、刚体顺序及足底参考点")
        offsets_m = model.body_pos[body_ids]
        if not np.allclose(offsets_m[:, 1:, :2], 0, rtol=0, atol=1e-12) or np.any(offsets_m[:, 1:, 2] >= 0):
            raise ValueError("解析 IK 需要沿局部 −Z 的大腿、胫骨长度")
        self.hip_offsets_m = offsets_m[:, 0].copy()
        self.thigh_m, self.shank_m = -offsets_m[:, 1:, 2].T
        self.sole_offsets_m = model.site_pos[refs.feet[:, 0]].copy()
        self.site_rotations = _matrix_from_quaternion(model.site_quat[refs.feet[:, 0]])
        self.joint_indices = model.jnt_qposadr[joint_ids].copy()
        self.reference_angles = model.qpos0[self.joint_indices].copy()
        self.lower_rad = refs.lower_limits.reshape(2, 6).copy()
        self.upper_rad = refs.upper_limits.reshape(2, 6).copy()

    def solve(self, qpos_seed: np.ndarray, foot_positions_m: np.ndarray,
              foot_rotations: np.ndarray) -> AnalyticIKResult:
        """Return the closest in-limit branch to one seed, or the best violating branch."""
        result = self.solve_batch(np.asarray(qpos_seed, dtype=float)[None], foot_positions_m, foot_rotations)
        return AnalyticIKResult(
            result.qpos[0], bool(result.feasible[0]),
            result.limit_violation_rad[0], result.reach_violation_m[0],
        )

    def solve_batch(self, qpos_seeds: np.ndarray, foot_positions_m: np.ndarray,
                    foot_rotations: np.ndarray, *, validate_inputs: bool = True) -> AnalyticIKResult:
        """Solve for one or many pelvis poses and optionally shared sole goals.

        For N seeds, positions are (2,3) or (N,2,3) and rotations are
        (2,3,3) or (N,2,3,3). Violations have shape (N,2,6) for joint limits
        and (N,2) for radial reach. Positive violations are never clipped.
        """
        seeds = np.asarray(qpos_seeds, dtype=float)
        if validate_inputs and (
            seeds.ndim != 2 or seeds.shape[1] != self.model.nq or not np.all(np.isfinite(seeds))
        ):
            raise ValueError("解析 IK 的批次种子需要有限的 (N, nq) 姿态")
        count = len(seeds)
        positions = np.broadcast_to(np.asarray(foot_positions_m, dtype=float), (count, 2, 3))
        rotations = np.broadcast_to(np.asarray(foot_rotations, dtype=float), (count, 2, 3, 3))
        if validate_inputs and (not np.all(np.isfinite(positions)) or not np.all(np.isfinite(rotations))):
            raise ValueError("足底位姿需要有限的世界位置与旋转矩阵")
        if not count:
            return AnalyticIKResult(seeds.copy(), np.empty(0, dtype=bool), np.empty((0, 2, 6)), np.empty((0, 2)))
        if validate_inputs:
            orthogonal = np.swapaxes(rotations, -1, -2) @ rotations
            if not np.allclose(orthogonal, np.eye(3), rtol=0, atol=1e-6) or np.any(np.linalg.det(rotations) < 0):
                raise ValueError("足底方位需要右手旋转矩阵")
        root = seeds[:, self.root_index:self.root_index + 7]
        inverse_pelvis = np.swapaxes(_matrix_from_quaternion(root[:, 3:]), -1, -2)
        desired_rotation = inverse_pelvis[:, None] @ rotations @ np.swapaxes(self.site_rotations, -1, -2)
        sole_local = np.einsum("nij,nsj->nsi", inverse_pelvis, positions - root[:, None, :3])
        ankle_local = sole_local - np.einsum("nsij,sj->nsi", desired_rotation, self.sole_offsets_m)
        hip_to_ankle = ankle_local - self.hip_offsets_m
        normal = np.cross(desired_rotation[..., 0], hip_to_ankle)
        normal_length = np.linalg.norm(normal, axis=-1)
        seed_angles = seeds[:, self.joint_indices]
        solved = []
        for side in range(2):
            desired = desired_rotation[:, side]
            vector = hip_to_ankle[:, side]
            preferred = seed_angles[:, side]
            plane = normal[:, side] / np.maximum(normal_length[:, side, None], 1e-15)
            singular = normal_length[:, side] < 1e-10
            if np.any(singular):
                free_normals = self._get_singular_normals(side, desired[singular], preferred[singular])
                plane[singular] = free_normals[:, 0]
            choices = np.stack((plane, -plane), axis=1)
            angles, limits, reach = self._solve_side(side, desired, vector, preferred, choices)
            if np.any(singular):
                angles[singular], limits[singular], reach[singular] = self._solve_side(
                    side, desired[singular], vector[singular], preferred[singular], free_normals,
                )
            solved.append((angles, limits, reach))
        result = seeds.copy()
        result[:, self.joint_indices] = np.stack([row[0] for row in solved], axis=1)
        limits = np.stack([row[1] for row in solved], axis=1)
        reach = np.stack([row[2] for row in solved], axis=1)
        feasible = (
            np.all(limits <= _JOINT_TOLERANCE_RAD, axis=(1, 2))
            & np.all(reach <= _REACH_TOLERANCE_M, axis=1)
        )
        return AnalyticIKResult(result, feasible, limits, reach)

    def _get_singular_normals(self, side, rotation, preferred):
        # The longitudinal foot axis and hip-to-ankle vector coincide here.
        # Sample plane normals around that axis, starting at the seed plane.
        yaw, roll = ((preferred - self.reference_angles[side]) * self.signs[side]).T[:2]
        old = np.stack((-np.sin(yaw) * np.cos(roll), np.cos(yaw) * np.cos(roll), np.sin(roll)), axis=-1)
        axis = rotation[..., 0]
        projected = old - np.sum(old * axis, axis=-1)[:, None] * axis
        length = np.linalg.norm(projected, axis=-1)
        projected[length < 1e-8] = rotation[length < 1e-8, :, 1]
        projected /= np.linalg.norm(projected, axis=-1)[:, None]
        complement = np.cross(axis, projected)
        phi = _TAU * np.arange(36) / 36
        return projected[:, None] * np.cos(phi[None, :, None]) + complement[:, None] * np.sin(phi[None, :, None])

    def _solve_side(self, side, rotation, vector, seed_angles, normal):
        # Rz(yaw) Rx(roll) e_y is the normal of the hip-knee-ankle plane.
        horizontal = np.hypot(normal[..., 0], normal[..., 1])
        preferred_yaw = (seed_angles[:, 0] - self.reference_angles[side, 0]) * self.signs[side, 0]
        yaw = np.where(horizontal > 1e-12, np.arctan2(-normal[..., 0], normal[..., 1]), preferred_yaw[:, None])
        roll = np.arctan2(normal[..., 2], horizontal)
        yaw = np.stack((yaw, yaw + np.pi), axis=-1).reshape(len(vector), -1)
        roll = np.stack((roll, np.pi - roll), axis=-1).reshape(len(vector), -1)
        cy, sy, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(roll), np.sin(roll)
        x = cy * vector[:, None, 0] + sy * vector[:, None, 1]
        y = -sy * vector[:, None, 0] + cy * vector[:, None, 1]
        down = sr * y - cr * vector[:, None, 2]
        distance = np.linalg.norm(vector, axis=-1)
        thigh, shank = self.thigh_m[side], self.shank_m[side]
        reach = np.maximum(0, np.maximum(distance - thigh - shank, abs(thigh - shank) - distance))
        cosine = np.clip((distance**2 - thigh**2 - shank**2) / (2 * thigh * shank), -1, 1)
        knee = np.arccos(cosine)
        knee = np.broadcast_to(np.stack((knee, -knee), axis=-1)[:, None], x.shape + (2,))
        hip = (
            -np.arctan2(x, down)[..., None]
            - np.arctan2(shank * np.sin(knee), thigh + shank * np.cos(knee))
        )
        # Removing hip yaw and roll leaves a foot rotation Ry(pitch) Rx(roll).
        rotated_x = cy[..., None] * rotation[:, None, 0] + sy[..., None] * rotation[:, None, 1]
        rotated_y = -sy[..., None] * rotation[:, None, 0] + cy[..., None] * rotation[:, None, 1]
        local_y = cr[..., None] * rotated_y + sr[..., None] * rotation[:, None, 2]
        local_z = -sr[..., None] * rotated_y + cr[..., None] * rotation[:, None, 2]
        foot_pitch = np.arctan2(-local_z[..., 0], rotated_x[..., 0])
        ankle_pitch = foot_pitch[..., None] - hip - knee
        ankle_roll = np.arctan2(-local_y[..., 2], local_y[..., 1])
        physical = np.stack((
            np.broadcast_to(yaw[..., None], knee.shape),
            np.broadcast_to(roll[..., None], knee.shape),
            hip, knee, ankle_pitch, np.broadcast_to(ankle_roll[..., None], knee.shape),
        ), axis=-1).reshape(len(vector), -1, 6)
        angles = self.reference_angles[side] + physical * self.signs[side]
        preference = seed_angles[:, None]
        low, high = self.lower_rad[side], self.upper_rad[side]
        angles = _get_periodic_angles(angles, preference, low, high)
        limits = np.maximum(np.maximum(low - angles, angles - high), 0)
        distance_from_seed = np.sum((angles - preference) ** 2, axis=-1)
        violation = np.maximum(0, np.max(limits, axis=-1) - _JOINT_TOLERANCE_RAD)
        branch = np.lexsort((distance_from_seed, violation), axis=-1)[:, 0]
        rows = np.arange(len(vector))
        return angles[rows, branch], limits[rows, branch], reach
