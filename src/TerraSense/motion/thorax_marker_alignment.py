"""Align thorax rotations to a world-frame sacrum-to-C7 marker pitch."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def align_thorax_marker_pitch(
    chest_rotation: Rotation,
    c7_local_m: np.ndarray,
    target_pitch_rad: np.ndarray | float,
) -> Rotation:
    """Rotate a thorax pose about world Y to match its sacrum-to-C7 pitch.

    ``chest_rotation`` actively maps thorax-local coordinates into the walking
    world frame (+X forward, +Y left, +Z up). ``c7_local_m`` is the vector from
    the sacrum origin to C7 in that same thorax-local frame. Marker pitch is
    measured as ``atan2(forward, up)``. The correction is left-multiplied about
    world Y; for the project's intrinsic YXZ convention this changes the pitch
    component while retaining roll and yaw.

    A scalar Rotation is returned for a scalar Rotation input; a Rotation batch
    is returned for a batch input. A scalar target broadcasts over the batch.
    A vector target must contain one value per Rotation.

    The function is frame-local. Callers should prepare periodic target curves
    with a continuous 0/100% seam and blend route endpoints toward the measured
    standing marker pitch. The standing pitch comes from the configured model
    C7 offset and its neutral orientation; zero degrees is suitable only when
    that measured neutral pitch is zero. This function leaves pelvis position,
    torso translation, and terrain-transition weights unchanged.
    """
    if not isinstance(chest_rotation, Rotation):
        raise TypeError("chest_rotation 必须是 scipy.spatial.transform.Rotation")

    quaternion = np.asarray(chest_rotation.as_quat(), dtype=float)
    scalar_rotation = quaternion.ndim == 1
    if scalar_rotation:
        quaternion = quaternion.reshape(1, 4)
    if quaternion.ndim != 2 or quaternion.shape[1] != 4 or len(quaternion) == 0:
        raise ValueError("chest_rotation 必须包含一个或多个有效旋转")
    rotations = Rotation.from_quat(quaternion)

    c7_local = np.asarray(c7_local_m, dtype=float)
    if c7_local.shape != (3,):
        raise ValueError("c7_local_m 必须是长度为 3 的局部向量")
    if not np.isfinite(c7_local).all():
        raise ValueError("c7_local_m 必须为有限数值")
    vector_norm = float(np.linalg.norm(c7_local))
    if vector_norm <= np.finfo(float).tiny:
        raise ValueError("骶骨至 C7 的局部向量长度必须大于零")

    target = np.asarray(target_pitch_rad, dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("target_pitch_rad 必须为有限数值")
    if target.ndim == 0:
        target = np.full(len(rotations), float(target), dtype=float)
    elif target.ndim == 1 and target.shape == (len(rotations),):
        target = target.copy()
    else:
        raise ValueError("target_pitch_rad 必须为标量或与旋转批次数相同的一维数组")

    vector_world = rotations.apply(c7_local)
    forward = vector_world[:, 0]
    upward = vector_world[:, 2]
    projected_norm = np.hypot(forward, upward)
    undefined = projected_norm <= (64.0 * np.finfo(float).eps * vector_norm)
    if np.any(undefined):
        raise ValueError("骶骨至 C7 向量在前向-上向平面上的投影未定义俯仰角")

    current_pitch = np.arctan2(forward, upward)
    pitch_delta = np.arctan2(
        np.sin(target - current_pitch),
        np.cos(target - current_pitch),
    )
    world_y_correction = Rotation.from_rotvec(
        np.column_stack((np.zeros_like(pitch_delta), pitch_delta, np.zeros_like(pitch_delta)))
    )
    aligned = world_y_correction * rotations
    aligned_quaternion = aligned.as_quat()
    if scalar_rotation:
        return Rotation.from_quat(aligned_quaternion[0])
    return Rotation.from_quat(aligned_quaternion)
