"""Kinematic trajectory sampling for synchronized wearable recordings."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0])
IMU_MOUNTS = tuple(f"{side}_{part}" for side in ("left", "right") for part in ("thigh", "shank", "foot")) + ("waist",)


@dataclass(frozen=True)
class ImuMount:
    name: str
    body_id: int
    position_m: np.ndarray
    rotation: np.ndarray
    frequency_hz: int


def build_imu_mounts(model, imus: dict) -> tuple[ImuMount, ...]:
    """Resolve mounts after the RGB cameras have been aimed in the initial pose."""
    mirror = np.diag([1.0, -1.0, 1.0])
    mounts = []
    for name in IMU_MOUNTS:
        settings = imus[name.replace("left_", "right_")]
        if name == "waist":
            camera = model.camera("sensor_waist_rgb_camera").id
            body_id = int(model.cam_bodyid[camera])
            position = model.cam_pos[camera].copy()
            rotation = Rotation.from_quat(model.cam_quat[camera], scalar_first=True).as_matrix() @ CAMERA_FROM_OPTICAL
        else:
            body_id = model.body(name).id
            position = np.asarray(settings["position_m"], dtype=float)
            rotation = Rotation.from_euler("xyz", settings["euler_deg"], degrees=True).as_matrix()
            if name.startswith("left_"):
                position = mirror @ position
                rotation = mirror @ rotation @ mirror
        mounts.append(ImuMount(name, body_id, position, rotation, settings["frequency_hz"]))
    return tuple(mounts)


def build_sample_clock(duration_s: float, frequency_hz: int) -> np.ndarray:
    return np.arange(math.floor(duration_s * frequency_hz + 1e-9) + 1, dtype=float) / frequency_hz


def sample_trajectory_qpos(time_s, qpos, sample_times_s, quaternion_start: int) -> np.ndarray:
    """Interpolate joint coordinates and the shortest arc of the root orientation."""
    left = np.clip(np.searchsorted(time_s, sample_times_s, side="right") - 1, 0, len(time_s) - 1)
    right = np.minimum(left + 1, len(time_s) - 1)
    span_s = time_s[right] - time_s[left]
    ratio = np.divide(sample_times_s - time_s[left], span_s, out=np.zeros_like(sample_times_s), where=span_s > 0)
    ratio = np.clip(ratio, 0, 1)[:, None]
    frames = qpos[left] + ratio * (qpos[right] - qpos[left])

    quaternion = slice(quaternion_start, quaternion_start + 4)
    first, second = qpos[left, quaternion], qpos[right, quaternion]
    first = first / np.linalg.norm(first, axis=1, keepdims=True)
    second = second / np.linalg.norm(second, axis=1, keepdims=True)
    dot = np.einsum("ij,ij->i", first, second)
    second[dot < 0] *= -1
    result = first + ratio * (second - first)
    curved = np.abs(dot) < 0.9995
    angle = np.arccos(np.abs(dot[curved]))[:, None]
    result[curved] = (np.sin((1 - ratio[curved]) * angle) * first[curved]
                      + np.sin(ratio[curved] * angle) * second[curved]) / np.sin(angle)
    frames[:, quaternion] = result / np.linalg.norm(result, axis=1, keepdims=True)
    return frames


def derive_imu_channels(time_s, position_world_m, rotation_world, gravity_world_mps2) -> dict:
    """Return specific force and angular velocity in the sampled sensor axes."""
    acceleration_world = np.zeros_like(position_world_m)
    if len(time_s) >= 3:
        velocity_world = np.gradient(position_world_m, time_s, axis=0, edge_order=2)
        acceleration_world = np.gradient(velocity_world, time_s, axis=0, edge_order=2)
    specific_force = np.einsum("nji,nj->ni", rotation_world, acceleration_world - gravity_world_mps2)
    gyro_rad_s = np.zeros_like(position_world_m)
    if len(time_s) >= 2:
        frame = np.arange(len(time_s))
        first = np.maximum(frame - 1, 0)
        last = np.minimum(frame + 1, len(time_s) - 1)
        relative = rotation_world[first].transpose(0, 2, 1) @ rotation_world[last]
        as_first = Rotation.from_matrix(relative).as_rotvec() / (time_s[last] - time_s[first])[:, None]
        to_current = rotation_world.transpose(0, 2, 1) @ rotation_world[first]
        gyro_rad_s = np.einsum("nij,nj->ni", to_current, as_first)
    return {
        "time_s": time_s,
        "position_world_m": position_world_m,
        "rotation_world_from_sensor": rotation_world,
        "euler_xyz_deg": np.degrees(np.unwrap(Rotation.from_matrix(rotation_world).as_euler("xyz"), axis=0)),
        "acceleration_mps2": specific_force,
        "acceleration_valid": np.full(len(time_s), len(time_s) >= 3),
        "angular_velocity_rad_s": gyro_rad_s,
        "angular_velocity_valid": np.full(len(time_s), len(time_s) >= 2),
    }
