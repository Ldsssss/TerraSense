"""Resolve output streams and align single-frame requests to the MuJoCo clock."""

from decimal import Decimal, ROUND_HALF_DOWN
import math

import numpy as np

from TerraSense.models.sensor_sampling import IMU_MOUNTS, build_sample_clock


RIGS = ("waist", "knee")
STREAMS = tuple(f"{rig}.{channel}" for rig in RIGS for channel in ("rgb", "depth", "tof")) + tuple(
    f"imu.{mount}" for mount in IMU_MOUNTS)


def select_streams(only=None):
    if only is None:
        return STREAMS
    tokens = only.split(",") if isinstance(only, str) else only
    selected = set()
    for token in tokens:
        key = token.strip()
        matches = [name for name in STREAMS if key == name or key in name.split(".")]
        if not matches:
            raise ValueError(f"未知的传感器选择 {key!r}，可选 {', '.join(STREAMS)}")
        selected.update(matches)
    if not selected:
        raise ValueError("请至少选择一路输出")
    return tuple(name for name in STREAMS if name in selected)


def nearest_physics_step(milliseconds, timestep_s, duration_s):
    if not math.isfinite(milliseconds):
        raise ValueError("毫秒数须为有限数值")
    step = Decimal(str(timestep_s))
    # A numerically integrated endpoint can lie a few ulps below an exact tick.
    last = math.floor((duration_s + 8 * math.ulp(duration_s)) / timestep_s)
    tick = (Decimal(str(milliseconds)) / (1000 * step)).to_integral_value(rounding=ROUND_HALF_DOWN)
    index = min(last, max(0, int(tick)))
    return index, float(index * step)


def imu_evaluation_clock(duration_s, frequency_hz, frame_s):
    if frame_s is None:
        return build_sample_clock(duration_s, frequency_hz), None
    # Preserve each IMU's derivative spacing and continuous Euler-angle convention.
    before = math.floor(frame_s * frequency_hz + 1e-10)
    after = math.floor((duration_s - frame_s) * frequency_hz + 1e-10)
    # Earlier orientations establish the unwrapped angle. Three future poses suffice
    # for both gradients, including second-order one-sided endpoint differences.
    times = frame_s + np.arange(-before, min(after, 3) + 1) / frequency_hz
    return np.clip(times, 0, duration_s), before
