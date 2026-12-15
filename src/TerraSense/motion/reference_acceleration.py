"""Vertical CoM acceleration target from a fitted, physically timed pose reference."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfiltfilt


def compute_vertical_acceleration(time_s, center_z_m, sample_rate_hz, cutoff_hz=6.0):
    """Return one target for each interior QP time, without reading force-plate data.

    Resample before differentiating to avoid overweighting short event intervals.
    Use the same fourth-order, zero-phase low pass as the force readback.
    """
    time = np.asarray(time_s, dtype=float)
    height = np.asarray(center_z_m, dtype=float)
    if (time.ndim != 1 or height.shape != time.shape or time.size < 3
            or not np.isfinite(time).all() or not np.isfinite(height).all() or np.any(np.diff(time) <= 0)):
        raise ValueError("质心高度与时间必须一一对应、有限且时刻严格递增")
    if not np.isfinite([sample_rate_hz, cutoff_hz]).all() or not 0 < 2 * cutoff_hz < sample_rate_hz:
        raise ValueError("滤波截止频率须低于采样率的一半")
    duration = time[-1] - time[0]
    count = round(duration * sample_rate_hz)
    if count < 3 or count / duration <= 2 * cutoff_hz:
        raise ValueError("轨迹过短，无法在指定频带计算质心加速度")
    grid = np.linspace(time[0], time[-1], count + 1)
    fs = count / duration
    z = PchipInterpolator(time, height)(grid)
    raw = np.diff(z, n=2) * fs**2
    sections = butter(4, cutoff_hz, fs=fs, output="sos")
    smooth = sosfiltfilt(sections, raw, padlen=min(len(raw) - 1, 15))
    return np.interp(time[1:-1], grid[1:-1], smooth)
