"""Reference-relative smoothing for the sagittal joint channels of the phase atlas."""

import numpy as np


def relative_velocity_error(increments, bounds, reference, addresses, names):
    """Return normalized joint velocity errors without changing physical rate bounds.

    Root and other channels have no scalar sagittal atlas curves. Leave their
    absolute velocity regularization intact. The caller differences these
    residuals across adjacent intervals using the same nonuniform clock.
    """
    channels = {"hip_flexion", "knee_flexion", "ankle_dorsiflexion"}
    wanted = {f"{side}_{channel}" for side in ("left", "right") for channel in channels}
    if len(names) != len(addresses) or len(set(names)) != len(names) or not wanted.issubset(names):
        raise ValueError("缺少双侧屈伸参考或关节映射重复")
    if increments.shape != bounds.shape or increments.shape != (len(reference) - 1, 6 + len(names)):
        raise ValueError("参考帧与速度区间的尺寸不匹配")
    if not np.isfinite(bounds).all() or np.any(bounds <= 0):
        raise ValueError("真实时间和速度上限必须为正")
    cols = np.array([i for i, name in enumerate(names) if name in wanted], dtype=int)
    basis = reference[:, np.asarray(addresses)[cols]]
    if not np.isfinite(basis).all():
        raise ValueError("关节参考值无效")
    result = increments / bounds
    result[:, 6 + cols] = (increments[:, 6 + cols] - np.diff(basis, axis=0)) / bounds[:, 6 + cols]
    return result.ravel()
