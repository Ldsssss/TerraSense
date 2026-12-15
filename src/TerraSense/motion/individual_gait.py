"""Resolve individual gait settings without modifying shared motion assets."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .course_spline import _ROOT_ANGLE_RATE_RADPS, _ROOT_RATE_MPS

DESCRIPTORS = (
    "hip_mean", "hip_range", "ankle_mean", "knee_peak_phase",
    "knee_touchdown", "knee_liftoff", "stance_knee_angle", "pelvis_pitch",
)
SUPPORT_FIELD = "double_support_of_next_step"
DEFAULT_JOINT_RATES = {
    "hip_external": 320., "hip_abduction": 320., "hip_flexion": 480.,
    "knee_flexion": 580., "ankle_dorsiflexion": 460., "ankle_inversion": 320.,
}
DEFAULT_RATE_LIMITS = {
    **{f"{joint}_rate_deg_s": rate for joint, rate in DEFAULT_JOINT_RATES.items()},
    **{f"translation_{axis}_m_s": float(r) for axis, r in zip("xyz", _ROOT_RATE_MPS)},
    **{f"rotation_{axis}_rad_s": float(r) for axis, r in zip("xyz", _ROOT_ANGLE_RATE_RADPS)},
}


def _check_numbers(fields, allowed):
    if not isinstance(fields, dict) or fields.keys() - set(allowed):
        raise ValueError(f"允许的运动参数为 {', '.join(allowed)}。")
    for name, number in fields.items():
        try:
            valid = type(number) in (int, float) and math.isfinite(number)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{name} 须为有限数值。")


def validate_individual(fields):
    _check_numbers(fields, (*DESCRIPTORS, SUPPORT_FIELD))
    for key in ("knee_peak_phase", SUPPORT_FIELD):
        if key in fields and not 0 <= fields[key] < 1:
            raise ValueError(f"{key} 须在 [0, 1) 内。")
    if fields.get("hip_range", 0) < 0:
        raise ValueError("hip_range 须为非负数。")


def resolve_rate_limits(fields):
    _check_numbers(fields, DEFAULT_RATE_LIMITS)
    for name, limit in fields.items():
        if limit <= 0:
            raise ValueError(f"{name} 须为正数。")
    return DEFAULT_RATE_LIMITS | fields


def get_rate_limits(targets):
    """The velocity bounds apply to the continuous route, including transitions."""
    settings = resolve_rate_limits(targets[0].get("rate_limits", {}) if targets else {})
    joints = {key: settings[f"{key}_rate_deg_s"] for key in DEFAULT_JOINT_RATES}
    translation = np.array([settings[f"translation_{a}_m_s"] for a in "xyz"])
    rotation = np.array([settings[f"rotation_{a}_rad_s"] for a in "xyz"])
    return joints, translation, rotation


_PHASE = np.linspace(0., 1., 101)


def _kernel(phase, knots):
    delta = np.sin(np.pi * (phase[:, None] - knots)) / (np.pi * .085)
    return np.exp(-.5 * delta ** 2)


def _sample_cycle(values, phase):
    index = (phase % 1.) * 100.
    left = np.floor(index).astype(int)
    return values[left % 100] + (values[(left + 1) % 100] - values[left % 100]) * (index - left)


def _adjust_joint(values, joint, settings):
    cycle = values - (values[-1] - values[0]) * (_PHASE - .5)
    phase = _PHASE.copy()
    if joint == "knee" and "knee_peak_phase" in settings:
        shift = (settings["knee_peak_phase"] - cycle[:100].argmax() * .01 + .5) % 1 - .5
        phase -= .02 * np.tanh(shift / .02)
    increments = np.diff(phase)
    phase = phase[0] + np.r_[0., np.cumsum(increments)] / increments.sum()
    curve = _sample_cycle(cycle, phase)
    mean = curve[:100].mean()
    if joint == "hip" and "hip_range" in settings:
        curve = (curve - mean) * (settings["hip_range"] / np.ptp(curve)) + mean
    curve += settings.get(f"{joint}_mean", mean) - mean
    if joint == "knee":
        # Anchor the stance minimum and both contact events on the periodic cycle.
        minimum = (24 + np.argmin(curve[24:47])) / 100.
        anchors = {"stance_knee_angle": minimum, "knee_touchdown": 0.,
                   "knee_liftoff": .5 + .5 * settings[SUPPORT_FIELD]}
        knots = np.array([at for name, at in anchors.items() if name in settings])
        if knots.size:
            offsets = [settings[name] for name in anchors if name in settings] - _sample_cycle(curve, knots)
            weights = np.linalg.solve(_kernel(knots, knots) + .05 * np.eye(len(knots)), offsets)
            curve += _kernel(_PHASE, knots) @ weights
    curve[-1] = curve[0]
    return curve


def get_prior_key(step, atlas):
    segment = step.end.surface.segment
    return atlas.get("segment_keys", {}).get(segment.index, segment.terrain)


def build_segment_priors(atlas, torso, targets):
    """Create local phase curves, using the shared terrain values for omitted quantities."""
    motion = dict(atlas, terrains=atlas["terrains"].copy(), segment_keys={})
    orientation = dict(torso, terrains=torso["terrains"].copy(), segment_keys={})
    for target in targets or ():
        settings = target.get("individual", {})
        if not settings.keys() & set(DESCRIPTORS):
            continue
        terrain, index = target["terrain"], target["segment_index"]
        key = f"{terrain}/{index}"
        a = np.array(atlas["terrains"][terrain], dtype=float)
        o = np.array(torso["terrains"][terrain], dtype=float)
        for i, joint in enumerate(("hip", "knee", "ankle")):
            a[i] = _adjust_joint(a[i], joint, settings)
        if "pelvis_pitch" in settings:
            rotations = Rotation.from_euler("YXZ", o[3:].T)
            base = rotations[:-1].mean()
            angles = base.as_euler("YXZ", degrees=True)
            angles[0] = settings["pelvis_pitch"]
            adjusted = Rotation.from_euler("YXZ", angles, degrees=True) * base.inv() * rotations
            o[3:] = adjusted.as_euler("YXZ").T
            a[6] += angles[0] - a[6, :100].mean()
        motion["terrains"][key] = a.tolist()
        orientation["terrains"][key] = o.tolist()
        motion["segment_keys"][index] = orientation["segment_keys"][index] = key
    return motion, orientation


def coordinate_pelvis(problem, reference, anchored):
    """Smooth forward travel and blend stance-derived height across support transfers."""
    t = np.asarray(problem.time_s)
    h = 60. / problem.parameters["cadence_spm"]
    dt = np.gradient(t)
    confidence = np.ones_like(t)
    td = np.array([s.touchdown_s for s in problem.steps])

    def blend(u):
        x = np.clip(u, 0., 1.)
        return x * x * (3. - 2. * x)

    for prev, step in zip(td, problem.steps[1:]):
        length = step.liftoff_s - prev
        if length > 1.e-10:
            transfer = blend((t - prev) / length)
            confidence *= 1. - 4. * transfer * (1. - transfer)

    def smooth(value, width, quality):
        result = np.empty_like(t)
        for start in range(0, len(t), 256):
            selection = slice(start, start + 256)
            distance = (t[selection, None] - t[None, :]) / (width * h)
            w = np.exp(-.5 * distance ** 2) * (dt * quality)[None, :]
            result[selection] = (w @ value) / w.sum(axis=1)
        return result

    result = reference.copy()
    outer = np.clip(np.minimum(t - t[0], t[-1] - t) / h - .5, 0., 1.)
    result[:, 0] += outer * (smooth(reference[:, 0], .42, 1.) - reference[:, 0])
    if len(td) >= 2:
        taper = blend((t - td[0]) / h) * blend((td[-1] - t) / h)
        foot_mid = [.5 * (a.end_m[1] + b.end_m[1]) for a, b in zip(problem.steps, problem.steps[1:])]
        center = np.interp(t, .5 * (td[1:] + td[:-1]), foot_mid)
        result[:, 1] -= taper * smooth(reference[:, 1] - center, .65, 1.)
    result[:, 2] += .70 * smooth(anchored[:, 2] - reference[:, 2], .16, confidence)
    return result
