"""Build the calibrated scene and align the pelvis and torso orientation priors."""


from TerraSense.paths import configure_native_logging
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from TerraSense.models.human_7link.model import build_human_scene
from .gait import _DWELL_S, _smooth_step


TORSO_JOINTS = ('upper_body_pitch','upper_body_roll','upper_body_yaw')


def build_centroidal_scene(terrain, human, *, include_preview_sensors=False):
    """Use the calibrated model with its available lumbar axes and optional preview sensors."""
    configure_native_logging()
    return build_human_scene(terrain, human, three_axis_torso=True, include_preview_sensors=include_preview_sensors)


def _read_orientation_prior(problem, atlas):
    clock = problem.time_s
    strikes = np.array([step.touchdown_s for step in problem.steps])
    half = 60 / problem.parameters['cadence_spm']
    phase = np.mod((clock - strikes[0]) / (2 * half), 1.)
    step = np.interp(clock, strikes, np.arange(len(strikes)))
    left = np.floor(step).astype(int)
    right = np.minimum(left + 1, len(strikes) - 1)
    w = _smooth_step(step-left)
    from .individual_gait import get_prior_key
    regions = np.array([get_prior_key(s, atlas) for s in problem.steps])
    observed = np.zeros((len(clock), 6))
    for kind, curves in atlas['terrains'].items():
        phase_curve = PchipInterpolator(np.linspace(0,1,101), np.array(curves), axis=1)(phase).T
        gain = (1-w) * (regions[left] == kind) + w * (regions[right] == kind)
        observed += gain[:,None] * phase_curve
    envelope = _smooth_step((clock-_DWELL_S)/(1.3*half)) * _smooth_step((strikes[-1]-clock)/(1.4*half))
    return observed,envelope


def set_pelvis_orientation_prior(problem, q, atlas):
    observed,envelope = _read_orientation_prior(problem,atlas)
    axes = Rotation.from_quat(q[:,3:7],scalar_first=True).as_euler('YXZ')
    axes[:,1:] = observed[:,4:6]*envelope[:,None]
    q[:,3:7] = Rotation.from_euler('YXZ',axes).as_quat(scalar_first=True)


def _set_torso_prior(model, problem, q, atlas):
    observed,envelope = _read_orientation_prior(problem,atlas)
    observed = observed[:,:3].copy()
    indices = [int(model.joint(k).qposadr[0]) for k in TORSO_JOINTS]
    root = Rotation.from_quat(q[:,3:7], scalar_first=True)
    # Preserve the optically calibrated sagittal prior and add observed frontal and axial rotation.
    desired = root * Rotation.from_rotvec(np.column_stack([np.zeros(len(q)),q[:,indices[0]],np.zeros(len(q))]))
    observed[:,0] = desired.as_euler('YXZ')[:,0]
    observed[:,1:] *= envelope[:,None]
    q[:,indices] = (root.inv() * Rotation.from_euler('YXZ', observed)).as_euler('YXZ')
    return indices
