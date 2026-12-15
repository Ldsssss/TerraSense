"""Kinematic references and rotation errors for both feet."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np


SIDES = ("left", "right")
JOINT_NAMES = (
    "hip_external",
    "hip_abduction",
    "hip_flexion",
    "knee_flexion",
    "ankle_dorsiflexion",
    "ankle_inversion",
)
FOOT_REFERENCES = ("sole", "heel", "forefoot")


def _object_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"七连杆模型缺少 MuJoCo 对象 {name}")
    return object_id


@dataclass(frozen=True)
class GaitModelReferences:
    pelvis: int
    feet: np.ndarray
    foot_geoms: np.ndarray
    joint_qpos: dict[str, int]
    joint_dofs: np.ndarray
    root_translation_dofs: np.ndarray
    root_rotation_dofs: np.ndarray
    lower_limits: np.ndarray
    upper_limits: np.ndarray


def get_gait_model_references(model):
    root = _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_root")
    if model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("pelvis_root 应为自由关节")
    pelvis = _object_id(model, mujoco.mjtObj.mjOBJ_SITE, "pelvis_ref")
    foot_refs = [
        [_object_id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_{ref}_ref")
         for ref in FOOT_REFERENCES]
        for side in SIDES
    ]
    foot_geoms = [
        _object_id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_geom") for side in SIDES
    ]
    if np.any(model.geom_type[foot_geoms] != mujoco.mjtGeom.mjGEOM_BOX):
        raise ValueError("足底净空核验需要七连杆足部盒体")
    joints = {
        f"{side}_{joint}": _object_id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{joint}")
        for side in SIDES
        for joint in JOINT_NAMES
    }
    joint_ids = list(joints.values())
    if (np.any(model.jnt_type[joint_ids] != mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.jnt_limited[joint_ids])):
        raise ValueError("行走 IK 要求七连杆的 12 个关节自由度具备铰链限位")
    root_dof = model.jnt_dofadr[root]
    return GaitModelReferences(
        pelvis=pelvis,
        feet=np.asarray(foot_refs),
        foot_geoms=np.asarray(foot_geoms),
        joint_qpos={name: int(model.jnt_qposadr[joint]) for name, joint in joints.items()},
        joint_dofs=model.jnt_dofadr[joint_ids],
        root_translation_dofs=np.arange(root_dof, root_dof + 3),
        root_rotation_dofs=np.arange(root_dof + 3, root_dof + 6),
        lower_limits=model.jnt_range[joint_ids, 0],
        upper_limits=model.jnt_range[joint_ids, 1],
    )


def foot_rotation_error(target_rotation, actual_rotation):
    rotation = target_rotation @ actual_rotation.T
    vector_x = 0.5 * (rotation[2, 1] - rotation[1, 2])
    vector_y = 0.5 * (rotation[0, 2] - rotation[2, 0])
    vector_z = 0.5 * (rotation[1, 0] - rotation[0, 1])
    sine = math.hypot(vector_x, vector_y, vector_z)
    cosine = 0.5 * (rotation[0, 0] + rotation[1, 1] + rotation[2, 2] - 1.0)
    if sine > 1e-9:
        scale = math.atan2(sine, cosine) / sine
        return np.array((vector_x * scale, vector_y * scale, vector_z * scale))
    if cosine < 0:
        # The rotation's fixed eigenvector remains defined at a half turn.
        _, _, basis = np.linalg.svd(rotation - np.eye(3))
        return np.pi * basis[-1]
    return np.array((vector_x, vector_y, vector_z))
