"""Select compiled MuJoCo collision geometry and query nearby distances."""

import math

import mujoco
import numpy as np


def collision_compatible(model, geom, other):
    """Apply the MuJoCo collision bitmask rule to geom IDs or broadcast arrays."""
    return (
        (model.geom_contype[geom] & model.geom_conaffinity[other])
        | (model.geom_contype[other] & model.geom_conaffinity[geom])
    ) != 0


def get_world_collision_mask(model, collider_ids=None):
    """Return worldbody collision geoms, optionally compatible with given geoms."""
    world = model.geom_bodyid == 0
    if collider_ids is None:
        return world & ((model.geom_contype | model.geom_conaffinity) != 0)
    world_ids = np.flatnonzero(world)
    colliders = np.atleast_1d(np.asarray(collider_ids, dtype=int))
    world[world_ids] = np.any(collision_compatible(model, world_ids[:, None], colliders), axis=1)
    return world


class GeomDistanceQuery:
    """Query pairs in order, rejecting safely separated static box pairs."""

    def __init__(self, model, pairs, cutoff_m):
        self.model = model
        self.pairs = [(int(a), int(b)) for a, b in pairs]
        self.cutoff_m = cutoff_m
        first, second = np.asarray(self.pairs, dtype=np.intp).reshape((-1, 2)).T
        static_boxes = (model.geom_bodyid[first] == 0) & (model.geom_type[first] == mujoco.mjtGeom.mjGEOM_BOX)
        finite_shapes = np.isin(model.geom_type[second], (
            mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID, mujoco.mjtGeom.mjGEOM_CYLINDER,
        ))
        prunable = static_boxes & finite_shapes & (model.geom_rbound[second] > 0)
        boxes, order = np.unique(first[prunable], return_inverse=True)
        half_extents_m = np.empty((len(boxes), 3))
        matrix = np.empty(9)
        for index, geom in enumerate(boxes):
            mujoco.mju_quat2Mat(matrix, model.geom_quat[geom])
            half_extents_m[index] = np.abs(matrix.reshape(3, 3)) @ model.geom_size[geom]
        self.prunable = np.flatnonzero(prunable)
        self.box_centers_m = model.geom_pos[first[prunable]]
        self.colliders = second[prunable]
        # The collider's bounding sphere and the box's world AABB are conservative.
        # Keep near-cutoff pairs in the native query to absorb roundoff.
        radii_m = model.geom_rbound[self.colliders] + cutoff_m + 1e-9
        self.separation_m = half_extents_m[order] + radii_m[:, None]

    def get_distances(self, data):
        if not len(self.prunable):
            return np.asarray([mujoco.mj_geomDistance(self.model, data, a, b, self.cutoff_m, None)
                               for a, b in self.pairs])
        deltas_m = data.geom_xpos[self.colliders] - self.box_centers_m
        query = np.ones(len(self.pairs), dtype=bool)
        query[self.prunable] = ~np.any(np.abs(deltas_m) > self.separation_m, axis=1)
        distances_m = np.full(len(self.pairs), self.cutoff_m)
        for index in np.flatnonzero(query):
            a, b = self.pairs[index]
            distances_m[index] = mujoco.mj_geomDistance(self.model, data, a, b, self.cutoff_m, None)
        return distances_m


_DOWN = np.array([0.0, 0.0, -1.0])


def sample_surface_height(
    model: mujoco.MjModel, data: mujoco.MjData, x_m: float, y_m: float, ceiling_m: float
) -> tuple[float | None, int]:
    """Find the closest worldbody collider beneath a point."""
    point = np.array([x_m, y_m, ceiling_m], dtype=float)
    closest_distance_m = math.inf
    closest_id = -1
    for geom_id in np.flatnonzero(get_world_collision_mask(model)):
        geom_type = model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            distance_m = mujoco.mj_rayMesh(model, data, geom_id, point, _DOWN)
        elif geom_type == mujoco.mjtGeom.mjGEOM_HFIELD:
            distance_m = mujoco.mj_rayHfield(model, data, geom_id, point, _DOWN)
        else:
            distance_m = mujoco.mju_rayGeom(
                data.geom_xpos[geom_id], data.geom_xmat[geom_id], model.geom_size[geom_id],
                point, _DOWN, geom_type,
            )
        if 0 <= distance_m < closest_distance_m:
            closest_distance_m = distance_m
            closest_id = int(geom_id)
    if closest_id < 0:
        return None, -1
    return ceiling_m - closest_distance_m, closest_id
