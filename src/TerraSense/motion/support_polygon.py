"""Measure the horizontal projection of geometric foot support in a MuJoCo pose.

The signed margin uses the pelvis subtree CoM and a convex hull of the
near-contact loci. Contact tolerances account for the kinematic foot targets.
The result describes geometry and gravity projection, including on ramps and
across tread heights. It carries neither foot loads nor a force balance.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from TerraSense.terrains.collision import collision_compatible, get_world_collision_mask

from .ik import SIDES


_POLYGON_TOLERANCE_M = 1e-8
_CONTACT_LOCUS_TOLERANCE_M = 1e-5
_DEFAULT_COPLANAR_TOLERANCE_M = 5e-4
_UPWARD_NORMAL_TOLERANCE = 1e-6
_SOLE_CORNERS = np.array(((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)))


@dataclass(frozen=True)
class FootSupportPatch:
    side: str
    mode: str
    points_world_m: tuple[tuple[float, float, float], ...]
    terrain_geom_ids: tuple[int, ...]
    boundary_dimension: int
    minimum_gap_m: float | None
    mujoco_contact_count: int
    excessive_penetration: bool


@dataclass(frozen=True)
class SupportPolygonFrame:
    time_s: float | None
    com_world_m: tuple[float, float, float]
    mass_kg: float
    vertices_world_xy_m: tuple[tuple[float, float], ...]
    signed_margin_m: float | None
    feet: tuple[FootSupportPatch, FootSupportPatch]
    support_mode: str
    boundary_dimension: int
    coplanar_horizontal: bool


@dataclass(frozen=True)
class _TerrainTop:
    geom_id: int
    border_xy_m: np.ndarray | None
    point_m: np.ndarray
    normal: np.ndarray
    low_xy_m: np.ndarray | None
    high_xy_m: np.ndarray | None

    def height_at(self, xy_m):
        return self.point_m[2] - (xy_m - self.point_m[:2]) @ self.normal[:2] / self.normal[2]


def _cross_2d(a, b):
    return a[0] * b[1] - a[1] * b[0]


def convex_hull_xy(points_xy_m) -> np.ndarray:
    """Return a CCW hull, preserving point and segment degeneracy."""
    points = np.asarray(points_xy_m, dtype=float)
    if not points.size:
        return np.empty((0, 2), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("支撑点需为有限的 XY 坐标。")
    order = np.lexsort((points[:, 1], points[:, 0]))
    sorted_points = points[order]

    def chain(candidates):
        result = []
        for point in candidates:
            while len(result) >= 2:
                previous = result[-1] - result[-2]
                if _cross_2d(previous, point - result[-1]) > _POLYGON_TOLERANCE_M * np.linalg.norm(previous):
                    break
                result.pop()
            if not result or np.linalg.norm(point - result[-1]) > _POLYGON_TOLERANCE_M:
                result.append(point)
        return result

    front = chain(sorted_points)
    if len(front) == 1:
        return np.asarray(front)
    return np.asarray(front[:-1] + chain(reversed(sorted_points))[:-1])


def signed_support_margin(hull_xy_m, point_xy_m) -> float | None:
    """Measure signed Euclidean distance from a point to the convex hull.

    A point or segment has zero margin on itself and negative margin elsewhere.
    The empty hull returns None.
    """
    vertices = np.asarray(hull_xy_m, dtype=float)
    point = np.asarray(point_xy_m, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("质心水平投影需为有限的 XY 坐标。")
    if not vertices.size:
        return None
    if len(vertices) == 1:
        distance = float(np.linalg.norm(vertices[0] - point))
        return 0.0 if distance <= _POLYGON_TOLERANCE_M else -distance

    edge_starts = vertices
    edges = np.roll(vertices, -1, axis=0) - vertices
    delta = point - edge_starts
    length_sq = np.sum(edges ** 2, axis=1)
    parameters = np.clip(np.sum(delta * edges, axis=1) / length_sq, 0, 1)
    distances = np.linalg.norm(delta - edges * parameters[:, None], axis=1)
    distance = float(distances.min())
    if distance <= _POLYGON_TOLERANCE_M:
        return 0.0
    if len(vertices) == 2:
        return -distance
    inside = np.all(edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0] >= 0)
    return distance if inside else -distance


def _clip_xy(vertices, border):
    """Clip a convex projected polygon against a CCW terrain border."""
    if border is None:
        return vertices
    for a, b in zip(border, np.roll(border, -1, axis=0)):
        if not len(vertices):
            break
        edge = b - a
        normal = np.array((-edge[1], edge[0])) / np.linalg.norm(edge)
        distances = (vertices - a) @ normal
        clipped = []
        for current, end in enumerate(vertices):
            previous = current - 1
            d0, d1 = distances[previous], distances[current]
            outside0, outside1 = d0 < -_POLYGON_TOLERANCE_M, d1 < -_POLYGON_TOLERANCE_M
            if outside0 != outside1:
                start = vertices[previous]
                fraction = np.clip(d0 / (d0 - d1), 0, 1)
                clipped.append(start + fraction * (end - start))
            if not outside1:
                clipped.append(end)
        vertices = np.asarray(clipped).reshape(-1, 2)
    return vertices


def _make_top(geom_id, point_m, unit_normal, border_m):
    border = None if border_m is None else convex_hull_xy(border_m[:, :2])
    return _TerrainTop(
        geom_id, border, point_m.copy(), unit_normal.copy(),
        None if border is None else border.min(axis=0),
        None if border is None else border.max(axis=0),
    )


def _get_terrain_tops(model, data, foot_ids):
    result = []
    terrain_ids = np.flatnonzero(get_world_collision_mask(model, foot_ids))
    for geom_id in terrain_ids:
        position = data.geom_xpos[geom_id]
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        geom_type = model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
            if rotation[2, 2] > _UPWARD_NORMAL_TOLERANCE:
                result.append(_make_top(int(geom_id), position, rotation[:, 2], None))
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            if rotation[2, 2] > _UPWARD_NORMAL_TOLERANCE:
                local = _SOLE_CORNERS * model.geom_size[geom_id]
                local[:, 2] *= -1
                world = local @ rotation.T + position
                result.append(_make_top(int(geom_id), world[0], rotation[:, 2], world))
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom_id]
            start = model.mesh_vertadr[mesh]
            face_start = model.mesh_faceadr[mesh]
            corners = model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ rotation.T + position
            for face in model.mesh_face[face_start:face_start + model.mesh_facenum[mesh]]:
                triangle = corners[face]
                normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
                magnitude = np.linalg.norm(normal)
                if magnitude > 0 and normal[2] > _UPWARD_NORMAL_TOLERANCE * magnitude:
                    result.append(_make_top(int(geom_id), triangle[0], normal / magnitude, triangle))
        else:
            raise ValueError("支撑域诊断使用盒体、平面或三角网格地形。")
    return result


def _get_model_refs(model):
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    foot_ids = tuple(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_geom") for side in SIDES
    )
    if pelvis < 0 or any(foot < 0 for foot in foot_ids) or model.body_subtreemass[pelvis] <= 0:
        raise ValueError("支撑域诊断需要带质量的骨盆子树和左右足盒。")
    if any(model.geom_type[foot] != mujoco.mjtGeom.mjGEOM_BOX for foot in foot_ids):
        raise ValueError("当前支撑域诊断使用足部盒体。")
    return pelvis, foot_ids


def _get_dimension(vertices):
    return min(len(vertices) - 1, 2)


def _measure_foot(model, data, foot, side, tops, contact_tolerance_m, coplanar_tolerance_m):
    position = data.geom_xpos[foot]
    rotation = data.geom_xmat[foot].reshape(3, 3)
    size = model.geom_size[foot]
    native_contacts = [
        float(contact.dist) for contact in data.contact
        if foot in contact.geom and any(
            geom >= 0 and model.geom_bodyid[geom] == 0
            for geom in contact.geom
        )
    ]
    native_penetration = bool(native_contacts and min(native_contacts) < -contact_tolerance_m)
    if rotation[2, 2] <= _UPWARD_NORMAL_TOLERANCE:
        return FootSupportPatch(side, "none", (), (), -1, None, len(native_contacts), native_penetration), ()

    sole = (_SOLE_CORNERS * size) @ rotation.T + position
    sole_xy = sole[:, :2]
    sole_normal = rotation[:, 2]
    low = sole_xy.min(axis=0)
    high = sole_xy.max(axis=0)
    near = []
    gaps_m = []
    for top in tops:
        if top.border_xy_m is not None and (
            np.any(high < top.low_xy_m - _POLYGON_TOLERANCE_M)
            or np.any(low > top.high_xy_m + _POLYGON_TOLERANCE_M)
        ):
            continue
        if not collision_compatible(model, foot, top.geom_id):
            continue
        overlap_xy = _clip_xy(sole_xy, top.border_xy_m)
        if not len(overlap_xy):
            continue
        height_m = top.height_at(overlap_xy)
        foot_height_m = sole[0, 2] - (overlap_xy - sole[0, :2]) @ sole_normal[:2] / sole_normal[2]
        gaps = foot_height_m - height_m
        gap = float(gaps.min())
        gaps_m.append(gap)
        if abs(gap) <= contact_tolerance_m:
            # Use the complete footprint to test relative tilt. Small pieces
            # cut by a mesh diagonal must retain the genuine heel or toe locus.
            sole_gap_m = sole[:, 2] - top.height_at(sole_xy)
            coplanar = (
                np.ptp(sole_gap_m) <= coplanar_tolerance_m
                and gaps.max() <= contact_tolerance_m
            )
            locus = np.ones(len(overlap_xy), dtype=bool) if coplanar else (
                gaps <= gap + _CONTACT_LOCUS_TOLERANCE_M
            )
            points_m = np.column_stack((overlap_xy[locus], height_m[locus]))
            near.append((top, points_m, gap, coplanar))

    minimum_gap_m = min(gaps_m, default=None)
    excessive_penetration = native_penetration or (
        minimum_gap_m is not None and minimum_gap_m < -contact_tolerance_m
    )
    if not near or excessive_penetration:
        return FootSupportPatch(
            side, "none", (), (), -1, minimum_gap_m, len(native_contacts), excessive_penetration,
        ), ()

    # Choose the active lowest-gap features; coplanar mesh triangles share a patch.
    near = [
        (top, points) for top, points, gap, coplanar in near
        if gap <= minimum_gap_m + (
            max(coplanar_tolerance_m, _CONTACT_LOCUS_TOLERANCE_M)
            if coplanar else _CONTACT_LOCUS_TOLERANCE_M
        )
    ]
    points_m = np.concatenate([points for _, points in near], axis=0)
    hull = convex_hull_xy(points_m[:, :2])
    dimension = _get_dimension(hull)
    local_x = ((points_m - position) @ rotation)[:, 0]
    if dimension == 2:
        mode = "sole"
    elif np.min(local_x) > size[0] * 0.5:
        mode = "forefoot"
    elif np.max(local_x) < -size[0] * 0.5:
        mode = "heel"
    else:
        mode = "edge"
    return FootSupportPatch(
        side, mode, tuple(map(tuple, points_m.tolist())),
        tuple(sorted({top.geom_id for top, _ in near})), dimension,
        minimum_gap_m, len(native_contacts), False,
    ), tuple(top.normal for top, _ in near)


def _check_tolerance(value, name):
    tolerance_m = float(value)
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError(f"{name}须为非负有限数值。")
    return tolerance_m


def _update_pose(model, data):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_collision(model, data)


def _measure_frame(model, data, refs, tops, contact_tolerance_m, coplanar_tolerance_m, time_s):
    pelvis, foot_ids = refs
    patches = [
        _measure_foot(model, data, foot, side, tops, contact_tolerance_m, coplanar_tolerance_m)
        for foot, side in zip(foot_ids, SIDES)
    ]
    feet = tuple(patch for patch, _ in patches)
    points = np.array([point for foot in feet for point in foot.points_world_m]).reshape(-1, 3)
    active = [foot.side for foot in feet if foot.points_world_m]
    mode = "double" if len(active) == 2 else next(iter(active), "none")
    hull = convex_hull_xy(points[:, :2])
    center_m = data.subtree_com[pelvis]
    normals = [normal for _, normals in patches for normal in normals]
    horizontal = bool(
        len(points) and np.ptp(points[:, 2]) <= coplanar_tolerance_m
        and all(np.linalg.norm(normal[:2]) <= _UPWARD_NORMAL_TOLERANCE for normal in normals)
    )
    return SupportPolygonFrame(
        time_s, tuple(center_m.tolist()), float(model.body_subtreemass[pelvis]),
        tuple(map(tuple, hull.tolist())), signed_support_margin(hull, center_m[:2]),
        feet, mode, _get_dimension(hull), horizontal,
    )


def inspect_support_trajectory(
    model, qpos_frames, *, time_s=None, contact_tolerance_m=0.002,
    coplanar_tolerance_m=_DEFAULT_COPLANAR_TOLERANCE_M, progress_callback=None,
) -> tuple[SupportPolygonFrame, ...]:
    """Inspect replay coordinates with independent MuJoCo data and a static terrain cache."""
    qpos = np.asarray(qpos_frames, dtype=float)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or not np.all(np.isfinite(qpos)):
        raise ValueError("轨迹需提供有限的 MuJoCo 姿态并匹配模型维度。")
    timeline = None if time_s is None else np.asarray(time_s, dtype=float)
    if timeline is not None and (
        timeline.shape != (len(qpos),) or not np.all(np.isfinite(timeline)) or np.any(np.diff(timeline) <= 0)
    ):
        raise ValueError("轨迹时间需逐帧对应且严格递增。")
    contact_tolerance_m = _check_tolerance(contact_tolerance_m, "接触容差")
    coplanar_tolerance_m = _check_tolerance(coplanar_tolerance_m, "共面容差")
    refs = _get_model_refs(model)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    tops = _get_terrain_tops(model, data, refs[1])
    result = []
    for i, state in enumerate(qpos):
        data.qpos[:] = state
        _update_pose(model, data)
        timestamp = None if timeline is None else float(timeline[i])
        result.append(_measure_frame(model, data, refs, tops, contact_tolerance_m, coplanar_tolerance_m, timestamp))
        if progress_callback is not None:
            interval = max(1, len(qpos) // 100)
            if (i + 1) % interval == 0 or i + 1 == len(qpos):
                progress_callback((i + 1) / len(qpos))
    return tuple(result)


def get_support_horizontal_slice(vertices_xy_m, y_m):
    """Intersect a convex support locus with the sagittal line at the CoM's Y."""
    if not len(vertices_xy_m):
        return None
    crossings = []
    for index, (x1_m, y1_m) in enumerate(vertices_xy_m):
        x0_m, y0_m = vertices_xy_m[index - 1]
        if abs(y0_m - y1_m) <= _POLYGON_TOLERANCE_M:
            if abs(y_m - y0_m) <= _POLYGON_TOLERANCE_M:
                crossings.extend((x0_m, x1_m))
            continue
        if min(y0_m, y1_m) - _POLYGON_TOLERANCE_M <= y_m <= max(y0_m, y1_m) + _POLYGON_TOLERANCE_M:
            fraction = min(1.0, max(0.0, (y_m - y0_m) / (y1_m - y0_m)))
            crossings.append(x0_m + fraction * (x1_m - x0_m))
    return (min(crossings), max(crossings)) if crossings else None
