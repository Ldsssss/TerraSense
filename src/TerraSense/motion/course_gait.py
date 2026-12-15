"""Kinematic walking over a continuous straight MuJoCo terrain course."""

from dataclasses import dataclass, replace
from itertools import product
import math

import mujoco
import numpy as np

from TerraSense.terrains.course import CourseSegment, CourseSurface, build_course_layout

from .gait import FootPose, _DOUBLE_SUPPORT_FRACTION, _DWELL_S, _minimum_finite, _rotation_y, _rotation_z, _sample_times, _smooth_step, inspect_walk_trajectory, POSE_RATE_HZ
from .ik import FOOT_REFERENCES, SIDES, GaitModelReferences, get_gait_model_references
from .walk_errors import WalkFootprintError, WalkParameterError
from .terrain_step_limits import uses_terrain_step_limits

_SUPPORT_MARGIN_M = 0.006
_PENETRATION_TOLERANCE_M = 0.002
_BOX_SIGNS = np.array(list(product((-1, 1), repeat=3)))
_BOX_EDGES = np.array([
    (start, end) for start in range(8) for end in range(start + 1, 8)
    if np.count_nonzero(_BOX_SIGNS[start] != _BOX_SIGNS[end]) == 1
])


@dataclass(frozen=True)
class SupportSurface:
    segment: CourseSegment
    shape: CourseSurface
    center_y_m: float
    slope: float
    offset_z_m: float

    @property
    def pitch_deg(self):
        return -math.degrees(math.atan(self.slope))

    @property
    def is_tread(self):
        return "_step_" in self.shape.name or self.shape.name.startswith("terrain_step_")


@dataclass(frozen=True)
class Foothold:
    surface: SupportSurface
    center_m: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class CourseFootstep:
    side_index: int
    liftoff_s: float
    touchdown_s: float
    start: Foothold
    end: Foothold
    step_over: bool
    peak_surface_m: float
    final: bool

    @property
    def end_m(self):
        return self.end.center_m


class CourseGeometry:
    """Support surface queries and signed vertical clearance of moving foot boxes."""

    def __init__(self, terrain_config, feet_corners_m, *, allow_tread_overhang=False, foot_length_m=None):
        self.foot_length_m = float(foot_length_m if foot_length_m is not None else np.ptp(feet_corners_m[0, :, 0]))
        self.allow_tread_overhang = allow_tread_overhang
        self.center_y_m = terrain_config.values["origin_m"][1]
        self.layout = build_course_layout(terrain_config)
        self.feet_corners_m = feet_corners_m
        self.surfaces = []
        for segment in self.layout:
            for surface in segment.surfaces:
                slope = (surface.end_z_m - surface.start_z_m) / (surface.end_x_m - surface.start_x_m)
                intercept = surface.start_z_m - slope * surface.start_x_m
                self.surfaces.append(SupportSurface(segment, surface, self.center_y_m, slope, intercept))
        if not self.surfaces:
            raise WalkFootprintError("路线为空，请先添加可落脚的地形。", kind="empty_route")
        self.surface_indices = {surface.shape.name: index for index, surface in enumerate(self.surfaces)}
        self.starts_m = np.array([surface.shape.start_x_m for surface in self.surfaces])
        self.ends_m = np.array([surface.shape.end_x_m for surface in self.surfaces])
        self.half_widths_m = np.array([surface.segment.width_m / 2 for surface in self.surfaces])

    def support_interval(self, surface, side, rotation, center_y_m, margin_m=_SUPPORT_MARGIN_M):
        rotated_m = self.feet_corners_m[side] @ rotation.T
        if np.max(np.abs(center_y_m + rotated_m[:, 1] - self.center_y_m)) > (
            surface.segment.width_m / 2 - margin_m
        ):
            return None
        low_m = surface.shape.start_x_m - np.min(rotated_m[:, 0]) + margin_m
        high_m = surface.shape.end_x_m - np.max(rotated_m[:, 0]) - margin_m
        if self.allow_tread_overhang and surface.is_tread:
            # A rigid shoe may extend over a lower adjacent step. Maintain overlap and
            # reserve the opposite boundary for the higher riser and the moving shoe.
            index = self.surface_indices[surface.shape.name]
            if index and self.surfaces[index - 1].shape.end_z_m < surface.shape.start_z_m - 1e-6:
                low_m = surface.shape.start_x_m - np.max(rotated_m[:, 0]) + margin_m
            if index + 1 < len(self.surfaces) and self.surfaces[index + 1].shape.start_z_m < surface.shape.end_z_m - 1e-6:
                high_m = surface.shape.end_x_m - np.min(rotated_m[:, 0]) - margin_m
        return (float(low_m), float(high_m)) if low_m <= high_m else None

    def _surface_range(self, low_x_m, high_x_m):
        first = self.ends_m.searchsorted(low_x_m, side="right")
        last = self.starts_m.searchsorted(high_x_m, side="left")
        return range(first, last)

    def get_point_height(self, x_m, y_m):
        indices = self._surface_range(x_m - 1e-9, x_m + 1e-9)
        heights = [
            self.surfaces[index].shape.height_at(x_m) for index in indices
            if abs(y_m - self.center_y_m) <= self.half_widths_m[index]
        ]
        return max(heights, default=np.nan)

    def get_box_clearance(self, side, position_m, rotation):
        clearances = self.get_box_clearance_by_surface(side, position_m, rotation)
        return min(clearances.values(), default=np.nan)

    def get_box_clearance_by_surface(self, side, position_m, rotation):
        """Return signed whole-foot clearance to each terrain surface."""
        points_m = self.feet_corners_m[side] @ rotation.T + position_m
        lo_x_m, hi_x_m = points_m[:, 0].min(), points_m[:, 0].max()
        lo_y_m, hi_y_m = points_m[:, 1].min(), points_m[:, 1].max()
        clearances = {}
        for index in self._surface_range(lo_x_m, hi_x_m):
            surface = self.surfaces[index]
            if (lo_y_m >= self.center_y_m + self.half_widths_m[index]
                    or hi_y_m <= self.center_y_m - self.half_widths_m[index]):
                continue
            start_m, end_m = self.starts_m[index], self.ends_m[index]
            x_m, z_m = points_m[:, 0], points_m[:, 2]
            signed_m = z_m - surface.slope * x_m - surface.offset_z_m
            contained = (start_m <= x_m) & (x_m <= end_m)
            minimum_m = np.min(signed_m[contained], initial=np.inf)
            if not np.all(contained):
                # A riser may cut an edge between box vertices. Intersect both
                # longitudinal faces of the terrain with the OBB edges.
                edge_a, edge_b = _BOX_EDGES.T
                for plane_x_m in (start_m, end_m):
                    crossing = (x_m[edge_a] < plane_x_m) != (x_m[edge_b] < plane_x_m)
                    a, b = edge_a[crossing], edge_b[crossing]
                    alpha = (plane_x_m - x_m[a]) / (x_m[b] - x_m[a])
                    intersections_m = signed_m[a] + alpha * (signed_m[b] - signed_m[a])
                    minimum_m = min(minimum_m, np.min(intersections_m, initial=np.inf))
            clearances[surface.shape.name] = float(minimum_m)
        return clearances

    def measure_clearance(self, sites_m, rotations):
        points_m = np.array([
            [point[2] - self.get_point_height(point[0], point[1]) for point in foot]
            for foot in sites_m
        ])
        boxes_m = np.array([
            self.get_box_clearance(side, sites_m[side, 0], rotations[side]) for side in range(2)
        ])
        return points_m, boxes_m

    def get_step_obstacles(self, start, end):
        x0_m, x1_m = start.center_m[0], end.center_m[0]
        first = self.surface_indices[start.surface.shape.name]
        last = self.surface_indices[end.surface.shape.name]
        surfaces = self.surfaces[first:last + 1]
        discontinuity = any(
            self.starts_m[index + 1] - self.ends_m[index] > 1e-8
            or abs(self.surfaces[index + 1].shape.start_z_m - self.surfaces[index].shape.end_z_m) > 1e-8
            for index in range(first, last)
        )
        highest_m = max(
            max(surface.shape.height_at(max(x0_m, surface.shape.start_x_m)),
                surface.shape.height_at(min(x1_m, surface.shape.end_x_m)))
            for surface in surfaces
        )
        return discontinuity, highest_m


def _get_foot_geometry(model, pose, refs):
    offsets_m, corners_m, ankle_offsets_m = [], [], []
    for side, sites in enumerate(refs.feet):
        sole_m = pose.site_xpos[sites[0]]
        sole_rotation = pose.site_xmat[sites[0]].reshape(3, 3)
        geom = refs.foot_geoms[side]
        shape_m = (_BOX_SIGNS * model.geom_size[geom]) @ pose.geom_xmat[geom].reshape(3, 3).T
        corners_m.append((shape_m + pose.geom_xpos[geom] - sole_m) @ sole_rotation)
        offsets_m.append((pose.site_xpos[sites] - sole_m) @ sole_rotation)
        ankle_m = pose.site(f"{SIDES[side]}_ankle_ref").xpos
        ankle_offsets_m.append((ankle_m - sole_m) @ sole_rotation)
    return np.asarray(offsets_m), np.asarray(corners_m), np.asarray(ankle_offsets_m)


def plan_stair_entry(*, gap_m, remaining_m, rise_m, approach_width_m, stair_width_m,
                     flat_length_m, stair_length_m, leg_length_m, surface_id):
    """Keep the steady prefix and find the shortest feasible transition in step count.

    The reach screen is the existing 3-D centre-distance bound from
    terrain_step_limits.fit_terrain_footsteps. Full-body feasibility is checked later.
    """
    if not all(math.isfinite(value) for value in (
            gap_m, remaining_m, rise_m, approach_width_m, stair_width_m, flat_length_m,
            stair_length_m, leg_length_m)):
        raise WalkFootprintError("入口参数须为有限数值", kind="terrain_step_reach", surface_id=surface_id)
    limit = 1.05 * leg_length_m
    entry_sq = limit**2 - rise_m**2 - ((approach_width_m + stair_width_m) / 2)**2
    flat_sq = limit**2 - approach_width_m**2
    if gap_m <= 0 or entry_sq <= 0 or min(flat_length_m, stair_length_m, leg_length_m) <= 0:
        raise WalkFootprintError("入口高度、横距或推进距离超出可用范围",
                                 kind="terrain_step_reach", surface_id=surface_id)
    entry_limit = math.sqrt(entry_sq)
    required = gap_m - entry_limit
    if required <= 1e-10:
        return [], entry_limit
    if flat_sq <= 0 or required > remaining_m + 1e-10:
        raise WalkFootprintError("上楼前可用平地不足以完成换步",
                                 kind="terrain_step_reach", surface_id=surface_id,
                                 minimum_extra_advance_m=required, remaining_m=remaining_m)
    flat_limit = math.sqrt(flat_sq)
    count = max(1, math.ceil(required / flat_limit - 1e-12))
    # For n new equal advances and a last rise, minimize the sum of squared
    # deviations from the two requested lengths, projected onto reachable space.
    desired = count * (gap_m + flat_length_m - stair_length_m) / (count + 1)
    travel = min(remaining_m, count * flat_limit, max(required, desired))
    if not 0 < travel < gap_m or gap_m - travel > entry_limit + 1e-9:
        raise WalkFootprintError("入口缺少可向前落脚的过渡位置",
                                 kind="terrain_step_reach", surface_id=surface_id)
    return [travel * (i + 1) / count for i in range(count)], entry_limit


def _extend_flat_before_stairs(candidates, surface, first_x, lateral, targets, plans, leg_length_m):
    if not candidates or not surface.is_tread or surface.segment.terrain != "stairs_up":
        return
    last_x, previous, rotations, previous_y = candidates[-1]
    if previous.segment.terrain != "flat" or not plans or plans[-1]["surface_id"] != previous.shape.name:
        return
    rise = float(surface.shape.height_at(first_x) - previous.shape.height_at(last_x))
    if rise <= 0:
        return
    plan = plans[-1]
    gap = float(first_x - last_x)
    extra, limit = plan_stair_entry(
        gap_m=gap, remaining_m=float(plan["usable_finish_x_m"] - last_x), rise_m=rise,
        approach_width_m=float(previous_y[0] - previous_y[1]),
        stair_width_m=float(lateral[0] - lateral[1]),
        flat_length_m=targets[previous.segment.index]["step_length_m"],
        stair_length_m=targets[surface.segment.index]["step_length_m"],
        leg_length_m=float(leg_length_m), surface_id=surface.shape.name,
    )
    # The initial standing pair consumes candidate zero, with no touchdown row.
    first_transition = len(candidates) - 1
    candidates.extend((last_x + dx, previous, rotations, previous_y) for dx in extra)
    plan["stair_entry"] = {
        "surface_id": surface.shape.name,
        "original_gap_m": gap, "reachable_horizontal_m": limit,
        "transition_centers_x_m": [float(last_x + dx) for dx in extra],
        "transition_step_indices": list(range(first_transition, first_transition + len(extra))),
        "transition_step_count": len(extra), "first_stair_side": SIDES[len(candidates) % 2],
        "entry_advance_m": gap - (extra[-1] if extra else 0.0),
    }
    plan["unallocated_end_distance_m"] = float(plan["usable_finish_x_m"] - candidates[-1][0])


def calculate_sole_width(heel_width_m, foot_length_m, toe_out_deg):
    """Mirror the yaw about the route axis, measuring width at the rear of each shoe."""
    return float(heel_width_m + foot_length_m * np.sin(np.deg2rad(toe_out_deg)))


def plan_course_footsteps(geometry, config, initial_sole_m, leg_length_m, *, surface_lead=None,
                         segment_targets=None):
    """Find complete bilateral footprints on every route surface in +X order."""
    for index, surface in enumerate(geometry.surfaces):
        if (not surface.is_tread or surface.segment.terrain != "stairs_up" or index == 0
                or geometry.surfaces[index - 1].segment.terrain != "flat"):
            continue
        if segment_targets is None:
            raise WalkFootprintError(
                "平地接上楼入口规划需要各路段的步长、步频和步宽输入。",
                kind="stair_entry_preferences_missing",
                surface_id=surface.shape.name,
                segment_index=int(surface.segment.index),
            )
    step_duration_s = 60.0 / config["cadence_spm"]
    normal_step_m = config["speed_mps"] * step_duration_s
    if segment_targets is None:
        width_m = calculate_sole_width(config["step_width_m"], geometry.foot_length_m, config["toe_out_deg"])
        y_m = geometry.center_y_m + .5 * width_m * np.array((1, -1))
    yaws = [_rotation_z(sign * config["toe_out_deg"]) for sign in (1, -1)]
    candidates = []
    surface_plans = []
    limited = uses_terrain_step_limits(segment_targets)
    for index, surface in enumerate(geometry.surfaces):
        if segment_targets is not None:
            target = segment_targets[surface.segment.index]
            normal_step_m = target["step_length_m"]
            if limited:
                normal_step_m = min(normal_step_m, 1.05*leg_length_m)
            toe_out = target["toe_out_deg"]
            width_m = calculate_sole_width(target["step_width_m"], geometry.foot_length_m, toe_out)
            y_m = geometry.center_y_m + .5 * width_m * np.array((1, -1))
            yaws = [_rotation_z(sign * toe_out) for sign in (1, -1)]
        rotations = [_rotation_y(surface.pitch_deg) @ yaw for yaw in yaws]
        bounds = [
            geometry.support_interval(surface, side, rotations[side], y_m[side]) for side in range(2)
        ]
        if any(bound is None for bound in bounds):
            projected = [geometry.feet_corners_m[side] @ rotations[side].T for side in range(2)]
            needed_depth_m = max(np.ptp(points[:, 0]) for points in projected) + 2 * _SUPPORT_MARGIN_M
            needed_width_m = 2 * (max(
                np.max(np.abs(y_m[side] - geometry.center_y_m + points[:, 1]))
                for side, points in enumerate(projected)
            ) + _SUPPORT_MARGIN_M)
            width_m = surface.segment.width_m
            depth_m = surface.shape.end_x_m - surface.shape.start_x_m
            raise WalkFootprintError(
                f"场景与步态组合缺少整足落点 · 第 {surface.segment.index + 1} 段 {surface.shape.name}。"
                f"可用长度和宽度为 {depth_m:.3f} × {width_m:.3f} m，"
                f"当前足角和步宽要求至少 {needed_depth_m:.3f} × {needed_width_m:.3f} m。",
                kind="full_sole_fit", segment_number=surface.segment.index + 1, surface_id=surface.shape.name,
                available_depth_m=float(depth_m), available_width_m=float(width_m),
                required_depth_m=float(needed_depth_m), required_width_m=float(needed_width_m),
            )
        low_m = max(bound[0] for bound in bounds)
        high_m = min(bound[1] for bound in bounds)
        if high_m < low_m:
            raise WalkFootprintError(f"场景与步态组合缺少双侧足位交集 · {surface.shape.name}。",
                                     kind="bilateral_overlap", segment_number=surface.segment.index + 1,
                                     surface_id=surface.shape.name)
        span_m = high_m - low_m
        tread_span = surface.shape.end_x_m - surface.shape.start_x_m - np.ptp((geometry.feet_corners_m[0] @ rotations[0].T)[:, 0])
        step_per_tread = surface.is_tread and segment_targets is not None
        if step_per_tread or (surface.is_tread and (span_m <= .42 or geometry.allow_tread_overhang and tread_span <= .42)) or span_m < .14:
            x_values_m = [(low_m + high_m) / 2]
        else:
            if index == 0:
                start_m = min(low_m + 0.12, max(low_m, float(np.mean(initial_sole_m[:, 0]))))
            else:
                previous = geometry.surfaces[index - 1]
                entry_drop_m = previous.shape.end_z_m - surface.shape.start_z_m
                # When descending onto a landing, do not reach past the
                # nearest full-foot placement before transferring support.
                start_inset_m = 0.01 if entry_drop_m > 0.03 else 0.10
                start_m = low_m + min(start_inset_m, 0.5 * span_m)
            finish_m = max(start_m, high_m - min(0.02, 0.10 * span_m))
            span = finish_m - start_m
            count = math.floor(span / normal_step_m + 1e-10)
            if count < 1:
                raise WalkFootprintError(
                    f"可用稳态距离 {span:.3f} m 不足一个请求步长 {normal_step_m:.3f} m。",
                    kind="requested_stride_exceeds_usable_span",
                    surface_id=surface.shape.name,
                    usable_span_m=float(span),
                    requested_step_length_m=float(normal_step_m),
                    shortfall_m=float(normal_step_m - span),
                )
            x_values_m = [start_m + index * normal_step_m for index in range(count + 1)]
            surface_plans.append({
                "segment_index": int(surface.segment.index),
                "surface_id": surface.shape.name,
                "usable_start_x_m": float(start_m),
                "usable_finish_x_m": float(finish_m),
                "usable_span_m": float(span),
                "requested_step_length_m": float(normal_step_m),
                "requested_cadence_spm": float(segment_targets[surface.segment.index]["cadence_spm"]
                                               if segment_targets is not None else config["cadence_spm"]),
                "planned_full_stride_count": int(count),
                "planned_full_stride_distance_m": float(count * normal_step_m),
                "unallocated_end_distance_m": float(span - count * normal_step_m),
                "placement_rule": "从稳态起点按请求步长等距布点；完整步数向下取整，剩余距离留给路线边界过渡",
            })
        if segment_targets is not None:
            if surface_lead is not None:
                raise WalkParameterError("自动入口换步与显式先行脚配置冲突")
            _extend_flat_before_stairs(candidates, surface, x_values_m[0], y_m,
                                       segment_targets, surface_plans, leg_length_m)
        candidates.extend((float(x_m), surface, rotations, y_m) for x_m in x_values_m)

    if surface_lead is not None:
        kind, lead_side = surface_lead
        first = next((i for i,c in enumerate(candidates) if c[1].segment.terrain==kind), None)
        if first is None or first < 2 or lead_side not in SIDES:
            raise WalkFootprintError("指定先行脚需要连续引入段和目标地形", kind="surface_lead")
        if first % 2 != SIDES.index(lead_side):
            entry = candidates[:first]
            if any(c[1] is not entry[0][1] for c in entry):
                raise WalkFootprintError("指定先行脚的引入段跨越多个支撑面", kind="surface_lead")
            approach = np.linspace(entry[0][0], entry[-1][0], len(entry)+1)
            candidates[:first] = [(float(x), *entry[0][1:]) for x in approach]

    def make_foothold(candidate, side):
        x_m, surface, rotations, lateral_m = candidate
        center_m = np.array([x_m, lateral_m[side], surface.shape.height_at(x_m)])
        return Foothold(surface, center_m, rotations[side])

    initial = tuple(make_foothold(candidates[0], side) for side in range(2))
    positions = list(initial)
    steps = []
    touchdown_s = _DWELL_S
    progress = candidates[1:] + [candidates[-1]]
    for index, candidate in enumerate(progress):
        side = (index + 1) % 2
        start, end = positions[side], make_foothold(candidate, side)
        other = positions[1 - side]
        advance_m = end.center_m[0] - other.center_m[0]
        if not limited and advance_m > 1.05 * leg_length_m:
            raise WalkFootprintError(
                f"场景与人体组合超出落脚跨距 · {end.surface.shape.name} 前的落脚间距为 {advance_m:.3f} m，"
                f"当前腿长允许本规划跨越至 {1.05 * leg_length_m:.3f} m。",
                kind="step_reach", segment_number=end.surface.segment.index + 1, surface_id=end.surface.shape.name,
                advance_m=float(advance_m), maximum_advance_m=float(1.05 * leg_length_m),
            )
        obstacle, peak_m = geometry.get_step_obstacles(start, end)
        height_change_m = abs(end.center_m[2] - start.center_m[2])
        final = index == len(progress) - 1
        speed_mps = config["speed_mps"]
        if segment_targets is not None:
            a = segment_targets[other.surface.segment.index]
            b = segment_targets[end.surface.segment.index]
            step_duration_s = .5 * (a["step_length_m"] / a["speed_mps"] + b["step_length_m"] / b["speed_mps"])
            speed_mps = 2 / (1 / a["speed_mps"] + 1 / b["speed_mps"])
        duration_s = np.clip(advance_m / speed_mps, 0.82 * step_duration_s, 1.45 * step_duration_s)
        if segment_targets is None and (obstacle or start.surface.is_tread or end.surface.is_tread):
            duration_s = max(duration_s, 1.16 * step_duration_s + 0.35 * height_change_m)
        if final:
            duration_s = max(duration_s, step_duration_s)
        support = _DOUBLE_SUPPORT_FRACTION
        if segment_targets is not None:
            support = b.get("individual", {}).get("double_support_of_next_step", support)
        liftoff_s = touchdown_s + support * duration_s
        touchdown_s += duration_s
        steps.append(CourseFootstep(side, float(liftoff_s), float(touchdown_s), start, end,
                                    obstacle, float(peak_m), final))
        positions[side] = end
    footstep_plan = {
        "mode": "preserve_requested_stride",
        "surface_count": len(geometry.surfaces),
        "terrain_start_x_m": float(geometry.surfaces[0].shape.start_x_m),
        "terrain_end_x_m": float(geometry.surfaces[-1].shape.end_x_m),
        "surface_plans": surface_plans,
    }
    return initial, steps, footstep_plan


class FlatFootCourseGait:
    """Keep the sole aligned to its current landing surface in stance."""

    method_id = "flat_foot"
    lift_end = 0.29
    lower_start = 0.73

    def __init__(self, config, geometry, initial, steps, site_offsets_m):
        self.config = config
        self.geometry = geometry
        self.initial = initial
        self.site_offsets_m = site_offsets_m
        self.steps = tuple([step for step in steps if step.side_index == side] for side in range(2))
        self.push_deg = {}
        self.strike_deg = {}
        for step in steps:
            self.push_deg[id(step)] = self.get_push_deg(step)
            self.strike_deg[id(step)] = self.get_strike_deg(step)

    def get_push_deg(self, step):
        return 0.0

    def get_strike_deg(self, step):
        return 0.0

    def _pose_on_support(self, side, hold, pitch_deg, anchor):
        local_m = self.site_offsets_m[side, FOOT_REFERENCES.index(anchor)]
        rotation = hold.rotation @ _rotation_y(pitch_deg)
        anchor_m = hold.center_m + hold.rotation @ local_m
        center_m = anchor_m - rotation @ local_m
        return FootPose(center_m, rotation, _measure_foot_pitch(rotation), anchor,
                        anchor_m, hold.surface.shape.name)

    def build_foot_trajectory(self, side, time_s):
        previous = None
        for following in self.steps[side]:
            if time_s < following.liftoff_s:
                return self.build_support_pose(side, time_s, previous, following)
            if time_s < following.touchdown_s:
                return self.build_swing_pose(side, time_s, following)
            previous = following
        return self.build_support_pose(side, time_s, previous, None)

    def build_support_pose(self, side, time_s, previous, following):
        hold = self.initial[side] if previous is None else previous.end
        return self._pose_on_support(side, hold, 0.0, "sole")

    def build_swing_pose(self, side, time_s, step):
        duration_s = step.touchdown_s - step.liftoff_s
        phase = (time_s - step.liftoff_s) / duration_s
        push_deg = self.push_deg[id(step)]
        strike_deg = self.strike_deg[id(step)]
        start = self._pose_on_support(side, step.start, push_deg, "forefoot" if push_deg else "sole")
        end = self._pose_on_support(side, step.end, strike_deg, "heel" if strike_deg else "sole")
        if step.step_over:
            center_m = self._build_step_over(phase, side, step, start, end)
        else:
            advance = _smooth_step(phase + 0.10 * math.sin(math.pi * phase))
            center_m = (1 - advance) * start.position_m + advance * end.position_m
            center_m[2] += _smooth_step(2 * min(phase, 1 - phase)) * self.config["swing_clearance_m"]
        rotation = self._build_swing_rotation(phase, side, step, push_deg, strike_deg)
        clearance_m = self.geometry.get_box_clearance(side, center_m, rotation)
        if np.isfinite(clearance_m) and clearance_m < 0:
            center_m[2] -= clearance_m
        return FootPose(center_m, rotation, _measure_foot_pitch(rotation), None, None)

    def build_swing_roll(self, phase, step, push_deg, strike_deg):
        blend = _smooth_step(phase)
        return (1 - blend) * push_deg + blend * strike_deg

    def _build_swing_rotation(self, phase, side, step, push_deg, strike_deg):
        blend = _smooth_step(phase)
        slope_deg = (1 - blend) * step.start.surface.pitch_deg + blend * step.end.surface.pitch_deg
        roll_deg = self.build_swing_roll(phase, step, push_deg, strike_deg)
        yaw_deg = (1 if side == 0 else -1) * self.config["toe_out_deg"]
        return _rotation_y(slope_deg) @ _rotation_z(yaw_deg) @ _rotation_y(roll_deg)

    def _build_step_over(self, phase, side, step, start, end):
        advance = _smooth_step((phase - self.lift_end) / (self.lower_start - self.lift_end))
        center_m = (1 - advance) * start.position_m + advance * end.position_m
        height_margin_m = max(
            0.0,
            -np.min((self.geometry.feet_corners_m[side] @ start.rotation.T)[:, 2]),
            -np.min((self.geometry.feet_corners_m[side] @ end.rotation.T)[:, 2]),
        )
        peak_m = max(start.position_m[2], end.position_m[2], step.peak_surface_m + height_margin_m)
        peak_m += self.config["swing_clearance_m"]
        if phase < self.lift_end:
            lift = _smooth_step(phase / self.lift_end)
            center_m[2] = (1 - lift) * start.position_m[2] + lift * peak_m
        elif phase > self.lower_start:
            land = _smooth_step((phase - self.lower_start) / (1 - self.lower_start))
            center_m[2] = (1 - land) * peak_m + land * end.position_m[2]
        else:
            center_m[2] = peak_m
        return center_m


def _measure_foot_pitch(rotation):
    return -math.degrees(math.atan2(rotation[2, 0], np.linalg.norm(rotation[:2, 0])))


def verify_stance_coverage(trajectory, contact_score):
    """Check landing events first, then whole-foot targets within that same stance.

    Surface coverage needs one verified stance per surface. Keep per-step misses
    visible even when another landing on the same surface passed.
    """
    report = trajectory.report
    times = trajectory.time_s
    pose_ok = (
        trajectory.foot_contact
        & (trajectory.foot_position_errors_m <= report["ik_position_tolerance_m"])
        & (trajectory.foot_rotation_errors_deg <= report["ik_rotation_tolerance_deg"])
        & (np.abs(trajectory.foot_geom_clearances_m) <= _PENETRATION_TOLERANCE_M)
    )
    names = trajectory.foot_surface_ids
    covered = {str(names[0, side]) for side in range(2) if pose_ok[0, side]}
    assignments = {a["planned_step_index"]: a for a in contact_score["assignments"]}
    events = contact_score["actual_events"]
    checks = []
    for index, step in enumerate(trajectory.footsteps):
        side = SIDES.index(step["side"])
        surface = step["surface_id"]
        match = assignments.get(index)
        event = events[match["event_index"]] if match is not None else None
        landed = bool(
            match and match["match"] and match["surface_match"] and match["heel_match"]
            and match["time_match"] and event["side"] == step["side"]
            and event["classification"] == "matched_stable_touchdown"
            and event["planned_step_index"] == index and event["target_surface"] == surface
        )
        first = None
        if landed:
            # Only the intersection of the measured contact and the planned stance
            # owns this foot target. A later re-contact cannot rescue this step.
            onset = max(step["touchdown_s"], event["time_s"])
            stop = next((s["liftoff_s"] for s in trajectory.footsteps[index+1:]
                         if s["side"] == step["side"]), times[-1])
            if event.get("leave_time_s") is not None:
                stop = min(stop, event["leave_time_s"])
            begin = int(np.searchsorted(times, onset))
            end = int(np.searchsorted(times, stop, side="right"))
            for frame in range(begin, end):
                if not trajectory.foot_contact[frame, side] or names[frame, side] != surface:
                    break
                if pose_ok[frame, side]:
                    first = float(times[frame])
                    covered.add(surface)
                    break
        checks.append({
            "step_index": index, "side": step["side"], "surface_id": surface,
            "landing_verified": landed, "support_verified": first is not None,
            "first_verified_time_s": first,
            "delay_from_actual_touchdown_s": None if first is None else first - event["time_s"],
        })

    surfaces = [s for segment in report["segment_reports"] for s in segment["surface_ids"]]
    missing = [s for s in surfaces if s not in covered]
    boundary_ok = bool(np.all(pose_ok[[0, -1]]))
    landings_ok = bool(contact_score["schedule_pass"] and all(c["landing_verified"] for c in checks))
    return {
        "rule": "matched_landing_then_whole_foot_pose_within_same_stance",
        "touchdown_only_route_covered": bool(report["route_covered"]),
        "boundary_support_verified": boundary_ok,
        "landings_verified": landings_ok,
        "route_covered": bool(surfaces and landings_ok and boundary_ok and not missing),
        "unverified_surface_ids": missing,
        "unverified_step_indices": [c["step_index"] for c in checks if not c["support_verified"]],
        "position_tolerance_m": report["ik_position_tolerance_m"],
        "rotation_tolerance_deg": report["ik_rotation_tolerance_deg"],
        "clearance_tolerance_m": _PENETRATION_TOLERANCE_M,
        "steps": checks,
    }


def apply_stance_coverage(trajectory, contact_score):
    """Refresh the staged solver's route, segment and step reports after event matching."""
    result = verify_stance_coverage(trajectory, contact_score)
    missing = result["unverified_surface_ids"]
    for step, check in zip(trajectory.footsteps, result["steps"], strict=True):
        step["support_verified_at_planned_touchdown"] = step["support_verified"]
        step.update(support_verified=check["support_verified"],
                    landing_verified=check["landing_verified"],
                    first_verified_time_s=check["first_verified_time_s"])
    for segment in trajectory.report["segment_reports"]:
        segment["verified_surface_count"] = sum(s not in missing for s in segment["surface_ids"])
    trajectory.report.update(route_covered=result["route_covered"],
                             unverified_surface_ids=missing, stance_coverage=result)
    return result


def _summarize_course(trajectory, geometry, refs, config, method_id):
    report = inspect_walk_trajectory(trajectory, refs)
    segment_by_name = {surface.shape.name: surface.segment.index for surface in geometry.surfaces}
    lookup = {surface.shape.name: surface for surface in geometry.surfaces}
    foot_segments = np.array([
        [segment_by_name.get(name, -1) for name in row] for row in trajectory.foot_surface_ids
    ])
    segment_indices = np.max(foot_segments, axis=1)
    position_tolerance_m = report["ik_position_tolerance_m"]
    rotation_tolerance_deg = report["ik_rotation_tolerance_deg"]
    over_position = trajectory.foot_position_errors_m > position_tolerance_m
    over_rotation = trajectory.foot_rotation_errors_deg > rotation_tolerance_deg
    failed_frames = np.any(over_position | over_rotation, axis=1)
    support_ok = (
        trajectory.foot_contact & ~(over_position | over_rotation)
        & (np.abs(trajectory.foot_geom_clearances_m) <= _PENETRATION_TOLERANCE_M)
    )
    touched = set()
    for side in range(2):
        if support_ok[0, side]:
            touched.add(trajectory.foot_surface_ids[0, side])
    events = []
    for event in trajectory.footsteps:
        surface = lookup[event["surface_id"]]
        index = np.searchsorted(trajectory.time_s, event["touchdown_s"])
        side = SIDES.index(event["side"])
        accepted = bool(support_ok[index, side])
        if accepted:
            touched.add(event["surface_id"])
        event.update(
            segment_index=surface.segment.index, terrain=surface.segment.terrain,
            surface_pitch_deg=surface.pitch_deg, support_verified=accepted,
            touchdown_position_error_m=float(trajectory.foot_position_errors_m[index, side]),
        )
        events.append(event)

    segment_reports = []
    for segment in geometry.layout:
        index = segment.index
        frames = segment_indices == index
        touchdowns = [event for event in events if event["segment_index"] == index]
        surface_ids = [surface.shape.name for surface in geometry.surfaces if surface.segment.index == index]
        min_clearance_m = _minimum_finite(trajectory.foot_geom_clearances_m[frames])
        in_swing = frames[:, None] & ~trajectory.foot_contact
        segment_reports.append({
            "segment_index": index,
            "terrain": segment.terrain,
            "surface_ids": surface_ids,
            "verified_surface_count": sum(surface_id in touched for surface_id in surface_ids),
            "touchdown_count": len(touchdowns),
            "frames": int(np.count_nonzero(frames)),
            "max_touchdown_error_m": max(
                (event["touchdown_position_error_m"] for event in touchdowns), default=None,
            ),
            "max_foot_position_error_m": float(np.max(trajectory.foot_position_errors_m[frames], initial=0)),
            "max_foot_rotation_error_deg": float(np.max(trajectory.foot_rotation_errors_deg[frames], initial=0)),
            "max_penetration_m": max(0.0, -(min_clearance_m or 0.0)),
            "min_swing_clearance_m": _minimum_finite(trajectory.foot_geom_clearances_m[in_swing]),
            "ik_failed_frames": int(np.count_nonzero(failed_frames & frames)),
        })
    missing_support = [surface.shape.name for surface in geometry.surfaces if surface.shape.name not in touched]
    report.update(
        method_id=method_id,
        config=config,
        planned_step_count=len(events),
        route_covered=bool(not missing_support and np.all(support_ok[[0, -1]])),
        kinematics_passed=bool(
            not np.any(failed_frames) and report["max_penetration_m"] <= _PENETRATION_TOLERANCE_M
        ),
        unverified_surface_ids=missing_support,
        penetration_tolerance_m=_PENETRATION_TOLERANCE_M,
        segment_reports=segment_reports,
        travel_speed_mps=report["distance_m"] / max(trajectory.time_s[-1] - 2 * _DWELL_S, 1e-9),
    )
    return replace(trajectory, footsteps=events, report=report, segment_indices=segment_indices)


@dataclass(frozen=True)
class CourseWalkProblem:
    pose: mujoco.MjData
    refs: GaitModelReferences
    geometry: CourseGeometry
    initial: tuple[Foothold, Foothold]
    steps: list[CourseFootstep]
    time_s: np.ndarray
    parameters: dict
    foot_offsets_m: np.ndarray
    ankle_offsets_m: np.ndarray
    pelvis_standing_m: np.ndarray
    standing_offset_m: np.ndarray
    hip_offsets_m: np.ndarray
    leg_length_m: np.ndarray
    limits_rad: np.ndarray
    root_qpos: int
    initial_qpos: np.ndarray
    heel_offsets_m: np.ndarray | None = None
    segment_targets: tuple[dict, ...] | None = None
    step_targets: tuple[dict,...] = ()
    footstep_plan: dict | None = None


def prepare_course_walk(model, data, terrain_config, parameters, *, surface_lead=None,
                        segment_targets=None) -> CourseWalkProblem:
    """Build the course, footstep plan and pose grid."""
    if segment_targets:
        from .segment_motion import check_segment_plan_size
        check_segment_plan_size(segment_targets, POSE_RATE_HZ, model.opt.timestep)
    pose = mujoco.MjData(model)
    pose.qpos[:] = data.qpos
    mujoco.mj_forward(model, pose)
    refs = get_gait_model_references(model)
    foot_offsets_m, corners_m, ankle_offsets_m = _get_foot_geometry(model, pose, refs)
    geometry = CourseGeometry(terrain_config, corners_m, allow_tread_overhang=False,
                              foot_length_m=2. * model.geom_size[refs.foot_geoms[0], 0])

    pelvis_standing_m = pose.site_xpos[refs.pelvis].copy()
    soles_standing_m = pose.site_xpos[refs.feet[:, 0]].copy()
    standing_offset_m = pelvis_standing_m - soles_standing_m.mean(axis=0)
    hip_positions_m = np.array([pose.joint(f"{side}_hip_flexion").xanchor for side in SIDES])
    knee_positions_m = np.array([pose.joint(f"{side}_knee_flexion").xanchor for side in SIDES])
    ankle_positions_m = np.array([pose.site(f"{side}_ankle_ref").xpos for side in SIDES])
    leg_length_m = np.column_stack((
        np.linalg.norm(hip_positions_m - knee_positions_m, axis=1),
        np.linalg.norm(knee_positions_m - ankle_positions_m, axis=1),
    ))
    limits_rad = np.array([
        [model.joint(f"{side}_{joint}").range.copy()
         for joint in ("hip_flexion", "knee_flexion", "ankle_dorsiflexion")]
        for side in SIDES
    ])
    limits_rad += np.deg2rad([2.0, -2.0])
    initial, steps, footstep_plan = plan_course_footsteps(geometry, parameters, soles_standing_m,
                                         min(np.sum(leg_length_m, axis=1)), surface_lead=surface_lead,
                                         segment_targets=segment_targets)
    time_s = _sample_times(steps[-1].touchdown_s + _DWELL_S, POSE_RATE_HZ, steps)
    initial_qpos = pose.qpos.copy()
    initial_qpos.setflags(write=False)
    return CourseWalkProblem(
        pose=pose, refs=refs, geometry=geometry, initial=initial, steps=steps, time_s=time_s,
        parameters=parameters, foot_offsets_m=foot_offsets_m, ankle_offsets_m=ankle_offsets_m,
        segment_targets=None if segment_targets is None else tuple(segment_targets),
        pelvis_standing_m=pelvis_standing_m, standing_offset_m=standing_offset_m,
        hip_offsets_m=hip_positions_m - pelvis_standing_m, leg_length_m=leg_length_m,
        limits_rad=limits_rad, root_qpos=int(model.joint("pelvis_root").qposadr[0]), initial_qpos=initial_qpos,
        footstep_plan=footstep_plan,
    )


def place_contact_on_surface(gait, side, hold, pitch_deg, *, reserve_riser_margin=False):
    """Place the lowest shoe corner on the intended plane and clear neighboring risers."""
    surface = hold.surface
    min_x_m, max_x_m = -np.inf, np.inf
    if reserve_riser_margin:
        surfaces = gait.geometry.surfaces
        index = gait.geometry.surface_indices[surface.shape.name]
        if index and surfaces[index - 1].shape.end_z_m > surface.shape.start_z_m + 1e-8:
            min_x_m = surface.shape.start_x_m + _SUPPORT_MARGIN_M
        if index + 1 < len(surfaces) and surfaces[index + 1].shape.start_z_m > surface.shape.end_z_m + 1e-8:
            max_x_m = surface.shape.end_x_m - _SUPPORT_MARGIN_M
    for gain in (1., .75, .5, .25, 0.):
        pitch = pitch_deg * gain
        anchor = ("forefoot" if pitch > 0 else "heel") if abs(pitch) > 1e-7 else "sole"
        target = gait._pose_on_support(side, hold, pitch, anchor)
        corners = gait.geometry.feet_corners_m[side] @ target.rotation.T + target.position_m
        gap = np.min(corners[:, 2] - surface.slope * corners[:, 0] - surface.offset_z_m)
        shift = np.array([0.0, 0.0, -gap - 0.00012])
        position = target.position_m + shift
        check = gait.geometry.get_box_clearance(side, position, target.rotation)
        clear_of_risers = not reserve_riser_margin or (min_x_m <= corners[:, 0].min()
                                                       and corners[:, 0].max() <= max_x_m)
        if np.isfinite(check) and check >= -.000121 and clear_of_risers:
            return replace(target, position_m=position, anchor_position_m=target.anchor_position_m + shift)
    return replace(target, position_m=position, anchor_position_m=target.anchor_position_m + shift)
