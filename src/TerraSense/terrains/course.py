"""Assemble and measure a straight MuJoCo course with per-segment materials."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco

from TerraSense.paths import configure_native_logging
import numpy as np

from TerraSense.terrains.scene import (
    add_beveled_stair_geoms, add_material_assets, add_stair_seam_material,
    create_scene_root, TerrainGeom,
)
from TerraSense.terrains.config import TERRAIN_CODE_TO_KIND

if TYPE_CHECKING:
    from TerraSense.terrains.config import TerrainPreviewConfig


@dataclass(frozen=True)
class CourseSurface:
    name: str
    start_x_m: float
    end_x_m: float
    start_z_m: float
    end_z_m: float
    bottom_z_m: float

    def height_at(self, x_m: float) -> float:
        ratio = (x_m - self.start_x_m) / (self.end_x_m - self.start_x_m)
        return self.start_z_m + ratio * (self.end_z_m - self.start_z_m)


@dataclass(frozen=True)
class CourseSegment:
    index: int
    terrain: str
    terrain_code: str
    material_id: str
    width_m: float
    start_x_m: float
    end_x_m: float
    start_z_m: float
    end_z_m: float
    surfaces: tuple[CourseSurface, ...]


def build_course_layout(config: TerrainPreviewConfig) -> list[CourseSegment]:
    """Place successive surfaces so attachment elevations follow the route."""
    cursor_x_m, _, cursor_z_m = config.values["origin_m"]
    layout = []
    for index, values in enumerate(config.values["segments"]):
        terrain_code = values["terrain"]
        terrain = TERRAIN_CODE_TO_KIND[terrain_code]
        params = values["params"]
        start_x_m = cursor_x_m + values.get("gap_m", 0.0)
        start_z_m = cursor_z_m
        cursor_x_m = start_x_m
        surfaces = []

        def add_surface(label: str, length_m: float, z0_m: float, z1_m: float, bottom_m: float) -> None:
            nonlocal cursor_x_m
            if length_m <= 0:
                return
            end_x_m = cursor_x_m + length_m
            surfaces.append(CourseSurface(f"segment_{index}_{label}", cursor_x_m, end_x_m, z0_m, z1_m, bottom_m))
            cursor_x_m = end_x_m

        if terrain == "flat":
            add_surface("flat", params["length_m"], start_z_m, start_z_m, start_z_m - params["height_m"])
        else:
            landing_m = params.get("landing_length_m", 0.0)
            direction = -1 if terrain.endswith("_down") else 1
            if terrain.startswith("slope_"):
                angle_rad = math.radians(params["angle_deg"])
                cursor_z_m = start_z_m + direction * params["length_m"] * math.tan(angle_rad)
            else:
                cursor_z_m = start_z_m + direction * params["step_count"] * params["step_height_m"]

            bottom_z_m = min(start_z_m, cursor_z_m) - 0.15
            add_surface("landing_start", landing_m, start_z_m, start_z_m, bottom_z_m)
            if terrain.startswith("slope_"):
                add_surface("slope", params["length_m"], start_z_m, cursor_z_m, bottom_z_m)
            else:
                # The exit landing supplies the last downward riser.
                first_riser = 0 if direction < 0 and landing_m else 1
                for step_index in range(params["step_count"]):
                    rise_m = direction * (step_index + first_riser) * params["step_height_m"]
                    z_m = start_z_m + rise_m
                    add_surface(f"step_{step_index + 1}", params["tread_depth_m"], z_m, z_m, bottom_z_m)
            add_surface("landing_end", landing_m, cursor_z_m, cursor_z_m, bottom_z_m)

        layout.append(CourseSegment(
            index, terrain, terrain_code, values["material_id"], params["width_m"],
            start_x_m, cursor_x_m, start_z_m, cursor_z_m, tuple(surfaces),
        ))
    return layout


_MESH_FACES = (
    "0 2 1 0 3 2 4 5 6 4 6 7 "
    "0 1 5 0 5 4 1 2 6 1 6 5 "
    "2 3 7 2 7 6 3 0 4 3 4 7"
)
_MESH_TEXCOORD = "0 0 1 0 1 1 0 1 0 0 1 0 1 1 0 1"


def _add_boundary_prism(
    asset: ET.Element,
    world: ET.Element,
    *,
    name: str,
    surface: CourseSurface,
    center_y_m: float,
    depth_m: float,
    lower_offset_m: float,
    height_m: float,
    material_name: str,
    texture_repeat: tuple[float, float],
) -> None:
    """Add a textured, collidable side panel that follows a surface profile."""
    half_length_m = (surface.end_x_m - surface.start_x_m) / 2.0
    center_x_m = surface.start_x_m + half_length_m
    start_z_m = surface.start_z_m + lower_offset_m
    end_z_m = surface.end_z_m + lower_offset_m
    if math.isclose(start_z_m, end_z_m, abs_tol=1e-12):
        center_z_m = start_z_m + height_m / 2.0
        ET.SubElement(
            world, "geom", name=name, type="box", material=material_name,
            pos=f"{center_x_m} {center_y_m} {center_z_m}",
            size=f"{half_length_m} {depth_m / 2.0} {height_m / 2.0}",
            group="0", contype="1", conaffinity="1", friction="0.9 0.005 0.0001",
        )
        return

    base_z_m = min(start_z_m, end_z_m)
    start_local_z_m = start_z_m - base_z_m
    end_local_z_m = end_z_m - base_z_m
    vertices = (
        f"{-half_length_m} {-depth_m / 2} {start_local_z_m} "
        f"{half_length_m} {-depth_m / 2} {end_local_z_m} "
        f"{half_length_m} {depth_m / 2} {end_local_z_m} "
        f"{-half_length_m} {depth_m / 2} {start_local_z_m} "
        f"{-half_length_m} {-depth_m / 2} {start_local_z_m + height_m} "
        f"{half_length_m} {-depth_m / 2} {end_local_z_m + height_m} "
        f"{half_length_m} {depth_m / 2} {end_local_z_m + height_m} "
        f"{-half_length_m} {depth_m / 2} {start_local_z_m + height_m}"
    )
    repeat_u, repeat_v = texture_repeat
    repeat_x = (surface.end_x_m - surface.start_x_m) * repeat_u
    repeat_z = height_m * repeat_v
    texcoord = (
        f"0 0 {repeat_x} 0 {repeat_x} 0 0 0 "
        f"0 {repeat_z} {repeat_x} {repeat_z} {repeat_x} {repeat_z} 0 {repeat_z}"
    )
    mesh_name = f"{name}_mesh"
    ET.SubElement(asset, "mesh", name=mesh_name, vertex=vertices, face=_MESH_FACES, texcoord=texcoord)
    ET.SubElement(
        world, "geom", name=name, type="mesh", mesh=mesh_name, material=material_name,
        pos=f"{center_x_m} {center_y_m} {base_z_m}",
        group="0", contype="1", conaffinity="1", friction="0.9 0.005 0.0001",
    )


def motion_terrain(config: TerrainPreviewConfig) -> TerrainPreviewConfig:
    """Construct only the surfaces used for foot placement and contact."""
    from dataclasses import replace
    segments = [{key: value for key, value in row.items() if key != "boundaries"} | {"material_id": "neutral"}
                for row in config.values["segments"]]
    return replace(config, values=config.values | {"segments": segments, "motion_only": True,
                                                    "environment_ground": {"enabled": False}})


def terminal_segment_id(segments: list[dict]) -> int:
    return max((row["segment_id"] for row in segments), default=-1) + 1


def observed_segment(name: str | None, segments: list[dict]) -> tuple[str, int]:
    if name is None:
        return "NONE", -1
    if name == "environment_ground":
        return "ENV", -1
    if name == "route_end_ground":
        return "LG", terminal_segment_id(segments)
    if name.startswith(("segment_", "boundary_")):
        row = segments[int(name.split("_", 2)[1])]
        return row["terrain"], row["segment_id"]
    return "OTHER", -1


def build_course_scene_xml(config: TerrainPreviewConfig) -> tuple[str, dict[str, bytes]]:
    root, asset, world = create_scene_root(config.values.get("lighting"))
    root.set("model", "terrasense_terrain_course")
    assets: dict[str, bytes] = {}
    material_names: dict[str, str] = {}
    _, y_m, _ = config.values["origin_m"]
    layout = build_course_layout(config)
    seam_material_name = "course_stair_seam"
    if any(segment.terrain.startswith("stairs_") for segment in layout):
        add_stair_seam_material(asset, seam_material_name)
    def ensure_material(material_id: str) -> str:
        if material_id not in material_names:
            suffix = len(material_names)
            name = f"course_material_{suffix}"
            add_material_assets(
                asset, assets, config.materials[material_id], name, f"course_texture_{suffix}",
            )
            material_names[material_id] = name
        return material_names[material_id]

    for segment in layout:
        segment_material_name = ensure_material(segment.material_id)
        half_w_m = segment.width_m / 2
        for surface in segment.surfaces:
            half_l_m = (surface.end_x_m - surface.start_x_m) / 2
            x_m = surface.start_x_m + half_l_m
            if surface.start_z_m == surface.end_z_m:
                half_h_m = (surface.start_z_m - surface.bottom_z_m) / 2
                if segment.terrain.startswith("stairs_"):
                    is_stair_step = surface.name.startswith(f"segment_{segment.index}_step_")
                    add_beveled_stair_geoms(
                        asset, world,
                        TerrainGeom(surface.name, (x_m, y_m, surface.start_z_m - half_h_m),
                                    (half_l_m, half_w_m, half_h_m)),
                        segment_material_name,
                        config.materials[segment.material_id].texture_repeat,
                        seam_face=("x_plus" if segment.terrain.endswith("_down") else "x_minus")
                        if is_stair_step else None,
                        seam_material_name=seam_material_name if is_stair_step else None,
                    )
                    continue
                shape = {
                    "type": "box", "pos": f"{x_m} {y_m} {surface.start_z_m - half_h_m}",
                    "size": f"{half_l_m} {half_w_m} {half_h_m}",
                }
            else:
                # Vertical end faces keep the ramp within its X interval.
                z0_m = surface.start_z_m - surface.bottom_z_m
                z1_m = surface.end_z_m - surface.bottom_z_m
                vertices = (
                    f"{-half_l_m} {-half_w_m} 0 {half_l_m} {-half_w_m} 0 "
                    f"{half_l_m} {half_w_m} 0 {-half_l_m} {half_w_m} 0 "
                    f"{-half_l_m} {-half_w_m} {z0_m} {half_l_m} {-half_w_m} {z1_m} "
                    f"{half_l_m} {half_w_m} {z1_m} {-half_l_m} {half_w_m} {z0_m}"
                )
                ET.SubElement(asset, "mesh", name=surface.name, vertex=vertices, face=_MESH_FACES, texcoord=_MESH_TEXCOORD)
                shape = {"type": "mesh", "pos": f"{x_m} {y_m} {surface.bottom_z_m}", "mesh": surface.name}
            ET.SubElement(world, "geom", name=surface.name, material=segment_material_name,
                          group="0", contype="1", conaffinity="1", friction="0.9 0.005 0.0001", **shape)

        segment_values = config.values["segments"][segment.index]
        for side, sign in (("left", 1.0), ("right", -1.0)):
            boundary = segment_values.get("boundaries", {}).get(side)
            if boundary is None:
                continue
            boundary_type = boundary["type"]
            material_id = boundary["material_id"]
            boundary_material_name = ensure_material(material_id)
            params = boundary["params"]
            if boundary_type == "wall":
                center_y_m = y_m + sign * (half_w_m + params["thickness_m"] / 2.0)
                for surface in segment.surfaces:
                    _add_boundary_prism(
                        asset, world,
                        name=f"boundary_{segment.index}_{side}_{surface.name}_wall",
                        surface=surface, center_y_m=center_y_m,
                        depth_m=params["thickness_m"], lower_offset_m=0.0,
                        height_m=params["height_m"], material_name=boundary_material_name,
                        texture_repeat=config.materials[material_id].texture_repeat,
                    )
                continue

            height_m = params["height_m"]
            post_spacing_m = params["post_spacing_m"]
            post_width_m = params["post_width_m"]
            rail_width_m = params["rail_width_m"]
            post_center_y_m = y_m + sign * (half_w_m + post_width_m / 2.0)
            rail_center_y_m = y_m + sign * (half_w_m + rail_width_m / 2.0)
            route_length_m = segment.end_x_m - segment.start_x_m
            post_interval_count = max(1, math.ceil(route_length_m / post_spacing_m))
            post_x_values = [
                segment.start_x_m + route_length_m * index / post_interval_count
                for index in range(post_interval_count + 1)
            ]

            def surface_at(x_m: float) -> CourseSurface:
                for surface in segment.surfaces:
                    if surface.start_x_m <= x_m < surface.end_x_m:
                        return surface
                return segment.surfaces[-1]

            for post_index, post_x_m in enumerate(post_x_values):
                surface = surface_at(post_x_m)
                floor_z_m = surface.height_at(min(post_x_m, surface.end_x_m))
                ET.SubElement(
                    world, "geom", name=f"boundary_{segment.index}_{side}_post_{post_index}",
                    type="box", material=boundary_material_name,
                    pos=f"{post_x_m} {post_center_y_m} {floor_z_m + height_m / 2.0}",
                    size=f"{post_width_m / 2.0} {post_width_m / 2.0} {height_m / 2.0}",
                    group="0", contype="1", conaffinity="1", friction="0.9 0.005 0.0001",
                )
            for surface_index, surface in enumerate(segment.surfaces):
                for rail_index in range(1, params["rail_count"] + 1):
                    center_height_m = height_m * rail_index / (params["rail_count"] + 1)
                    _add_boundary_prism(
                        asset, world,
                        name=f"boundary_{segment.index}_{side}_rail_{surface_index}_{rail_index}",
                        surface=surface, center_y_m=rail_center_y_m,
                        depth_m=rail_width_m, lower_offset_m=center_height_m - rail_width_m / 2.0,
                        height_m=rail_width_m, material_name=boundary_material_name,
                        texture_repeat=config.materials[material_id].texture_repeat,
                    )
    ground = config.values.get("environment_ground", {})
    bottom_m = min((surface.bottom_z_m for segment in layout for surface in segment.surfaces),
                   default=float(config.values["origin_m"][2]))
    observation = {"group": "4", "contype": "0", "conaffinity": "0"}
    if layout and not config.values.get("motion_only"):
        last = layout[-1]
        ET.SubElement(world, "geom", name="route_end_ground", type="box",
                      pos=f"{last.end_x_m + 1.5} {y_m} {last.end_z_m - 0.075}",
                      size=f"1.5 {last.width_m / 2} 0.075", material=ensure_material(last.material_id),
                      **observation)
        bottom_m = min(bottom_m, last.end_z_m - 0.15)
    if ground.get("enabled"):
        ET.SubElement(world, "geom", name="environment_ground", type="plane",
                      pos=f"0 0 {bottom_m - ground['clearance_m']}", size="0 0 0.1",
                      material=ensure_material(ground["material_id"]), **observation)
    return ET.tostring(root, encoding="unicode"), assets


def build_course_model(config: TerrainPreviewConfig) -> tuple[mujoco.MjModel, mujoco.MjData]:
    configure_native_logging()
    xml, assets = build_course_scene_xml(config)
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _check_course_contacts(
    config: TerrainPreviewConfig, probes: list[tuple[CourseSurface, float, float]], radius_m: float,
) -> bool:
    xml, assets = build_course_scene_xml(config)
    root = ET.fromstring(xml)
    body = ET.SubElement(root.find("worldbody"), "body", name="contact_probe")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "geom", name="contact_probe", type="sphere", size=str(radius_m), mass="1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
    data = mujoco.MjData(model)
    probe_id = model.geom("contact_probe").id
    _, y_m, _ = config.values["origin_m"]
    for surface, x_m, measured_z_m in probes:
        surface_id = model.geom(surface.name).id
        data.qpos[:3] = (x_m, y_m, measured_z_m + radius_m / 2)
        mujoco.mj_forward(model, data)
        if not any({int(contact.geom1), int(contact.geom2)} == {probe_id, surface_id} for contact in data.contact):
            return False
    return True


def check_course_geometry(config: TerrainPreviewConfig, model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Measure seam, width and attachment behavior on the compiled model."""
    from TerraSense.terrains.collision import sample_surface_height

    layout = build_course_layout(config)
    surfaces = [surface for segment in layout for surface in segment.surfaces]
    ceiling_m = max((max(surface.start_z_m, surface.end_z_m) for surface in surfaces),
                    default=config.values["origin_m"][2]) + max(1.0, model.stat.extent)
    first_x_m, y_m, _ = config.values["origin_m"]
    measurements = []
    probes = []

    def record(field: str, expected: float | bool, measured: float | bool | None, unit: str = "") -> None:
        if isinstance(expected, bool):
            passed = measured == expected
        else:
            passed = measured is not None and math.isclose(expected, measured, rel_tol=1e-7, abs_tol=2e-5)
        measurements.append(dict(field=field, expected=expected, measured=measured, unit=unit, passed=passed))

    def sample(x_m: float, side_y_m: float = y_m) -> tuple[float | None, str | None]:
        height_m, geom_id = sample_surface_height(model, data, x_m, side_y_m, ceiling_m)
        return height_m, model.geom(geom_id).name if geom_id >= 0 else None

    previous_end_x_m = first_x_m
    boundary_geom_ids = []
    for segment in layout:
        prefix = f"segment_{segment.index}"
        gap_m = segment.start_x_m - previous_end_x_m
        if gap_m > 0:
            _, hit = sample(previous_end_x_m + gap_m / 2)
            record(f"{prefix}_gap_clear", True, hit is None)
        previous_end_x_m = segment.end_x_m

        for surface in segment.surfaces:
            span_m = surface.end_x_m - surface.start_x_m
            probes_on_surface = True
            for phase, ratio in (("start", 0.01), ("mid", 0.5), ("end", 0.99)):
                x_m = surface.start_x_m + span_m * ratio
                height_m, hit = sample(x_m)
                record(f"{surface.name}_{phase}_height_m", surface.height_at(x_m), height_m, "m")
                probes_on_surface &= hit == surface.name
                if phase == "mid" and height_m is not None:
                    probes.append((surface, x_m, height_m))
            record(f"{surface.name}_ray_target", True, probes_on_surface)

        first_surface = segment.surfaces[0]
        mid_x_m = (first_surface.start_x_m + first_surface.end_x_m) / 2
        for side, sign in (("left", 1), ("right", -1)):
            _, inner = sample(mid_x_m, y_m + sign * segment.width_m * 0.499)
            boundary = config.values["segments"][segment.index].get("boundaries", {}).get(side)
            if boundary is None:
                outer_offset_m = segment.width_m * 0.501
            elif boundary["type"] == "wall":
                outer_offset_m = segment.width_m / 2 + boundary["params"]["thickness_m"] + 0.01
            else:
                outer_offset_m = segment.width_m / 2 + max(
                    boundary["params"]["post_width_m"], boundary["params"]["rail_width_m"],
                ) + 0.01
            _, outer = sample(mid_x_m, y_m + sign * outer_offset_m)
            record(f"{prefix}_{side}_width_edge", True, inner == first_surface.name and outer is None)

            if boundary is not None:
                boundary_prefix = f"boundary_{segment.index}_{side}_"
                side_geom_ids = [
                    geom_id for geom_id in range(model.ngeom)
                    if (model.geom(geom_id).name or "").startswith(boundary_prefix)
                ]
                boundary_geom_ids.extend(side_geom_ids)
                record(f"{prefix}_{side}_boundary_geometry", True, bool(side_geom_ids))
                collision_enabled = bool(side_geom_ids) and all(
                    model.geom_contype[geom_id] & 1 and model.geom_conaffinity[geom_id] & 1
                    for geom_id in side_geom_ids
                )
                record(f"{prefix}_{side}_boundary_collision", True, collision_enabled)

                params = boundary["params"]
                surface = segment.surfaces[len(segment.surfaces) // 2]
                probe_x_m = (surface.start_x_m + surface.end_x_m) / 2
                height_m = (params["height_m"] / (params["rail_count"] + 1)
                            if boundary["type"] == "fence" else params["height_m"] / 2)
                point = np.asarray((probe_x_m, y_m + sign * segment.width_m * 0.49,
                                    surface.height_at(probe_x_m) + height_m))
                direction = np.asarray((0.0, sign, 0.0))
                hit_geom = np.asarray([-1], dtype=np.int32)
                distance_m = mujoco.mj_ray(model, data, point, direction, None, 1, -1, hit_geom)
                hit_name = model.geom(int(hit_geom[0])).name if distance_m >= 0 and hit_geom[0] >= 0 else ""
                record(f"{prefix}_{side}_tof_ray", True, hit_name.startswith(boundary_prefix))
        if segment.terrain == "flat":
            geo_id = model.geom(first_surface.name).id
            params = config.values["segments"][segment.index]["params"]
            record(f"{prefix}_thickness_m", params["height_m"], float(model.geom_size[geo_id, 2] * 2), "m")

    if surfaces:
        collision_ids = [model.geom(surface.name).id for surface in surfaces] + boundary_geom_ids
        collision_enabled = bool(
            all(model.geom_contype[geom_id] & 1 and model.geom_conaffinity[geom_id] & 1
                for geom_id in collision_ids)
        )
        record("collision_enabled", True, collision_enabled)
        radius_m = min(0.02, min(segment.width_m for segment in layout) * 0.05,
                       min(surface.end_x_m - surface.start_x_m for surface in surfaces) * 0.1)
        passed = len(probes) == len(surfaces) and _check_course_contacts(config, probes, radius_m)
        record("probe_contact", True, passed)

    material_ids = {segment.material_id for segment in layout}
    return {
        "terrain": "course",
        "material_id": "mixed" if len(material_ids) > 1 else next(iter(material_ids), None),
        "measurements": measurements,
        "passed": all(row["passed"] for row in measurements),
        "segments": [{
            "index": segment.index, "segment_id": config.values["segments"][segment.index]["segment_id"],
            "terrain": segment.terrain_code, "material_id": segment.material_id,
            "start_x_m": segment.start_x_m, "end_x_m": segment.end_x_m,
            "start_z_m": segment.start_z_m, "end_z_m": segment.end_z_m,
            "boundaries": config.values["segments"][segment.index].get(
                "boundaries", {"left": None, "right": None},
            ),
        } for segment in layout],
    }
