"""Build a MuJoCo terrain whose visible geoms are its collision geoms."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from TerraSense.terrains.config import MaterialSpec


@dataclass(frozen=True)
class TerrainGeom:
    name: str
    position_m: tuple[float, float, float]
    half_size_m: tuple[float, float, float]
    rotation_y_deg: float = 0.0


def _format_vector(values: tuple[float, ...]) -> str:
    return " ".join(map(str, values))


def _light_direction(direction_deg: tuple[float, float] | list[float]) -> tuple[float, float, float]:
    azimuth_rad, elevation_rad = (math.radians(value) for value in direction_deg)
    horizontal = math.cos(elevation_rad)
    return (
        horizontal * math.cos(azimuth_rad),
        horizontal * math.sin(azimuth_rad),
        math.sin(elevation_rad),
    )


def _scaled_light_color(color_rgb: list[float], intensity: float) -> tuple[float, float, float]:
    return tuple(channel * intensity for channel in color_rgb)


def _cross_product(first: tuple[float, float, float], second: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    )


def _unit_vector(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector)


def _light_plane_axes(direction: tuple[float, float, float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    reference = (0.0, 0.0, 1.0)
    cross = _cross_product(direction, reference)
    if sum(value * value for value in cross) < 1e-12:
        cross = _cross_product(direction, (0.0, 1.0, 0.0))
    axis_u = _unit_vector(cross)
    axis_v = _unit_vector(_cross_product(direction, axis_u))
    return axis_u, axis_v


def _add_point_emitter(
    world: ET.Element,
    name: str,
    position_m: tuple[float, float, float],
    direction: tuple[float, float, float],
    light: dict,
    intensity: float,
) -> None:
    cutoff_deg = light["cutoff_deg"] if light["spot_enabled"] else 180.0
    diffuse = _scaled_light_color(light["color_rgb"], intensity)
    specular = _scaled_light_color(light["color_rgb"], intensity * 0.05)
    ET.SubElement(
        world, "light", name=name, type="spot", castshadow="false",
        pos=_format_vector(position_m), dir=_format_vector(direction),
        cutoff=str(cutoff_deg), exponent="2", ambient="0 0 0",
        diffuse=_format_vector(diffuse), specular=_format_vector(specular),
    )


def _add_configured_lights(world: ET.Element, lighting: dict) -> None:
    point = lighting["point"]
    if point["enabled"]:
        _add_point_emitter(
            world, "configured_point", tuple(point["position_m"]),
            _light_direction(point["direction_deg"]), point, point["intensity"],
        )

    natural = lighting["natural"]
    if natural["enabled"]:
        ET.SubElement(
            world, "light", name="configured_natural", type="directional", castshadow="false",
            pos="0 0 0", dir=_format_vector(_light_direction(natural["direction_deg"])),
            ambient="0 0 0",
            diffuse=_format_vector(_scaled_light_color(natural["color_rgb"], natural["intensity"])),
            specular=_format_vector(_scaled_light_color(natural["color_rgb"], natural["intensity"] * 0.05)),
        )

    area = lighting["area"]
    if area["enabled"]:
        direction = _light_direction(area["direction_deg"])
        axis_u, axis_v = _light_plane_axes(direction)
        half_width_m, half_height_m = (value / 2.0 for value in area["size_m"])
        center = area["position_m"]
        # Four equally weighted point emitters approximate a rectangular area source.
        for index, (sign_u, sign_v) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)), start=1):
            position_m = tuple(
                center[axis]
                + sign_u * half_width_m * axis_u[axis]
                + sign_v * half_height_m * axis_v[axis]
                for axis in range(3)
            )
            _add_point_emitter(
                world, f"configured_area_{index}", position_m, direction,
                area, area["intensity"] / 4.0,
            )


def create_scene_root(lighting: dict | None = None) -> tuple[ET.Element, ET.Element, ET.Element]:
    """Create a scene with the standard terrain lighting and framebuffer."""
    root = ET.Element("mujoco", model="terrasense_terrain")
    ET.SubElement(root, "compiler", angle="degree")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1600", offheight="1200")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(
        visual, "headlight", ambient="0.27 0.3 0.34", diffuse="0.37 0.39 0.4", specular="0 0 0"
    )
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", type="skybox", builtin="gradient",
        rgb1="0.08 0.12 0.17", rgb2="0.025 0.045 0.075", width="128", height="128",
    )
    world = ET.SubElement(root, "worldbody")
    if lighting is None:
        ET.SubElement(
            world, "light", name="terrain_key", type="directional", castshadow="false",
            pos="-2 -5 6", dir="0.4 0.65 -1", diffuse="0.48 0.48 0.46", specular="0.09 0.09 0.1",
        )
    else:
        _add_configured_lights(world, lighting)
    return root, asset, world


def add_material_assets(
    asset: ET.Element,
    assets: dict[str, bytes],
    material: MaterialSpec,
    name: str,
    texture_name: str,
) -> None:
    """Add a material and, when supplied, its locally stored texture."""
    appearance = ET.SubElement(
        asset, "material", name=name, rgba=_format_vector(material.rgba),
        specular="0.12", shininess="0.35",
    )
    if material.texture_file is not None:
        filename = f"{texture_name}.png"
        try:
            assets[filename] = material.texture_file.read_bytes()
        except OSError as error:
            raise ValueError(f"纹理文件读取失败 {material.texture_file}") from error
        ET.SubElement(asset, "texture", name=texture_name, type="2d", file=filename)
    elif material.texture_builtin is not None:
        ET.SubElement(
            asset, "texture", name=texture_name, type="2d", builtin=material.texture_builtin,
            rgb1="0.52 0.62 0.69", rgb2="0.72 0.81 0.86", width="128", height="128",
        )
    if material.texture_file is not None or material.texture_builtin is not None:
        appearance.set("texture", texture_name)
        appearance.set("texrepeat", _format_vector(material.texture_repeat))
        appearance.set("texuniform", str(material.texture_uniform).lower())


def add_stair_seam_material(asset: ET.Element, name: str) -> None:
    """Add a dark RGB-only joint material used on coplanar stair riser detail."""
    ET.SubElement(
        asset, "material", name=name, rgba="0.105 0.12 0.125 1",
        specular="0", shininess="0.1",
    )


def add_beveled_stair_geoms(
    asset: ET.Element,
    world: ET.Element,
    geom: TerrainGeom,
    material_name: str,
    texture_repeat: tuple[float, float],
    bevel_m: float = 0.003,
    seam_face: str | None = None,
    seam_material_name: str | None = None,
    seam_width_m: float = 0.008,
) -> None:
    """Add an exact box collider and a beveled, textured display mesh with a coplanar riser band."""
    half_length_m, half_width_m, half_height_m = geom.half_size_m
    bevel_m = min(bevel_m, half_length_m * 0.2, half_height_m * 0.2)
    bottom_z_m, top_z_m = -half_height_m, half_height_m
    x0, x1 = -half_length_m, half_length_m
    y0, y1 = -half_width_m, half_width_m
    top_x0, top_x1 = x0 + bevel_m, x1 - bevel_m
    vertices: list[tuple[float, float, float]] = []
    texcoords: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int]] = []
    seam_box: tuple[str, float, float] | None = None
    repeat_u, repeat_v = texture_repeat

    def append_face(points, uv_points) -> None:
        base = len(vertices)
        vertices.extend(points)
        texcoords.extend(uv_points)
        faces.extend((base, base + index, base + index + 1) for index in range(1, len(points) - 1))

    def project(points, axes: str):
        if axes == "xy":
            return [((x + half_length_m) * repeat_u, (y + half_width_m) * repeat_v) for x, y, _ in points]
        if axes == "xz":
            return [((x + half_length_m) * repeat_u, (z + half_height_m) * repeat_v) for x, _, z in points]
        return [((y + half_width_m) * repeat_u, (z + half_height_m) * repeat_v) for _, y, z in points]

    def append_stair_riser_face(points, face_id: str) -> None:
        nonlocal seam_box
        if seam_face != face_id:
            append_face(points, project(points, "yz"))
            return
        if seam_material_name is None:
            raise ValueError("台阶横缝需要 seam_material_name")
        seam_top_z_m = top_z_m - bevel_m
        seam_bottom_z_m = max(bottom_z_m, seam_top_z_m - seam_width_m)
        x_m = points[0][0]
        if face_id == "x_minus":
            lower = [(x_m, y0, bottom_z_m), (x_m, y0, seam_bottom_z_m),
                     (x_m, y1, seam_bottom_z_m), (x_m, y1, bottom_z_m)]
        else:
            lower = [(x_m, y0, bottom_z_m), (x_m, y1, bottom_z_m),
                     (x_m, y1, seam_bottom_z_m), (x_m, y0, seam_bottom_z_m)]
        append_face(lower, project(lower, "yz"))
        seam_box = (face_id, seam_bottom_z_m, seam_top_z_m)

    top = [(top_x0, y0, top_z_m), (top_x1, y0, top_z_m),
           (top_x1, y1, top_z_m), (top_x0, y1, top_z_m)]
    append_face(top, project(top, "xy"))
    bottom = [(x0, y0, bottom_z_m), (x0, y1, bottom_z_m),
              (x1, y1, bottom_z_m), (x1, y0, bottom_z_m)]
    append_face(bottom, project(bottom, "xy"))
    x_plus = [(x1, y0, bottom_z_m), (x1, y1, bottom_z_m),
              (x1, y1, top_z_m - bevel_m), (x1, y0, top_z_m - bevel_m)]
    append_stair_riser_face(x_plus, "x_plus")
    x_minus = [(x0, y0, bottom_z_m), (x0, y0, top_z_m - bevel_m),
               (x0, y1, top_z_m - bevel_m), (x0, y1, bottom_z_m)]
    append_stair_riser_face(x_minus, "x_minus")
    bevel_plus = [(x1, y0, top_z_m - bevel_m), (x1, y1, top_z_m - bevel_m),
                  (top_x1, y1, top_z_m), (top_x1, y0, top_z_m)]
    append_face(bevel_plus, project(bevel_plus, "yz"))
    bevel_minus = [(x0, y0, top_z_m - bevel_m), (top_x0, y0, top_z_m),
                   (top_x0, y1, top_z_m), (x0, y1, top_z_m - bevel_m)]
    append_face(bevel_minus, project(bevel_minus, "yz"))
    outline_front = [
        (x0, y0, bottom_z_m), (x1, y0, bottom_z_m),
        (x1, y0, top_z_m - bevel_m), (top_x1, y0, top_z_m),
        (top_x0, y0, top_z_m), (x0, y0, top_z_m - bevel_m),
    ]
    append_face(outline_front, project(outline_front, "xz"))
    outline_back = [
        (x0, y1, bottom_z_m), (x1, y1, bottom_z_m),
        (x1, y1, top_z_m - bevel_m), (top_x1, y1, top_z_m),
        (top_x0, y1, top_z_m), (x0, y1, top_z_m - bevel_m),
    ]
    outline_back.reverse()
    append_face(outline_back, project(outline_back, "xz"))

    mesh_name = f"{geom.name}_visual_mesh"
    vertex_text = " ".join(str(value) for point in vertices for value in point)
    uv_text = " ".join(str(value) for uv in texcoords for value in uv)
    face_text = " ".join(str(index) for face in faces for index in face)
    ET.SubElement(asset, "mesh", name=mesh_name, vertex=vertex_text, face=face_text, texcoord=uv_text)
    ET.SubElement(
        world, "geom", name=geom.name, type="box", material=material_name,
        pos=_format_vector(geom.position_m), size=_format_vector(geom.half_size_m),
        group="3", contype="1", conaffinity="1", friction="0.9 0.005 0.0001",
    )
    ET.SubElement(
        world, "geom", name=f"{geom.name}_visual", type="mesh", mesh=mesh_name,
        material=material_name, pos=_format_vector(geom.position_m),
        group="0", contype="0", conaffinity="0",
    )
    if seam_box is not None:
        face_id, seam_bottom_z_m, seam_top_z_m = seam_box
        seam_thickness_m = min(0.001, half_length_m * 0.05)
        seam_x_m = x0 + seam_thickness_m / 2 if face_id == "x_minus" else x1 - seam_thickness_m / 2
        ET.SubElement(
            world, "geom", name=f"{geom.name}_visual_seam", type="box",
            material=seam_material_name,
            pos=_format_vector((geom.position_m[0] + seam_x_m, geom.position_m[1],
                                geom.position_m[2] + (seam_bottom_z_m + seam_top_z_m) / 2)),
            size=_format_vector((seam_thickness_m / 2, half_width_m,
                                 (seam_top_z_m - seam_bottom_z_m) / 2)),
            group="0", contype="0", conaffinity="0",
        )
