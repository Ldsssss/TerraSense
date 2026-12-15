"""Shared optical and range observations for the two wearable sensor rigs."""

import mujoco
import numpy as np

from .config import TOF_MAX_DISTANCE_M, TOF_MIN_DISTANCE_M


def sensor_scene_option(rig_id=None):
    option = mujoco.MjvOption()
    option.geomgroup[3] = option.sitegroup[3] = 0
    option.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    if rig_id == "waist":
        # Groups 1 and 2 contain the wearer and anatomical markers.
        option.geomgroup[1:3] = 0
        option.sitegroup[:] = 0
    option.geomgroup[4] = 1
    return option


def read_tof_hit(model, data, rig_id):
    """Return the physical ray length in metres and the first visible geom ID."""
    site = model.site(f"sensor_{rig_id}_tof_site")
    origin = data.site_xpos[site.id]
    direction = data.site_xmat[site.id].reshape(3, 3)[:, 2].copy()
    geom_id = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(model, data, origin, direction, sensor_scene_option(rig_id).geomgroup,
                             True, int(site.bodyid[0]), geom_id)
    if TOF_MIN_DISTANCE_M <= distance <= TOF_MAX_DISTANCE_M:
        return float(distance), int(geom_id[0])
    return float("nan"), -1


def render_sensor_depth(renderer, data, camera, option):
    """Return optical Z in metres and visible object IDs in the same pixel grid."""
    try:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera, scene_option=option)
        depth = renderer.render()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=camera, scene_option=option)
        objects = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
        renderer.disable_depth_rendering()
    depth[(objects[:, :, 0] < 0) | ~np.isfinite(depth) | (depth <= 0)] = np.nan
    return depth, objects


def render_center_object(pixel_renderer, data, camera, option, width, height):
    """Rasterize the centre pixel with the same camera, visibility and clipping as RGB."""
    pixel_renderer.enable_segmentation_rendering()
    pixel_renderer.update_scene(data, camera=camera, scene_option=option)
    for eye in pixel_renderer.scene.camera:
        top = eye.frustum_top
        pixel_height = (top - eye.frustum_bottom) / height
        half_width = eye.frustum_width or pixel_height * width / 2
        pixel_width = 2 * half_width / width
        eye.frustum_center += (width // 2 + 0.5 - width / 2) * pixel_width
        eye.frustum_width = pixel_width / 2
        eye.frustum_top = top - (height // 2) * pixel_height
        eye.frustum_bottom = top - (height // 2 + 1) * pixel_height
    return pixel_renderer.render()[0, 0]


def colorize_depth(depth):
    """Display optical depth on a fixed 0–6 m scale, with a distinct missing colour."""
    levels = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0)
    colors = np.asarray(((242, 211, 123), (175, 204, 134), (86, 172, 148),
                         (58, 117, 145), (64, 74, 123), (54, 53, 99)))
    finite = np.isfinite(depth)
    result = np.empty((*depth.shape, 3), dtype=np.uint8)
    result[:] = (18, 28, 36)
    result[finite] = np.column_stack([np.interp(depth[finite], levels, channel) for channel in colors.T])
    return result
