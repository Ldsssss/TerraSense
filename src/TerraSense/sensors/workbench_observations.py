"""Wearable sensor previews and trajectory sampling for the workbench."""

from __future__ import annotations
import math
import json
import mujoco
import numpy as np
from TerraSense.models.human_7link.model import trajectory_forward_direction
from TerraSense.models.sensor_sampling import (
    build_imu_mounts,
    build_sample_clock,
    derive_imu_channels,
    sample_trajectory_qpos,
)
from TerraSense.sensors.observations import read_tof_hit, sensor_scene_option
from TerraSense.sensors.config import TOF_MAX_DISTANCE_M, TOF_MIN_DISTANCE_M
from TerraSense.terrains.preview import render_preview_frame


def _euler_xyz_matrix_deg(angles_deg) -> np.ndarray:
    """Build a local sensor rotation from XYZ roll-pitch-yaw angles."""
    roll, pitch, yaw = np.radians(np.asarray(angles_deg, dtype=float))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array((
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    ))


def _quaternion_wxyz_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion_wxyz, dtype=float)
    return np.array((
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    ))


def _matrix_to_euler_xyz(rotation: np.ndarray) -> np.ndarray:
    pitch = math.asin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    return np.degrees((roll, pitch, yaw))


class WorkbenchObservations:
    """Read sensor frames and curves from the active model and trajectory."""

    def _effective_sensor_euler(self, rig_id: str, sensor_id: str) -> np.ndarray:
        sensor = self.sensor_config[rig_id][sensor_id]
        if sensor.get("aim_mode") == "angle" or self.model is None:
            return np.asarray(sensor["euler_deg"], dtype=float).copy()
        if sensor_id == "rgb":
            rotation = _quaternion_wxyz_matrix(self.model.cam_quat[
                self.model.camera(f"sensor_{rig_id}_rgb_camera").id
            ])
        else:
            site_rotation = _quaternion_wxyz_matrix(self.model.site_quat[
                self.model.site(f"sensor_{rig_id}_tof_site").id
            ])
            rotation = site_rotation @ np.diag((1.0, -1.0, -1.0))
        return _matrix_to_euler_xyz(rotation)

    def _sensor_config_for_display(self) -> dict:
        sensors = json.loads(json.dumps(self.sensor_config))
        for rig_id in ("knee", "waist"):
            for sensor_id in ("rgb", "tof"):
                if sensors[rig_id][sensor_id].get("aim_mode") != "angle" and self.model is not None:
                    sensors[rig_id][sensor_id]["euler_deg"] = self._effective_sensor_euler(
                        rig_id, sensor_id,
                    ).tolist()
        return sensors

    def build_rgb_camera(self, rig_id: str = "knee") -> mujoco.MjvCamera:
        if self.model is None or self.data is None:
            raise ValueError("请先加载人体模型，再查看 RGB 相机视角。")
        if rig_id not in ("knee", "waist"):
            raise ValueError("传感器组 ID 须为 knee 或 waist。")
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = self.model.camera(f"sensor_{rig_id}_rgb_camera").id
        return camera

    def render_rgb_sensor(self, rig_id: str = "knee") -> bytes:
        camera = self.build_rgb_camera(rig_id)
        width, height = self.sensor_config[rig_id]["rgb"]["resolution_px"]
        return render_preview_frame(self.model, self.data, camera, width=width, height=height, rig_id=rig_id)

    def tof_preview_ray(self, rig_id: str = "knee") -> dict | None:
        if self.model is None or self.data is None:
            return None
        if rig_id not in ("knee", "waist"):
            raise ValueError("传感器组 ID 须为 knee 或 waist。")
        site = self.data.site(f"sensor_{rig_id}_tof_site")
        origin_m = site.xpos.copy()
        direction = site.xmat.reshape(3, 3)[:, 2].copy()
        distance_m, geom_id = read_tof_hit(self.model, self.data, rig_id)
        has_return = geom_id >= 0
        if not has_return:
            distance_m = TOF_MAX_DISTANCE_M
        endpoint_m = origin_m + direction * distance_m
        return {
            "rig_id": rig_id, "start_m": origin_m.tolist(), "end_m": endpoint_m.tolist(),
            "geom_id": geom_id, "distance_m": float(distance_m), "valid": bool(has_return), "has_return": bool(has_return),
        }

    def tof_preview_rays(self) -> list[dict]:
        return [ray for rig_id in ("knee", "waist")
                if (ray := self.tof_preview_ray(rig_id)) is not None]

    def _terrain_ray_hit(self, origin_m: np.ndarray, direction_world: np.ndarray, rig_id="waist") -> np.ndarray | None:
        if self.model is None or self.data is None:
            return None
        origin = np.asarray(origin_m, dtype=float).reshape(3)
        direction = np.asarray(direction_world, dtype=float).reshape(3).copy()
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1e-12:
            return None
        direction /= direction_norm
        geomgroup = sensor_scene_option(rig_id).geomgroup
        geom_id = np.array([-1], dtype=np.int32)
        distance_m = float(mujoco.mj_ray(
            self.model, self.data, origin, direction, geomgroup, 1, -1, geom_id,
        ))
        if not math.isfinite(distance_m) or distance_m < 0.0:
            return None
        return origin + distance_m * direction

    def sensor_target_distances(self) -> dict:
        """Measure each sensor hit relative to the pelvis midline and route axes."""
        if self.model is None or self.data is None:
            return {"reference": "pelvis_midline", "sensors": {}}
        forward = (trajectory_forward_direction(self.model, self.trajectory.qpos)
                   if self.trajectory is not None else np.array((1.0, 0.0, 0.0)))
        forward = np.asarray(forward, dtype=float)
        forward[2] = 0.0
        forward /= max(float(np.linalg.norm(forward[:2])), 1e-12)
        lateral = np.array((-forward[1], forward[0]))
        pelvis_id = self.model.body("pelvis").id
        midline_xy = self.data.xpos[pelvis_id, :2].copy()
        results = {}

        for rig_id in ("knee", "waist"):
            rig_results = {}
            for sensor_id in ("rgb", "tof"):
                sensor = self.sensor_config[rig_id][sensor_id]
                hit_world_m = None
                if sensor_id == "tof":
                    ray = self.tof_preview_ray(rig_id)
                    if ray is not None and ray["has_return"]:
                        hit_world_m = np.asarray(ray["end_m"], dtype=float)
                else:
                    camera_id = self.model.camera(f"sensor_{rig_id}_rgb_camera").id
                    camera_origin = self.data.cam_xpos[camera_id].copy()
                    camera_forward = -self.data.cam_xmat[camera_id].reshape(3, 3)[:, 2]
                    hit_world_m = self._terrain_ray_hit(camera_origin, camera_forward, rig_id)

                if hit_world_m is None:
                    rig_results[sensor_id] = {
                        "aim_mode": sensor["aim_mode"], "has_hit": False,
                        "horizontal_distance_m": None, "forward_distance_m": None,
                        "lateral_distance_m": None,
                    }
                    continue

                delta_xy = hit_world_m[:2] - midline_xy
                rig_results[sensor_id] = {
                    "aim_mode": sensor["aim_mode"], "has_hit": True,
                    "horizontal_distance_m": float(np.linalg.norm(delta_xy)),
                    "forward_distance_m": float(np.dot(delta_xy, forward[:2])),
                    "lateral_distance_m": float(np.dot(delta_xy, lateral)),
                }
            results[rig_id] = rig_results

        return {
            "reference": "pelvis_midline",
            "forward_world": [float(value) for value in forward],
            "sensors": results,
        }

    def preview_sensor_visuals(self, sensor_config: dict) -> list[dict]:
        if self.model is None or self.data is None or self.model_config is None:
            return []
        mirror = np.diag((1.0, -1.0, 1.0))
        specifications = []
        for segment in ("thigh", "shank", "foot"):
            right_body = f"right_{segment}"
            sensor = sensor_config["imus"][right_body]
            size_m = (0.018, 0.012, 0.007)
            rgba = (0.25, 0.78, 0.91, 1.0)
            specifications.append((f"imu_{right_body}", right_body, sensor, size_m, rgba, None))

            left_sensor = dict(sensor)
            left_sensor["position_m"] = (mirror @ np.asarray(sensor["position_m"], dtype=float)).tolist()
            left_rotation = mirror @ _euler_xyz_matrix_deg(sensor["euler_deg"]) @ mirror
            left_body = f"left_{segment}"
            specifications.append((f"imu_{left_body}", left_body, left_sensor, size_m, rgba, left_rotation))

        for rig_id in ("knee", "waist"):
            rig = sensor_config[rig_id]
            specifications.extend((
                (f"rgb_{rig_id}", rig["anchor_body"], rig["rgb"], (0.024, 0.018, 0.010),
                 (0.36, 0.63, 0.98, 1.0), None),
                (f"tof_{rig_id}", rig["anchor_body"], rig["tof"], (0.012, 0.012, 0.008),
                 (1.0, 0.76, 0.16, 1.0), None),
            ))

        visuals = []
        for name, body_name, sensor, size_m, rgba, rotation_override in specifications:
            local_position = np.asarray(sensor["position_m"], dtype=float)
            body_id = self.model.body(body_name).id
            body_rotation = self.data.xmat[body_id].reshape(3, 3)
            if name.startswith("rgb_"):
                rig_id = name.removeprefix("rgb_")
                camera_id = self.model.camera(f"sensor_{rig_id}_rgb_camera").id
                local_rotation = _quaternion_wxyz_matrix(self.model.cam_quat[camera_id])
            elif name.startswith("tof_"):
                rig_id = name.removeprefix("tof_")
                site_rotation = self.data.site(f"sensor_{rig_id}_tof_site").xmat.reshape(3, 3)
                local_rotation = body_rotation.T @ site_rotation @ np.diag((1.0, -1.0, -1.0))
            else:
                local_rotation = (rotation_override if rotation_override is not None
                                  else _euler_xyz_matrix_deg(sensor["euler_deg"]))
            visuals.append({
                "name": name,
                "size_m": size_m,
                "position_world_m": (self.data.xpos[body_id] + body_rotation @ local_position).tolist(),
                "rotation_world": (body_rotation @ local_rotation).reshape(-1).tolist(),
                "rgba": rgba,
            })
        return visuals

    def imu_curves(self, sensor_config: dict) -> dict:
        """Sample mounted IMUs along the generated kinematic trajectory."""
        if self.trajectory is None or self.model is None:
            raise ValueError("请先生成行走轨迹，再查看 IMU 曲线。")
        cache_key = (self.generation_id, self.model, sensor_config["imus"])
        if cache_key == self._imu_curve_cache_key:
            return self._imu_curve_cache
        curves = {}
        mounts = build_imu_mounts(self.model, sensor_config["imus"])
        for frequency in {mount.frequency_hz for mount in mounts}:
            group = [mount for mount in mounts if mount.frequency_hz == frequency]
            times, poses = self._sample_poses(frequency)
            data = mujoco.MjData(self.model)
            positions = np.empty((len(times), len(group), 3))
            rotations = np.empty((len(times), len(group), 3, 3))
            body_ids = [mount.body_id for mount in group]
            for index, pose in enumerate(poses):
                data.qpos[:] = pose
                mujoco.mj_kinematics(self.model, data)
                positions[index] = data.xpos[body_ids]
                rotations[index] = data.xmat[body_ids].reshape(-1, 3, 3)
            selected = slice(None, None, max(1, math.ceil(len(times) / 1000)))
            for column, mount in enumerate(group):
                rot = rotations[:, column]
                channels = derive_imu_channels(times, positions[:, column] + rot @ mount.position_m,
                                               rot @ mount.rotation, self.model.opt.gravity)
                row = {"frequency_hz": frequency, "time_s": times[selected].round(5).tolist()}
                for name, field in (("euler_deg", "euler_xyz_deg"), ("accelerometer_mps2", "acceleration_mps2"),
                                    ("angular_velocity_rad_s", "angular_velocity_rad_s")):
                    row[name] = {axis: channels[field][selected, i].round(5).tolist() for i, axis in enumerate("xyz")}
                curves[mount.name] = row
        self._imu_curve_cache_key = cache_key
        self._imu_curve_cache = {
            "sensors": curves,
            "sample_note": "腰部与 RGB 共用光学坐标系，左右腿镜像安装。每条曲线最多显示 1000 个采样点。",
        }
        return self._imu_curve_cache

    def _sample_poses(self, frequency_hz):
        times = build_sample_clock(float(self.trajectory.time_s[-1]), frequency_hz)
        quaternion = int(self.model.joint("pelvis_root").qposadr[0]) + 3
        return times, sample_trajectory_qpos(self.trajectory.time_s, self.trajectory.qpos, times, quaternion)

    def tof_curve(self, sensor_config: dict) -> dict:
        """Sample both configured ToF rays along the active trajectory."""
        if self.trajectory is None or self.model is None:
            raise ValueError("请先生成行走轨迹，再查看 ToF 距离曲线。")
        cache_key = (self.generation_id, self.model, {rig: sensor_config[rig] for rig in ("waist", "knee")})
        if cache_key == self._tof_curve_cache_key and self._tof_curve_cache is not None:
            return self._tof_curve_cache
        curves = {}
        for rig_id in ("knee", "waist"):
            frequency_hz = int(sensor_config[rig_id]["tof"]["frequency_hz"])
            sample_times, poses = self._sample_poses(frequency_hz)
            sample_count = len(sample_times)
            distances_m = np.empty(sample_count, dtype=float)
            data = mujoco.MjData(self.model)
            for sample_index, pose in enumerate(poses):
                data.qpos[:] = pose
                mujoco.mj_fwdPosition(self.model, data)
                distances_m[sample_index], _ = read_tof_hit(self.model, data, rig_id)
            valid = (np.isfinite(distances_m) & (distances_m >= TOF_MIN_DISTANCE_M)
                     & (distances_m <= TOF_MAX_DISTANCE_M))
            bounded_distances_m = np.where(
                valid, np.clip(np.nan_to_num(distances_m, nan=TOF_MAX_DISTANCE_M,
                                             posinf=TOF_MAX_DISTANCE_M, neginf=TOF_MIN_DISTANCE_M),
                               TOF_MIN_DISTANCE_M, TOF_MAX_DISTANCE_M),
                TOF_MAX_DISTANCE_M,
            )
            selected = np.arange(0, sample_count, max(1, math.ceil(sample_count / 1000)))
            curves[rig_id] = {
                "frequency_hz": frequency_hz,
                "time_s": np.round(sample_times[selected], 5).tolist(),
                "distance_m": [round(float(value), 5) for value in bounded_distances_m[selected]],
                "valid": valid[selected].tolist(),
                "valid_sample_count": int(np.count_nonzero(valid)),
                "total_sample_count": sample_count,
                "distance_range_m": [TOF_MIN_DISTANCE_M, TOF_MAX_DISTANCE_M],
            }
        output = {
            "sensors": curves,
            "sample_note": "腰部和膝部 ToF 分别按各自采样率沿局部 −Z 采样；距离范围为 0.01–10 m，无回波或超量程以有效位区分；每条图表最多显示 1000 个均匀抽样点。",
        }
        self._tof_curve_cache_key = cache_key
        self._tof_curve_cache = output
        return output
