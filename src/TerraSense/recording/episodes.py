"""Record synchronized RGB, ToF and seven virtual IMUs from kinematic episodes."""

from __future__ import annotations

from contextlib import nullcontext
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter
from zoneinfo import ZoneInfo
from tempfile import TemporaryDirectory

from TerraSense.platform_io import configure_rendering, create_renderer, relative_reference
import mujoco
import numpy as np
import scipy

from TerraSense.paths import new_recording_directory, workspace_directory
from TerraSense.configuration import read_config_file

from TerraSense.models.human_7link.model import (
    initialize_sensor_aim,
    read_human_config,
    trajectory_forward_direction,
)
from TerraSense.models.sensor_sampling import (
    CAMERA_FROM_OPTICAL,
    build_imu_mounts,
    build_sample_clock,
    derive_imu_channels,
    sample_trajectory_qpos,
)
from TerraSense.motion.segment_motion import unmatched_segment_ids
from TerraSense.motion.gait import DEFAULT_WALK_CONFIG
from TerraSense.sensors.config import validate_sensor_document
from TerraSense.recording.episode_hdf5 import DATASET_NAME
from TerraSense.motion.course_pose import METHOD_ID as WORKBENCH_METHOD_ID
from TerraSense.motion.centroidal_course import build_centroidal_scene
from TerraSense.recording.progress import EpisodeProgress, batch_progress, connect_worker
from TerraSense.recording.footprint_labels import FootprintLabels
from TerraSense.recording.episode_hdf5 import EpisodeHdf5Writer
from TerraSense.recording.rendering import RIGS, select_streams, nearest_physics_step, imu_evaluation_clock
from TerraSense.sensors.observations import read_tof_hit, render_center_object, render_sensor_depth, sensor_scene_option
from TerraSense.motion.trajectory_archive import (iter_trajectories, load_trajectory, resolve_motion_conditions,
    read_archive_header, save_trajectory, publish_trajectory)
from TerraSense.terrains.course import observed_segment
from TerraSense.terrains.config import (
    preview_config_from_values,
    resolve_material_library_path,
)


_TIMEZONE = ZoneInfo("Asia/Shanghai")


@dataclass(frozen=True)
class EpisodeJob:
    episode_id: str
    terrain: Path
    human: Path
    motion_preference: Path
    sensors: Path
    trajectory: Path | None = None


@dataclass(frozen=True)
class _PreparedEpisode(EpisodeJob):
    sources: dict = field(kw_only=True, repr=False, compare=False)
    conditions: dict = field(kw_only=True, repr=False, compare=False)
    targets: list = field(kw_only=True, repr=False, compare=False)


def read_episode_jobs(path: Path) -> list[EpisodeJob]:
    document = read_config_file(path)
    if document.keys() != {"episodes"} or not isinstance(document["episodes"], list) or not document["episodes"]:
        raise ValueError("任务清单须包含非空 episodes 数组。")
    jobs = []
    seen = set()
    for row in document["episodes"]:
        fields = {"id", "terrain", "human", "motion_preference", "sensors", "trajectory"}
        required = {"id", "terrain", "human", "motion_preference", "sensors"}
        if not isinstance(row, dict) or not required <= row.keys() <= fields:
            raise ValueError("每个 episode 须指定 id、terrain、human、motion_preference 和 sensors。")
        episode_id = row["id"]
        if not isinstance(episode_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", episode_id):
            raise ValueError("episode id 须由字母、数字、下划线或连字符组成。")
        if episode_id in seen:
            raise ValueError(f"episode id 重复：{episode_id}")
        seen.add(episode_id)
        def source(field):
            if field not in row:
                return None
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"{episode_id} 的 {field} 须为文件路径。")
            return (path.parent / row[field]).resolve()

        terrain, human, motion_preference, sensors, trajectory = (
            source(field) for field in ("terrain", "human", "motion_preference", "sensors", "trajectory"))
        jobs.append(EpisodeJob(episode_id, terrain, human, motion_preference, sensors, trajectory))
    return jobs


def _prepare_episode(job, documents):
    paths = {"terrain_json": job.terrain, "human_model_json": job.human,
             "motion_preference_json": job.motion_preference, "sensor_config_json": job.sensors}
    sources = {}
    for key, path in paths.items():
        if (key, path) not in documents:
            value = read_config_file(path)
            if key == "terrain_json":
                value = preview_config_from_values(path, value).values.copy()
                value.pop("sensors")
            elif key == "human_model_json":
                value = read_human_config(path, values=value)
            elif key == "sensor_config_json":
                value = validate_sensor_document(value)
            elif isinstance(value, dict) and isinstance(value.get("parameters"), dict):
                value = value | {"parameters": DEFAULT_WALK_CONFIG | value["parameters"]}
            documents[key, path] = value
        sources[key] = documents[key, path]
    conditions, targets = resolve_motion_conditions(sources)
    return _PreparedEpisode(**vars(job), sources=sources, conditions=conditions, targets=targets)


def _dump_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _describe_input(path, output):
    return {"path": relative_reference(path, output)}


def _condition_key(value):
    """Group identical motion inputs while preserving numeric equality."""
    if isinstance(value, dict):
        return tuple((key, _condition_key(item)) for key, item in sorted(value.items()))
    if isinstance(value, list):
        return tuple(map(_condition_key, value))
    return value


def _prepare_jobs(jobs):
    groups, ready, failures = {}, [], {}
    known = {}
    reported = set()
    pending = {}
    documents = {}
    for job in jobs:
        try:
            job = _prepare_episode(job, documents)
            sources = job.sources
            conditions = job.conditions
            skipped = unmatched_segment_ids(sources["terrain_json"], sources["motion_preference_json"])
            notice = (job.terrain, tuple(skipped))
            if skipped and notice not in reported:
                reported.add(notice)
                print(f"{job.episode_id} 跳过当前路线缺少的段号 {', '.join(skipped)}", file=sys.stderr)
            key = _condition_key(conditions)
            selected = job.trajectory
            if selected is not None:
                with np.load(selected, allow_pickle=False) as archive:
                    bound = read_archive_header(archive, explicit=True)
                    archived = "replay_conditions" in archive
                if bound != conditions:
                    selected = None
            if selected is not None:
                if not archived:
                    known[key] = selected
                ready.append(replace(job, trajectory=selected))
            else:
                pending.setdefault(key, []).append(replace(job, trajectory=None))
        except (OSError, KeyError, TypeError, ValueError) as error:
            failures[job.episode_id] = error
    if pending.keys() - known.keys():
        for saved, path in iter_trajectories():
            known.setdefault(_condition_key(saved), path)
    for index, (key, members) in enumerate(pending.items()):
        match = known.get(key)
        if match is None:
            groups[index] = members
        else:
            ready.extend(replace(job, trajectory=match) for job in members)
    return groups, ready, failures


def _solve_episode(job: _PreparedEpisode, output: Path) -> dict:
    from TerraSense.motion.course_pose import generate_course_pose

    timer = perf_counter()
    progress = EpisodeProgress(job.episode_id, "solve")
    parameters = job.conditions["parameters"]
    walk, _ = generate_course_pose(workspace_directory(), job.human, job.terrain, parameters, job.targets,
                                     source_configs=job.sources, event_callback=progress.solve_event)
    score = walk.report["course_pose_score"]
    quality = {key: score[key] for key in ("execution_status", "geometry_status", "algorithm_effect_status")}
    _dump_json(output / "solve.json", quality)
    save_trajectory(output / "trajectory.npz", walk, job.sources, job.conditions)
    return {"seconds": perf_counter() - timer, "quality": quality, "method_id": WORKBENCH_METHOD_ID}


def _record_episode(job: _PreparedEpisode, output: Path, streams, frame_ms, reuse_mode: str) -> dict:
    timer = perf_counter()
    progress = EpisodeProgress(job.episode_id, "record")
    sensor_document = job.sources["sensor_config_json"]
    terrain = preview_config_from_values(job.terrain, job.sources["terrain_json"], sensors=sensor_document["sensors"])
    active_sensors = terrain.values["sensors"]
    human = job.sources["human_model_json"]
    library = resolve_material_library_path(terrain.values["material_library"])
    material_ids = {segment["material_id"] for segment in terrain.values["segments"]}
    for segment in terrain.values["segments"]:
        material_ids.update(boundary["material_id"] for boundary in segment.get("boundaries", {}).values() if boundary)
    if terrain.values["environment_ground"]["enabled"]:
        material_ids.add(terrain.values["environment_ground"]["material_id"])
    textures = {material_id: terrain.materials[material_id].texture_file for material_id in sorted(material_ids)
                if terrain.materials[material_id].texture_file is not None}
    raw_trajectory = job.trajectory
    model, data = build_centroidal_scene(terrain, human, include_preview_sensors=True)
    rig_ids = RIGS
    width, height = active_sensors["waist"]["rgb"]["resolution_px"]
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    quaternion = int(model.joint("pelvis_root").qposadr[0]) + 3
    trajectory = load_trajectory(raw_trajectory)
    native_time_s, native_qpos = trajectory.time_s, trajectory.qpos
    verified_from = relative_reference(raw_trajectory, output)
    initial_pose = mujoco.MjData(model)
    initial_pose.qpos[:] = native_qpos[0]
    initialize_sensor_aim(
        model, initial_pose, active_sensors, trajectory_forward_direction(model, native_qpos),
    )
    duration_s = float(native_time_s[-1])
    selected = set(streams)
    frame_s = None
    frame_info = {}
    if frame_ms is not None:
        tick, frame_s = nearest_physics_step(frame_ms, float(model.opt.timestep), duration_s)
        frame_info = {"requested_time_ms": frame_ms, "frame_time_ms": 1000 * frame_s, "physics_step_index": tick}

    def output_clock(hz):
        return np.array([frame_s]) if frame_s is not None else build_sample_clock(duration_s, hz)

    mounts = [m for m in build_imu_mounts(model, active_sensors["imus"]) if f"imu.{m.name}" in selected]
    imu_times = {m.name: imu_evaluation_clock(duration_s, m.frequency_hz, frame_s) for m in mounts}
    clocks = {kind: {rig: output_clock(active_sensors[rig]["tof" if kind == "tof" else "rgb"]["frequency_hz"])
                     for rig in rig_ids if f"{rig}.{kind}" in selected} for kind in ("rgb", "depth", "tof")}
    clocks["imu"] = {m.name: output_clock(m.frequency_hz) for m in mounts}
    optical_clocks = clocks["rgb"] | clocks["depth"]
    all_clocks = ({f"optical_{rig}": t for rig, t in optical_clocks.items()} |
                  {f"tof_{rig}": t for rig, t in clocks["tof"].items()} |
                  {mount: t for mount, (t, _) in imu_times.items()})
    timeline = np.unique(np.concatenate(tuple(all_clocks.values())))
    indices = {name: np.searchsorted(timeline, times) for name, times in all_clocks.items()}
    sampled_qpos = sample_trajectory_qpos(native_time_s, native_qpos, timeline, quaternion)

    def frame_lookup(kind, streams_by_rig):
        lookup = {}
        for rig, times in streams_by_rig.items():
            rows = np.full(len(timeline), -1, dtype=int)
            rows[indices[f"{kind}_{rig}"]] = np.arange(len(times))
            lookup[rig] = rows
        return lookup

    rgb_at = frame_lookup("optical", optical_clocks)
    tof_at = frame_lookup("tof", clocks["tof"])
    imu_at = np.zeros(len(timeline), dtype=bool)
    for mount in mounts:
        imu_at[indices[mount.name]] = True
    body_ids = [mount.body_id for mount in mounts]
    body_positions = np.empty((len(timeline), len(mounts), 3))
    body_rotations = np.empty((len(timeline), len(mounts), 3, 3))
    labels_at = FootprintLabels(model, trajectory, terrain) if mounts else None
    imu_labels = {}
    sole_ids = [model.site(f"{side}_sole_ref").id for side in ("left", "right")]
    cameras = {rig_id: model.camera(f"sensor_{rig_id}_rgb_camera") for rig_id in rig_ids}
    tof_sites = {rig_id: model.site(f"sensor_{rig_id}_tof_site") for rig_id in rig_ids}
    options = {rig: sensor_scene_option(rig) for rig in rig_ids}
    segments = terrain.values["segments"]
    labels = [observed_segment(model.geom(index).name, segments) for index in range(model.ngeom)]
    fy_px = 0.5 * height / np.tan(np.radians(float(cameras["waist"].fovy[0])) / 2)
    camera_intrinsics_px = np.asarray(
        ((fy_px, 0.0, width / 2), (0.0, fy_px, height / 2), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    rgb_fovy_deg = float(cameras["waist"].fovy[0])
    effective_sensor_document = sensor_document | {"sensors": active_sensors}
    effective_sensor_json = json.dumps(
        effective_sensor_document, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )
    cache_id = trajectory.trajectory_id
    render_s = kinematics_s = 0.0
    prepared_s = perf_counter() - timer
    header = {
        "episode_id": job.episode_id,
        "dataset_name": DATASET_NAME,
        "length_s": duration_s,
        "configs": {
            "terrain_json": json.dumps(job.sources["terrain_json"], ensure_ascii=False),
            "human_model_json": json.dumps(human, ensure_ascii=False),
            "motion_preference_json": json.dumps(job.sources["motion_preference_json"], ensure_ascii=False),
            "sensor_config_json": effective_sensor_json,
        },
        "trajectory_cache_id": cache_id,
        "trajectory_reuse_mode": reuse_mode,
        "camera_intrinsics_px": camera_intrinsics_px,
        "rgb_fovy_deg": rgb_fovy_deg,
        "physics_step_s": float(model.opt.timestep),
        "streams": sorted(selected), **frame_info,
        **({"imu_label_footprint": labels_at.mode} if mounts else {}),
    }
    with EpisodeHdf5Writer(output / "episode.h5", header, clocks, (width, height)) as writer:
        rgb_only = clocks["rgb"].keys() - clocks["depth"].keys()
        with (
            create_renderer(model, height=height, width=width) if optical_clocks else nullcontext()
        ) as renderer, (
            create_renderer(model, height=1, width=1) if rgb_only else nullcontext()
        ) as pixel_renderer:
            for frame, (time_s, qpos) in enumerate(zip(timeline, sampled_qpos, strict=True)):
                stage = perf_counter()
                data.qpos[:] = qpos
                data.time = time_s
                if any(rows[frame] >= 0 for rows in tof_at.values()):
                    mujoco.mj_fwdPosition(model, data)
                else:
                    mujoco.mj_kinematics(model, data)
                    if any(rows[frame] >= 0 for rows in rgb_at.values()):
                        mujoco.mj_comPos(model, data)
                        mujoco.mj_camlight(model, data)
                if imu_at[frame]:
                    body_positions[frame] = data.xpos[body_ids]
                    body_rotations[frame] = data.xmat[body_ids].reshape(-1, 3, 3)
                    imu_labels[frame] = labels_at.at(time_s, data.site_xpos[sole_ids, 0])
                for rig_id, lookup in tof_at.items():
                    tof_index = lookup[frame]
                    if tof_index < 0:
                        continue
                    distance_m, geom_id = read_tof_hit(model, data, rig_id)
                    site = tof_sites[rig_id]
                    origin = data.site_xpos[site.id].copy()
                    direction = data.site_xmat[site.id].reshape(3, 3)[:, 2].copy()
                    direction /= max(float(np.linalg.norm(direction)), 1e-12)
                    terrain_type, segment_id = labels[geom_id] if geom_id >= 0 else ("NONE", -1)
                    writer.write_tof(rig_id, tof_index, float(distance_m),
                                     origin, direction, terrain_type, segment_id)
                kinematics_s += perf_counter() - stage
                for rig_id, lookup in rgb_at.items():
                    rgb_index = lookup[frame]
                    if rgb_index < 0:
                        continue
                    stage = perf_counter()
                    camera = cameras[rig_id]
                    position = data.cam_xpos[camera.id].copy()
                    rotation_optical = data.cam_xmat[camera.id].reshape(3, 3) @ CAMERA_FROM_OPTICAL
                    if rig_id in clocks["rgb"]:
                        renderer.update_scene(data, camera=camera.id, scene_option=options[rig_id])
                        image = renderer.render()
                    if rig_id in clocks["depth"]:
                        depth, objects = render_sensor_depth(renderer, data, camera.id, options[rig_id])
                        obj_id, obj_type = objects[height // 2, width // 2]
                        valid = np.isfinite(depth[height // 2, width // 2])
                    else:
                        obj_id, obj_type = render_center_object(
                            pixel_renderer, data, camera.id, options[rig_id], width, height)
                        valid = obj_id >= 0
                    render_s += perf_counter() - stage
                    if not valid:
                        terrain_type, segment_id = "NONE", -1
                    elif obj_type == mujoco.mjtObj.mjOBJ_GEOM:
                        terrain_type, segment_id = labels[obj_id]
                    else:
                        terrain_type, segment_id = "OTHER", -1
                    if rig_id in clocks["rgb"]:
                        writer.write_rgb(rig_id, rgb_index, image, position, rotation_optical, terrain_type, segment_id)
                    if rig_id in clocks["depth"]:
                        writer.write_depth(rig_id, rgb_index, depth, (terrain_type, segment_id))
                progress.update(0.99 * (frame + 1) / len(timeline))
        progress.update(0.99, finalizing=True)
        for column, mount in enumerate(mounts):
            rows = indices[mount.name]
            rotation_body = body_rotations[rows, column]
            position_m = body_positions[rows, column] + rotation_body @ mount.position_m
            rotation_sensor = rotation_body @ mount.rotation
            sample_times, single_index = imu_times[mount.name]
            channels = derive_imu_channels(
                sample_times, position_m, rotation_sensor, model.opt.gravity,
            )
            acceleration = np.asarray(channels["acceleration_mps2"], dtype=np.float32).copy()
            angular_velocity = np.asarray(channels["angular_velocity_rad_s"], dtype=np.float32).copy()
            if len(rows) < 3:
                acceleration[:] = np.nan
            if len(rows) < 2:
                angular_velocity[:] = np.nan
            values = np.column_stack((acceleration, angular_velocity,
                                      np.asarray(channels["euler_xyz_deg"], dtype=np.float32)))
            if single_index is not None:
                rows = rows[single_index:single_index + 1]
                values = values[single_index:single_index + 1]
            terrain_types, segment_ids = zip(*(imu_labels[frame] for frame in rows))
            writer.write_imu(mount.name, values, terrain_types, segment_ids)

    seconds = perf_counter() - timer
    return {
        "seconds": seconds, "prepare_s": prepared_s, "kinematics_s": kinematics_s,
        "render_and_readback_s": render_s,
        "input": {
            "terrain": _describe_input(job.terrain, output),
            "human": _describe_input(job.human, output),
            "motion_preference": _describe_input(job.motion_preference, output),
            "sensors": _describe_input(job.sensors, output),
            "trajectory": _describe_input(raw_trajectory, output),
            "material_library": _describe_input(library, output),
            "textures": {material_id: _describe_input(path, output) for material_id, path in textures.items()},
        },
        "trajectory_binding": verified_from,
        "trajectory_reuse_mode": reuse_mode,
        "native_frame_count": len(native_time_s),
        "duration_s": duration_s,
        "sample_count": {kind: {name: len(times) for name, times in members.items()}
                         for kind, members in clocks.items()},
        **frame_info,
        "frequency_hz": {
            **{kind: {rig: active_sensors[rig]["tof" if kind == "tof" else "rgb"]["frequency_hz"]
                      for rig in clocks[kind]} for kind in ("rgb", "depth", "tof")},
            "imu": {m.name: m.frequency_hz for m in mounts},
        },
        "rgb_resolution_px": [width, height],
        "rgb_fovy_deg": rgb_fovy_deg,
        "physics_step_s": float(model.opt.timestep),
        "streams": sorted(selected),
        **({"imu_label_footprint": labels_at.mode} if mounts else {}),
        "hdf5": {"path": "episode.h5"},
    }


def _finish_episode(job, staging, completion, recording, solve):
    payload = {"episode_id": job.episode_id, "status": "success", "solve": solve, "recording": recording}
    _dump_json(staging / "episode.json", payload)
    staging.rename(completion)
    return payload


def generate_trajectories(jobs):
    """Resolve a manifest together so each motion condition needs at most one solve."""
    from TerraSense.motion.trajectory_archive import trajectory_directory
    groups, ready, failures = _prepare_jobs(jobs)
    paths = {job.episode_id: job.trajectory for job in ready}
    for group in groups.values():
        try:
            folder = trajectory_directory()
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=folder) as temporary:
                output = Path(temporary)
                _solve_episode(group[0], output)
                path = publish_trajectory(output / "trajectory.npz")
            paths.update({job.episode_id: path for job in group})
        except (OSError, ValueError, RuntimeError) as error:
            failures.update({job.episode_id: error for job in group})
    return paths, failures


def generate_trajectory(job: EpisodeJob) -> Path:
    """Resolve an explicit archive or generate and publish one accepted trajectory."""
    paths, failures = generate_trajectories([job])
    if failures:
        raise failures[job.episode_id]
    return paths[job.episode_id]


def record_episodes(manifest, output=None, *, solve_workers=1, render_workers=1, allow_solve=True,
                    only=None, frame_ms=None, command=None, progress_callback=None) -> int:
    """Record a batch and return its exit status after writing run.json."""
    if solve_workers < 1 or render_workers < 1:
        raise ValueError("进程数须为正整数。")
    streams = select_streams(only)
    manifest = Path(manifest).resolve(strict=True)
    jobs = read_episode_jobs(manifest)
    output = new_recording_directory() if output is None else Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    return record_batch(manifest, output, jobs, streams, progress_callback, solve_workers=solve_workers,
                        render_workers=render_workers, allow_solve=allow_solve, frame_ms=frame_ms, command=command)


def record_batch(manifest, output, jobs, streams, progress_callback, *, solve_workers=1, render_workers=1,
                 allow_solve=True, frame_ms=None, command=None):
    """Record prepared inputs into a newly reserved batch directory."""
    configure_rendering()
    started = datetime.now(_TIMEZONE).isoformat()
    timer = perf_counter()
    results, output_dirs, solved = {}, {}, {}
    for job in jobs:
        staging = output / f".{job.episode_id}.partial"
        staging.mkdir()
        output_dirs[job.episode_id] = staging, output / job.episode_id

    def save_failure(job, stage, error):
        failure = {"episode_id": job.episode_id, "status": "fail", "stage": stage,
                   "error": f"{type(error).__name__}: {error}"}
        _dump_json(output_dirs[job.episode_id][0] / "failure.json", failure)
        results[job.episode_id] = failure
        if events is not None:
            events.put((job.episode_id, "fail", 0, 0, None))

    # Spawned episode workers inherit these settings before importing numerical libraries.
    thread_options = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')
    for name in thread_options:
        os.environ.setdefault(name, '1')
    context = multiprocessing.get_context("spawn")
    with (
        batch_progress(context, jobs, output, progress_callback) as events,
        ProcessPoolExecutor(solve_workers, mp_context=context, initializer=connect_worker, initargs=(events,)) as solver,
        ProcessPoolExecutor(render_workers, mp_context=context, initializer=connect_worker, initargs=(events,)) as renderers,
    ):
        waiting_to_solve, waiting_to_render = {}, {}
        trajectory_groups, ready, grouping_failures = _prepare_jobs(jobs)

        def submit_recording(job, reuse_mode="exact_reuse"):
            staging = output_dirs[job.episode_id][0]
            try:
                future = renderers.submit(_record_episode, job, staging, streams, frame_ms, reuse_mode)
                waiting_to_render[future] = job
            except (RuntimeError, OSError) as error:
                save_failure(job, "record", error)

        for job in ready:
            submit_recording(job)
        for job in jobs:
            if job.episode_id in grouping_failures:
                save_failure(job, "solve", grouping_failures[job.episode_id])
        if not allow_solve:
            for group in trajectory_groups.values():
                for job in group:
                    save_failure(job, "trajectory", ValueError("缺少匹配的轨迹，请先执行 terrasense solve"))
            trajectory_groups.clear()
        for group in trajectory_groups.values():
            representative, *reusers = group
            try:
                future = solver.submit(_solve_episode, representative, output_dirs[representative.episode_id][0])
                waiting_to_solve[future] = (representative, reusers)
            except (RuntimeError, OSError) as error:
                for job in group:
                    save_failure(job, "solve", error)

        def finish_solve(future):
            job, reusers = waiting_to_solve.pop(future)
            try:
                solve_result = future.result()
                source_path = output_dirs[job.episode_id][0] / "trajectory.npz"
                published = publish_trajectory(source_path)
                solve_result["published_trajectory"] = relative_reference(published, output)
                solve_result["trajectory_reused_by_episode_ids"] = [item.episode_id for item in reusers]
                solved[job.episode_id] = solve_result
                solved[job.episode_id]["motion_preference_input"] = _describe_input(
                    job.motion_preference, output_dirs[job.episode_id][0])
                submit_recording(replace(job, trajectory=source_path), "cold_solve")
                for reuser in reusers:
                    reuser_staging = output_dirs[reuser.episode_id][0]
                    reuser_trajectory = reuser_staging / "trajectory.npz"
                    try:
                        shutil.copyfile(source_path, reuser_trajectory)
                        solved[reuser.episode_id] = {
                            "seconds": 0.0,
                            "trajectory_reused_from_episode_id": job.episode_id,
                            "motion_preference_input": _describe_input(reuser.motion_preference, reuser_staging),
                        }
                        submit_recording(replace(reuser, trajectory=reuser_trajectory))
                    except (OSError, RuntimeError) as error:
                        save_failure(reuser, "trajectory_reuse", error)
            except Exception as error:
                for failed_job in (job, *reusers):
                    if failed_job.episode_id not in results:
                        save_failure(failed_job, "solve", error)

        def finish_recording(future):
            job = waiting_to_render.pop(future)
            try:
                results[job.episode_id] = _finish_episode(job, *output_dirs[job.episode_id],
                                                         future.result(), solved.get(job.episode_id))
                if events is not None:
                    elapsed_s = results[job.episode_id]["recording"]["seconds"]
                    events.put((job.episode_id, "complete", 1, elapsed_s, 0))
            except Exception as error:
                save_failure(job, "record", error)

        while waiting_to_solve or waiting_to_render:
            finished, _ = wait((*waiting_to_solve, *waiting_to_render), return_when=FIRST_COMPLETED)
            for future in finished:
                if future in waiting_to_solve:
                    finish_solve(future)
                else:
                    finish_recording(future)

    elapsed = perf_counter() - timer
    good = [row for row in results.values() if row["status"] == "success"]
    rgb_frames = sum(sum(row["recording"]["sample_count"]["rgb"].values()) for row in good)
    status = 0 if len(good) == len(jobs) else 1
    summary = {
        "numerical_threads": {name: os.environ.get(name) for name in thread_options},
        "schema_version": 1, "started": started, "finished": datetime.now(_TIMEZONE).isoformat(),
        "seconds": elapsed, "exit_code": status, "manifest": _describe_input(manifest, output),
        "version": {"python": sys.version.split()[0], "mujoco": mujoco.__version__, "numpy": np.__version__,
                    "scipy": scipy.__version__, "gl": os.getenv("MUJOCO_GL")},
        "command": command or ["terrasense", "record", relative_reference(manifest),
                    relative_reference(output), "--solve-workers", str(solve_workers), "--render-workers", str(render_workers)],
        "solve_workers": solve_workers, "render_workers": render_workers,
        "streams": list(streams), "requested_time_ms": frame_ms,
        "trajectory_solve_groups": len(trajectory_groups),
        "trajectory_reuse_candidates": sum(max(0, len(group) - 1) for group in trajectory_groups.values()),
        "trajectory_reused_episodes": sum(
            row.get("recording", {}).get("trajectory_reuse_mode") == "exact_reuse" for row in good),
        "completed_episodes": len(good), "rgb_frames": rgb_frames, "rgb_frames_per_second": rgb_frames / elapsed,
        "episodes": [{"id": job.episode_id, "status": results[job.episode_id]["status"], "record": relative_reference(
            (output_dirs[job.episode_id][1] / "episode.json") if results[job.episode_id]["status"] == "success"
            else (output_dirs[job.episode_id][0] / "failure.json"), output)} for job in jobs],
    }
    _dump_json(output / "run.json", summary)
    for key, result in results.items():
        if result["status"] == "fail":
            print(f"{key}: {result['error']}", file=sys.stderr)
    print(f"{len(good)}/{len(jobs)} episodes, {rgb_frames} RGB frames, {elapsed:.2f} s")
    return status
