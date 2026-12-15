"""Write and validate one multimodal TerraSense episode per HDF5 file."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import zlib

import h5py
import numpy as np

from .rendering import STREAMS, RIGS

DATASET_NAME = "TerraSense"


_UTF8 = h5py.string_dtype(encoding="utf-8")
_COMPRESSION = "gzip"
_COMPRESSION_LEVEL = 1
_SMALL_ARRAY_CHUNK_FRAMES = 256


def _chunk_shape(shape: tuple[int, ...], *, one_frame: bool = False) -> tuple[int, ...] | None:
    if not shape or shape[0] == 0:
        return None
    rows = 1 if one_frame else min(shape[0], _SMALL_ARRAY_CHUNK_FRAMES)
    return (rows, *shape[1:])


def _create_array(group, name: str, shape: tuple[int, ...], dtype, *, one_frame: bool = False):
    chunks = _chunk_shape(shape, one_frame=one_frame)
    options = {}
    if chunks is not None:
        options = {"chunks": chunks, "compression": _COMPRESSION,
                   "compression_opts": _COMPRESSION_LEVEL}
        if np.dtype(dtype).kind in "biuf":
            options["shuffle"] = True
    return group.create_dataset(name, shape=shape, dtype=dtype, **options)


def _write_text(group, name: str, value: str) -> None:
    group.create_dataset(name, data=value, dtype=_UTF8)


def _compress_frame(frame):
    """Use the dataset's shuffle + DEFLATE filters for a single frame chunk."""
    data = np.ascontiguousarray(frame)
    if data.itemsize > 1:
        data = np.ascontiguousarray(data.view(np.uint8).reshape(-1, data.itemsize).T)
    return zlib.compress(data, _COMPRESSION_LEVEL)


class EpisodeHdf5Writer:
    """Stream RGB/depth frames into a protocol-shaped single-episode file."""

    def __init__(self, path: Path, header: dict, clocks: dict, resolution_px: tuple[int, int]):
        self.path = Path(path)
        self.file = h5py.File(self.path, "w", libver="latest")
        self.closed = False
        self.pending = deque()
        self.compressor = None
        width, height = resolution_px
        imu_clocks = clocks["imu"]

        header_group = self.file.create_group("header")
        _write_text(header_group, "episode_id", header["episode_id"])
        _write_text(header_group, "dataset_name", header["dataset_name"])
        header_group.create_dataset("length_s", data=np.float64(header["length_s"]))
        configs = header_group.create_group("configs")
        for name, value in header["configs"].items():
            _write_text(configs, name, value)
        _write_text(header_group, "trajectory_cache_id", header["trajectory_cache_id"])
        _write_text(header_group, "trajectory_reuse_mode", header["trajectory_reuse_mode"])

        calibration = header_group.create_group("calibration")
        calibration.create_dataset("camera_intrinsics_px", data=np.asarray(
            header["camera_intrinsics_px"], dtype=np.float64))
        calibration.create_dataset("rgb_fovy_deg", data=np.float64(header["rgb_fovy_deg"]))
        calibration.create_dataset("physics_step_s", data=np.float64(header["physics_step_s"]))

        data_group = self.file.create_group("data")
        groups = {name: data_group.create_group(name) for name, members in clocks.items() if members}
        self.rgb, self.depth, self.tof, self.imu = (groups.get(name) for name in ("rgb", "depth", "tof", "imu"))
        _write_text(header_group, "streams", json.dumps(header["streams"]))
        if "imu_label_footprint" in header:
            _write_text(header_group, "imu_label_footprint", header["imu_label_footprint"])
        if "frame_time_ms" in header:
            for name in ("requested_time_ms", "frame_time_ms", "physics_step_index"):
                header_group.create_dataset(name, data=header[name])

        for rig, clock in clocks["rgb"].items():
            rgb = self.rgb.create_group(rig)
            self._write_clock(rgb, clock)
            _create_array(rgb, "image", (len(clock), height, width, 3), np.uint8, one_frame=True)
            self._create_stream_fields(rgb, len(clock), camera=True)

        for rig, clock in clocks["depth"].items():
            depth = self.depth.create_group(rig)
            self._write_clock(depth, clock)
            _create_array(depth, "z_m", (len(clock), height, width), np.float32, one_frame=True)
            if rig not in clocks["rgb"]:
                self._create_stream_fields(depth, len(clock))

        for rig, clock in clocks["tof"].items():
            tof = self.tof.create_group(rig)
            self._write_clock(tof, clock)
            count = len(clock)
            for name, shape in (("distance_m", (count,)), ("position_world_m", (count, 3)),
                                ("direction_world", (count, 3))):
                _create_array(tof, name, shape, np.float32)
            self._create_stream_fields(tof, count)

        self.imu_values = {}
        self.imu_terrain = {}
        self.imu_segment = {}
        for mount, clock in imu_clocks.items():
            stream = self.imu.create_group(mount)
            self._write_clock(stream, np.asarray(clock, dtype=np.float64))
            count = len(clock)
            self.imu_values[mount] = stream.create_dataset(
                "values", shape=(count, 9), dtype=np.float32,
                **self._array_options((count, 9)))
            self.imu_terrain[mount] = stream.create_dataset(
                "terrain_type", shape=(count,), dtype=_UTF8,
                **self._array_options((count,)))
            self.imu_segment[mount] = stream.create_dataset(
                "segment_id", shape=(count,), dtype=np.int64,
                **self._array_options((count,)))

    @staticmethod
    def _array_options(shape: tuple[int, ...]) -> dict:
        chunks = _chunk_shape(shape)
        if chunks is None:
            return {}
        return {"chunks": chunks, "compression": _COMPRESSION,
                "compression_opts": _COMPRESSION_LEVEL}

    @staticmethod
    def _write_clock(group, clock: np.ndarray) -> None:
        group.create_dataset("frame_index", data=np.arange(len(clock), dtype=np.uint64),
                             **EpisodeHdf5Writer._array_options((len(clock),)))
        group.create_dataset("time_s", data=clock, **EpisodeHdf5Writer._array_options((len(clock),)))

    def _create_stream_fields(self, group, count: int, *, camera: bool = False) -> None:
        group.create_dataset("terrain_type", shape=(count,), dtype=_UTF8,
                             **self._array_options((count,)))
        group.create_dataset("segment_id", shape=(count,), dtype=np.int64,
                             **self._array_options((count,)))
        if camera:
            group.create_dataset("position_world_m", shape=(count, 3), dtype=np.float32,
                                 **self._array_options((count, 3)))
            group.create_dataset("rotation_world_from_optical_camera", shape=(count, 3, 3),
                                 dtype=np.float32, **self._array_options((count, 3, 3)))

    def _flush_frame(self):
        dataset, index, compressed = self.pending.popleft()
        dataset.id.write_direct_chunk((index,) + (0,) * (dataset.ndim - 1), compressed.result())

    def _write_frame(self, dataset, index, frame):
        # Only the recorder touches HDF5. Two compressors share a bounded queue.
        if dataset.shape[0] == 1:
            dataset[index] = frame
            return
        if self.compressor is None:
            self.compressor = ThreadPoolExecutor(max_workers=2)
        if len(self.pending) == 4:
            self._flush_frame()
        self.pending.append((dataset, index, self.compressor.submit(_compress_frame, frame)))

    def write_rgb(self, rig_id: str, index: int, image: np.ndarray, position_world_m: np.ndarray,
                  rotation_world_from_optical_camera: np.ndarray, terrain_type: str,
                  segment_id: int) -> None:
        stream = self.rgb[rig_id]
        self._write_frame(stream["image"], index, np.asarray(image, dtype=np.uint8))
        stream["position_world_m"][index] = position_world_m
        stream["rotation_world_from_optical_camera"][index] = rotation_world_from_optical_camera
        stream["terrain_type"][index] = terrain_type
        stream["segment_id"][index] = segment_id

    def write_depth(self, rig_id: str, index: int, depth_z_m: np.ndarray, label=None) -> None:
        stream = self.depth[rig_id]
        self._write_frame(stream["z_m"], index, np.asarray(depth_z_m, dtype=np.float32))
        if label is not None and "terrain_type" in stream:
            stream["terrain_type"][index], stream["segment_id"][index] = label

    def write_tof(self, rig_id: str, index: int, distance_m: float, position_world_m: np.ndarray,
                  direction_world: np.ndarray, terrain_type: str, segment_id: int) -> None:
        stream = self.tof[rig_id]
        stream["distance_m"][index] = np.float32(distance_m)
        stream["position_world_m"][index] = position_world_m
        stream["direction_world"][index] = direction_world
        stream["terrain_type"][index] = terrain_type
        stream["segment_id"][index] = segment_id

    def write_imu(self, mount: str, values: np.ndarray, terrain_types, segment_ids) -> None:
        self.imu_values[mount][:] = values
        self.imu_terrain[mount][:] = terrain_types
        self.imu_segment[mount][:] = segment_ids

    def close(self) -> None:
        if not self.closed:
            try:
                while self.pending:
                    self._flush_frame()
            finally:
                if self.compressor is not None:
                    self.compressor.shutdown()
                self.file.close()
                self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def validate_episode_hdf5(path: Path) -> dict:
    """Check protocol hierarchy, shapes, frame indexes, and time axes."""
    with h5py.File(path, "r") as episode:
        required = (
            "header/episode_id", "header/streams", "header/dataset_name", "header/length_s",
            "header/configs/terrain_json", "header/configs/human_model_json",
            "header/configs/motion_preference_json", "header/configs/sensor_config_json",
            "header/trajectory_cache_id", "header/trajectory_reuse_mode",
            "header/calibration/camera_intrinsics_px",
            "header/calibration/rgb_fovy_deg", "header/calibration/physics_step_s",
        )
        missing = [name for name in required if name not in episode]
        if missing:
            raise ValueError(f"HDF5 episode 缺少协议字段: {', '.join(missing)}")
        if episode["header/dataset_name"].asstr()[()] != DATASET_NAME:
            raise ValueError(f"HDF5 dataset_name 须为 {DATASET_NAME}。")
        from TerraSense.models.human_7link.model import read_human_config
        from TerraSense.motion.segment_motion import validate_motion_preference
        from TerraSense.sensors.config import validate_sensor_document
        from TerraSense.terrains.config import _validate_course_config
        validators = {
            "terrain_json": _validate_course_config,
            "human_model_json": lambda value: read_human_config(values=value),
            "motion_preference_json": validate_motion_preference,
            "sensor_config_json": validate_sensor_document,
        }
        for name in validators:
            config = json.loads(episode[f"header/configs/{name}"].asstr()[()])
            if not isinstance(config, dict):
                raise ValueError(f"HDF5 {name} 须为对象。")
            validators[name](config)
        length_s = float(episode["header/length_s"][()])
        if not np.isfinite(length_s) or length_s <= 0:
            raise ValueError("HDF5 episode length_s 须为有限正数。")
        streams = []
        rgb_frames = {}
        tof_frames = {}
        names = json.loads(episode["header/streams"].asstr()[()])
        if not isinstance(names, list) or not names or any(name not in STREAMS for name in names):
            raise ValueError("HDF5 streams 须列出实际录制的数据流。")
        selected = set(names)
        if len(names) != len(selected):
            raise ValueError("HDF5 streams 包含重复项。")
        actual = set()
        for modality, group in episode["data"].items():
            for mount, stream in group.items():
                key = f"imu.{mount}" if modality == "imu" else f"{mount}.{modality}"
                actual.add(key)
                streams.append(stream)
                if modality == "rgb":
                    rgb_frames[mount] = len(stream["time_s"])
                if modality == "tof":
                    tof_frames[mount] = len(stream["time_s"])
        if selected != actual:
            raise ValueError("HDF5 数据组与选择的传感器不符")
        for rig in RIGS:
            if {f"{rig}.rgb", f"{rig}.depth"} <= selected:
                rgb, depth = episode[f"data/rgb/{rig}"], episode[f"data/depth/{rig}"]
                if not all(np.array_equal(rgb[k], depth[k]) for k in ("time_s", "frame_index")):
                    raise ValueError(f"{rig} RGB/depth 时间轴须相同。")
        for stream in streams:
            if stream["time_s"].dtype != np.float64 or stream["frame_index"].dtype != np.uint64:
                raise ValueError(f"HDF5 时钟或索引类型无效: {stream.name}")
            clock = np.asarray(stream["time_s"])
            frame_index = np.asarray(stream["frame_index"])
            if (clock.ndim != 1 or not len(clock) or not np.isfinite(clock).all()
                    or np.any(np.diff(clock) <= 0) or np.any(clock < 0)
                    or np.any(clock > length_s + 1e-9)
                    or not np.array_equal(frame_index, np.arange(len(clock), dtype=np.uint64))):
                raise ValueError(f"HDF5 时间轴或 frame_index 无效: {stream.name}")
            modality = stream.name.split("/")[-2] if stream.name.count("/") >= 3 else "imu"
            if modality == "rgb":
                count = len(clock)
                expected = {"image": (count, 480, 640, 3),
                            "terrain_type": (count,), "segment_id": (count,),
                            "position_world_m": (count, 3),
                            "rotation_world_from_optical_camera": (count, 3, 3)}
            elif modality == "depth":
                expected = {"z_m": (len(clock), 480, 640)}
                mount = stream.name.rsplit("/", 1)[1]
                if f"{mount}.rgb" not in selected:
                    expected.update(terrain_type=(len(clock),), segment_id=(len(clock),))
            elif modality == "tof":
                count = len(clock)
                expected = {"distance_m": (count,), "terrain_type": (count,),
                            "segment_id": (count,), "position_world_m": (count, 3),
                            "direction_world": (count, 3)}
            else:
                count = len(clock)
                expected = {"values": (count, 9), "terrain_type": (count,), "segment_id": (count,)}
            for name, shape in expected.items():
                if name not in stream or stream[name].shape != shape:
                    raise ValueError(f"HDF5 数据形状不符合协议: {stream.name}/{name}")
            if "valid" in stream:
                raise ValueError(f"HDF5 数据组不保存 valid 标记: {stream.name}")
            if "terrain_type" in stream:
                labels = stream["terrain_type"].asstr()[:]
                if any(label not in {"LG", "RA", "RD", "SA", "SD", "ENV", "OTHER", "NONE"} for label in labels):
                    raise ValueError(f"HDF5 地形标签无效: {stream.name}/terrain_type")
                segment_ids = np.asarray(stream["segment_id"])
                if np.any(segment_ids[np.isin(labels, ("ENV", "OTHER", "NONE"))] != -1):
                    raise ValueError(f"ENV、OTHER 和 NONE 的段号须为 -1: {stream.name}/segment_id")
                if segment_ids.dtype != np.int64:
                    raise ValueError(f"HDF5 segment_id 须为整数: {stream.name}/segment_id")
            for name, dataset in stream.items():
                if dataset.ndim > 0 and dataset.shape[0] > 0:
                    if dataset.compression != _COMPRESSION or dataset.compression_opts != _COMPRESSION_LEVEL:
                        raise ValueError(f"HDF5 样本数组须使用 gzip level 1: {dataset.name}")
            if "header/frame_time_ms" in episode:
                if len(clock) != 1 or not np.isclose(clock[0] * 1000, episode["header/frame_time_ms"][()]):
                    raise ValueError(f"单帧时间与物理步不一致 {stream.name}")
            if modality in ("rgb", "depth"):
                dataset = stream["image" if modality == "rgb" else "z_m"]
                if dataset.chunks != (1, *dataset.shape[1:]):
                    raise ValueError(f"图像应按单帧分块 {dataset.name}")
        return {"episode_id": episode["header/episode_id"].asstr()[()],
                "length_s": length_s, "rgb_frames": rgb_frames,
                "tof_frames": tof_frames,
                "imu_mounts": len(episode.get("data/imu", ()))}
