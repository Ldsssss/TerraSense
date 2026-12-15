"""Motion conditions and portable, observation-independent NPZ trajectories."""

from dataclasses import dataclass
from functools import lru_cache
import json
import shutil
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from uuid import uuid4

import mujoco
import numpy as np
import osqp
import scipy

from TerraSense.paths import PACKAGE_ROOT, workspace_directory
from TerraSense.models.human_7link.model import DEFAULT_ASIS_MIDPOINT_M

from .course_pose import WORKBENCH_SOLVER_VERSION, workbench_parameters
from .segment_motion import SEGMENT_FIELDS, resolve_motion


def route_geometry(values):
    segments = []
    for row in values["segments"]:
        params = dict(row["params"])
        if row["terrain"] != "LG":
            params.setdefault("landing_length_m", 0.0)
        segments.append({key: row[key] for key in ("segment_id", "terrain", "gap_m")} | {"params": params})
    return {"origin_m": values["origin_m"], "segments": segments}


def motion_conditions(sources):
    return resolve_motion_conditions(sources)[0]


def resolve_motion_conditions(sources):
    terrain = sources["terrain_json"]
    human = {"pelvis_asis_midpoint_m": list(DEFAULT_ASIS_MIDPOINT_M)} | sources["human_model_json"]
    motion = sources["motion_preference_json"]
    parameters, targets = resolve_motion(SimpleNamespace(values=terrain), motion)
    parameters = workbench_parameters(parameters, targets)
    return {
        "route": route_geometry(terrain),
        "human": {key: value for key, value in human.items() if key not in ("label", "source")},
        "method_id": motion["method_id"], "parameters": parameters,
        "segments": [{key: row[key] for key in ("segment_id", "gait_pattern", "individual", "rate_limits", *SEGMENT_FIELDS)}
                     for row in targets],
        "solver": WORKBENCH_SOLVER_VERSION,
        "versions": {"mujoco": mujoco.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "osqp": osqp.__version__},
    }, targets


def trajectory_directory():
    return Path(os.getenv("TERRASENSE_TRAJECTORY_DIR", workspace_directory() / ".terrasense" / "trajectories")).resolve()


def example_directory():
    return PACKAGE_ROOT / "examples" / "trajectories"


def read_archive_header(archive, *, explicit=False):
    """Read current self-contained archives. Dataset examples require explicit selection."""
    if not {"trajectory_id", "source_configs", "motion_conditions"} <= set(archive.files):
        if explicit:
            raise ValueError("NPZ 缺少轨迹标识、来源或运动条件。")
        return None
    if "replay_conditions" in archive:
        if not explicit:
            return None
        return json.loads(archive["replay_conditions"].item())
    return json.loads(archive["motion_conditions"].item())


@lru_cache(maxsize=1)
def _packaged_trajectories():
    examples = example_directory()
    paths = sorted(examples.glob("*.npz"))
    entries = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            entries.append((read_archive_header(archive), path))
    return entries


def iter_trajectories(directory=None):
    for path in sorted(Path(directory or trajectory_directory()).glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            saved = read_archive_header(archive)
            if saved is not None:
                yield saved, path
    yield from _packaged_trajectories()


def find_trajectory(conditions, directory=None):
    return next((path for saved, path in iter_trajectories(directory) if saved == conditions), None)


@dataclass
class ReplayTrajectory:
    time_s: np.ndarray
    qpos: np.ndarray
    segment_indices: np.ndarray
    path: Path
    trajectory_id: str


def load_trajectory(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        times = archive["time_s"]
        return ReplayTrajectory(times - times[0], archive["qpos"],
                                archive["segment_indices"], path, str(archive["trajectory_id"].item()))


def publish_trajectory(source):
    folder = trajectory_directory()
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, prefix=".publish-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with Path(source).open("rb") as input_file:
                shutil.copyfileobj(input_file, stream)
            stream.close()
            with np.load(temporary, allow_pickle=False) as archive:
                identifier = str(archive["trajectory_id"].item())
            destination = folder / f"{identifier}.npz"
            os.replace(temporary, destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)


def save_trajectory(path, trajectory, sources, conditions=None):
    """Publish the complete archive in one rename, including its readable motion conditions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = {key: getattr(trajectory, key) for key in (
        "time_s", "qpos", "foot_targets_m", "foot_target_rotations", "foot_contact",
        "foot_anchor_names", "foot_anchor_targets_m", "pelvis_targets_m",
        "segment_indices", "liftoff_s", "touchdown_s", "landing_side",
    )}
    fields.update(source_configs=np.asarray(json.dumps(sources, ensure_ascii=False)),
                  motion_conditions=np.asarray(json.dumps(conditions or motion_conditions(sources), ensure_ascii=False)),
                  trajectory_id=np.asarray(path.stem if path.name != "trajectory.npz" else uuid4().hex))
    with NamedTemporaryFile(dir=path.parent, prefix=".trajectory-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **fields)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return path
