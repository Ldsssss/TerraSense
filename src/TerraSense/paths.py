"""Locate installed resources and writable per-task state."""
from datetime import datetime
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4


PACKAGE_ROOT = Path(__file__).resolve().parent


def workspace_directory():
    return Path(os.environ.get("TERRASENSE_WORKSPACE", Path.cwd())).expanduser().resolve()


def new_recording_directory(workspace=None):
    """Resolve a checkout, its local installation, or a standalone wheel."""
    root = workspace if workspace is not None else workspace_directory()
    for project in (PACKAGE_ROOT.parents[1], Path(sys.prefix).parent):
        if (project / "pyproject.toml").is_file() and (project / "src/TerraSense").is_dir():
            root = project
            break
    batch = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    return root / "output" / batch


def log_directory(workspace=None):
    base = workspace if workspace is not None else workspace_directory()
    return Path(os.environ.get("TERRASENSE_LOG_DIR", base / "log")).expanduser().resolve()


def workbench_config_directory(kind, workspace=None):
    base = workspace if workspace is not None else workspace_directory()
    destination = base / ".terrasense" / "configs" / kind
    sources = {"terrain": "examples/terrains", "human": "models/human_7link",
               "motion": "motion/configs", "sensors": "sensors/configs"}
    if destination.is_dir():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as stage:
        staged = Path(stage) / kind
        staged.mkdir()
        for source in (PACKAGE_ROOT / sources[kind]).glob("*.json"):
            shutil.copyfile(source, staged / source.name)
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
    return destination


def configure_native_logging(workspace=None):
    """Route MuJoCo warnings to the task log for each simulation process."""
    import mujoco
    if mujoco.get_mju_user_warning() is not None:
        return
    def write_warning(message):
        directory = log_directory(workspace)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "mujoco.log").open("a", encoding="utf-8") as stream:
            print(message, file=stream)
    mujoco.set_mju_user_warning(write_warning)
