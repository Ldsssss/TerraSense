"""Workbench model, motion and sensor configuration files."""

from __future__ import annotations
import json
from pathlib import Path
from uuid import uuid4
from TerraSense.configuration import parse_json_object
from TerraSense.motion.segment_motion import validate_motion_preference
from TerraSense.sensors.config import validate_sensor_document
from TerraSense.configuration import read_config_file
from TerraSense.terrains.config import (
    lock_config_directory,
    read_config_snapshot,
    save_json_config,
)


class WorkbenchConfigs:
    """Manage selectable files and persist edits for the three configuration panels."""

    def available_models(self) -> dict[str, Path]:
        return self._panel_paths("human")

    def _panel_paths(self, panel: str) -> dict[str, Path]:
        directories = {
            "human": self.model_dir,
            "walk": self.walk_dir,
            "sensors": self.sensor_dir,
        }
        directory = directories.get(panel)
        if directory is None:
            raise ValueError("配置类型须为 human、walk 或 sensors。")
        paths = {
            path.stem: path.resolve()
            for path in sorted(directory.glob("*.json*"))
            if path.suffix.lower() in (".json", ".jsonc") and path.is_file() and path.resolve().parent == directory
        }
        task_path = self.task_inputs.get(panel)
        if task_path is not None:
            paths[task_path.stem] = task_path
        return paths

    @staticmethod
    def _config_name(value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("请输入配置名称。")
        name = value.strip()
        if Path(name).suffix.lower() in (".json", ".jsonc"):
            name = Path(name).stem.rstrip()
        if (name in ("", ".", "..") or "/" in name or "\\" in name
                or any(ord(character) < 32 for character in name)):
            raise ValueError("配置名称须为单个文件名。")
        return name

    def _active_panel_config(self, panel: str) -> str:
        if panel == "human":
            return self.model_id
        if panel == "walk":
            return self.walk_path.stem
        if panel == "sensors":
            return self.sensor_config_path.stem
        raise ValueError("配置类型无效。")

    def panel_config_state(self) -> dict:
        result = {}
        for panel in ("human", "walk", "sensors"):
            paths = self._panel_paths(panel)
            active = self._active_panel_config(panel)
            linked = active in paths and paths[active] == self.task_inputs.get(panel)
            result[panel] = {
                "can_rename": active in paths and not linked,
                "active": active,
                "path": self._label(paths[active]) if active in paths else "",
                "can_delete": active in paths and len(paths) > 1 and not linked,
                "configs": [{"id": name, "label": name} for name in paths],
            }
        return result

    def _activate_walk_config(self, path: Path) -> None:
        raw, file_revision = read_config_snapshot(path)
        values = parse_json_object(raw)
        parameters = validate_motion_preference(values)
        self.method_id = values["method_id"]
        self.walk_file_revision = file_revision
        self.walk_path, self.walk_snapshot, self.parameters = path.resolve(), raw, parameters
        self._clear_trajectory()
        self.revision += 1

    def _activate_sensor_config(self, path: Path) -> None:
        raw, file_revision = read_config_snapshot(path)
        document = validate_sensor_document(parse_json_object(raw))
        sensors = document["sensors"]
        self.sensor_config_path = path.resolve()
        self.sensor_file_revision = file_revision
        self.sensor_snapshot = raw
        self.sensor_document = document
        self.sensor_config = sensors
        if self.source_scene is not None and self.model_config is not None:
            self._rebuild_sensor_dependent_model()
        self.revision += 1

    def panel_config_action(self, payload: dict, recycle_dir: Path) -> None:
        panel = payload.get("panel")
        operation = payload.get("operation")
        paths = self._panel_paths(panel)
        active = self._active_panel_config(panel)
        directory = {"human": self.model_dir, "walk": self.walk_dir,
                     "sensors": self.sensor_dir}[panel]
        if operation in ("rename", "delete") and paths.get(active) == self.task_inputs.get(panel) and active in paths:
            raise ValueError("任务清单引用此配置，可新建副本后改名。")
        if operation in ("new", "rename"):
            name = self._config_name(payload.get("name"))
            suffix = paths[active].suffix if active in paths else ".json"
            destination = directory / f"{name}{suffix}"
            if operation == "new":
                if name in paths or destination.exists():
                    raise FileExistsError(f"配置已存在：{name}")
                if active not in paths:
                    raise ValueError("请先加载该类型的配置，再新建副本。")
                source_path = paths[active]
                if panel == "sensors":
                    content = json.loads(json.dumps(self.sensor_document))
                    content["label"] = name
                else:
                    content = read_config_file(source_path)
                save_json_config(destination, content, create=True)
                if panel == "human":
                    self.model_id = name
                    self.model_snapshot, self.model_file_revision = read_config_snapshot(destination)
                elif panel == "walk":
                    self._activate_walk_config(destination)
                else:
                    self._activate_sensor_config(destination)
                return
            if active not in paths:
                raise ValueError("当前没有可重命名的配置。")
            source_path = paths[active]
            if destination.exists() and destination.resolve() != source_path.resolve():
                raise FileExistsError(f"配置已存在：{name}")
            if destination.resolve() == source_path.resolve():
                return
            with lock_config_directory(source_path):
                source_path.rename(destination)
            if panel == "human":
                self.model_id = name
            elif panel == "walk":
                self.walk_path = destination.resolve()
                self.walk_snapshot, self.walk_file_revision = read_config_snapshot(destination)
            else:
                self.sensor_config_path = destination.resolve()
                self.sensor_snapshot, self.sensor_file_revision = read_config_snapshot(destination)
            return
        if operation == "load":
            name = self._config_name(payload.get("config_id"))
            path = paths.get(name)
            if path is None:
                raise ValueError("所选配置文件不存在。")
            if panel == "human":
                self.load_model(name)
            elif panel == "walk":
                self._activate_walk_config(path)
            else:
                self._activate_sensor_config(path)
            return
        if operation == "delete":
            path = paths.get(active)
            if path is None:
                raise ValueError("当前没有可删除的配置。")
            if len(paths) <= 1:
                raise ValueError("请先为此面板新建另一份配置，再删除最后一份。")
            target = recycle_dir / panel / uuid4().hex / path.name
            target.parent.mkdir(parents=True, exist_ok=False)
            with lock_config_directory(path):
                path.rename(target)
            remaining = self._panel_paths(panel)
            if panel == "human":
                self.load_model(next(iter(remaining)) if remaining else "")
            elif panel == "walk":
                self._activate_walk_config(remaining[next(iter(remaining))])
            else:
                self._activate_sensor_config(remaining[next(iter(remaining))])
            return
        raise ValueError("配置操作须为 new、load、rename 或 delete。")

    def _label(self, path: Path) -> str:
        if path.is_relative_to(self.project_root):
            return path.relative_to(self.project_root).as_posix()
        return path.name
