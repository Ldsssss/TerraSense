"""Record a snapshot of the open workbench using the batch recorder."""

import json
from threading import Lock, Thread

from TerraSense.paths import new_recording_directory
from TerraSense.platform_io import relative_reference
from TerraSense.recording.episodes import read_episode_jobs, record_batch
from TerraSense.recording.rendering import STREAMS, select_streams


class WorkbenchRecording:
    def __init__(self, workspace):
        self.workspace = workspace
        self.lock = Lock()
        self.status = {"status": "idle"}

    def describe(self):
        with self.lock:
            return {**self.status, "streams": STREAMS}

    def start(self, human, episode_id, only):
        selected = select_streams(only)
        if human.model is None or human.source_scene is None:
            raise ValueError("请先载入地形和人体配置。")
        with self.lock:
            if self.status["status"] == "running":
                raise ValueError("当前录制正在进行。")
            task = new_recording_directory(self.workspace)
            task.mkdir(parents=True)
            sources = human.source_configs()
            episode = {"id": episode_id}
            fields = {"terrain": "terrain_json", "human": "human_model_json",
                      "motion_preference": "motion_preference_json", "sensors": "sensor_config_json"}
            for field, key in fields.items():
                episode[field] = field + ".json"
                (task / episode[field]).write_text(json.dumps(sources[key], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if human.trajectory_path is not None:
                episode["trajectory"] = relative_reference(human.trajectory_path, task)
            manifest = task / "recording.json"
            manifest.write_text(json.dumps({"episodes": [episode]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self.status = {"status": "running", "phase": "prepare", "progress": 0, "remaining_s": None,
                           "elapsed_s": 0, "completed": 0, "total": 1, "episode_id": episode_id,
                           "directory": str(task), "path": str(task / episode_id / "episode.h5")}
            Thread(target=self._record, args=(manifest, episode_id, selected), name="terrasense-record").start()
        return self.describe()

    def _update(self, event):
        with self.lock:
            self.status.update(event)

    def _record(self, manifest, episode_id, selected):
        output = manifest.parent
        try:
            code = record_batch(manifest, output, read_episode_jobs(manifest), selected, self._update)
            if code:
                failure_path = output / f".{episode_id}.partial" / "failure.json"
                failure = json.loads(failure_path.read_text(encoding="utf-8"))
                raise RuntimeError(failure["error"])
            result = {"status": "success"}
        except Exception as error:
            result = {"status": "fail", "error": str(error)}
        with self.lock:
            self.status.update(result)
