"""Coordinate workbench generation, revision checks and session persistence."""

from __future__ import annotations
import sys
from dataclasses import replace
from threading import Lock
from TerraSense.terrains.workbench_session import save_workbench_session, session_reference
from TerraSense.terrains.preview import ConfigConflictError
from TerraSense.ui.generation_progress import GenerationProgress
from TerraSense.ui.workbench_recording import WorkbenchRecording


class WorkbenchApplication:
    def __init__(self, preview, human, workspace, session_path, config_dir, render_worker, renderer):
        self.preview = preview
        self.human = human
        self.workspace = workspace
        self.session_path = session_path
        self.config_dir = config_dir
        self.recycle_dir = session_path.parent / "deleted-configs"
        self.render_worker = render_worker
        self.renderer = renderer
        self.scene_lock = Lock()
        self.walk_generation_running = False
        self.progress = GenerationProgress()
        self.recording = WorkbenchRecording(workspace)
        self.episode_id = "walk"
        self.task_terrain = None
        self.task_manifest = ""
        self.task_inputs = {}

    def workbench_revision(self) -> str:
        return f"{self.preview.preview_revision}:{self.human.revision}:{self.preview.camera_revision}"

    def frame_revision(self) -> str:
        return f"{self.workbench_revision()}:{self.human.frame_index}"

    def require_frame(self, query: dict) -> str:
        revision = self.frame_revision()
        if "frame" in query and query["frame"][-1] != revision:
            raise ConfigConflictError("预览帧已更新，请重新读取。")
        return revision

    def describe_workbench(self, state: dict) -> dict:
        self.human.sync_terrain(self.preview.scene)
        details = self.human.describe(self.preview.preview_revision)
        details["walk"]["generating"] = self.walk_generation_running
        return state | details | {"workbench_revision": self.workbench_revision(), "frame_revision": self.frame_revision()}

    def generate_workbench_walk(self, payload: dict) -> dict:
        with self.scene_lock:
            if payload.get("editor_revision") != self.preview.preview_revision:
                raise ConfigConflictError("工作台已更新，请重新读取页面。")
            if self.walk_generation_running:
                raise ConfigConflictError("已有行走轨迹正在生成。")
            self.human.sync_terrain(self.preview.scene)
            self.walk_generation_running = True
            self.progress.begin()
            try:
                request = self.human.prepare_walk_generation()
            except BaseException:
                self.walk_generation_running = False
                self.progress.finish(False)
                raise
            if request is None:
                self.walk_generation_running = False
                self.progress.finish(True)
                return self.describe_workbench(self.preview.describe())
            self.progress.set_method(request.conditions["method_id"])
        try:
            result = request.solve(
                self.progress.update, phase_progress_callback=self.progress.update_phase,
            )
            with self.scene_lock:
                if not self.human.use_generated_walk(request, result):
                    raise ConfigConflictError("求解期间人体、地形或行走参数已改变，请按当前配置重新生成。")
                self.walk_generation_running = False
                self.progress.finish(True)
                return self.describe_workbench(self.preview.describe())
        except BaseException:
            with self.scene_lock:
                self.walk_generation_running = False
            self.progress.finish(False)
            raise

    def remember_workbench(self) -> None:
        state = self.preview.session_state()
        if state is not None:
            try:
                path = self.human.trajectory_path
                trajectory = session_reference(path, self.workspace) if path else ""
                save_workbench_session(self.session_path, self.workspace, replace(
                    state, human_model_id=self.human.model_id, human_focus=self.human.focus,
                    walk_config=self.human.walk_path.stem, sensor_config=self.human.sensor_config_path.stem,
                    trajectory_path=trajectory, manifest=self.task_manifest, episode_id=self.episode_id,
                    inputs=self.task_inputs,
                    trajectory_time_s=float(self.human.trajectory.time_s[self.human.frame_index]) if self.human.trajectory is not None else 0.0,
                ))
            except (OSError, ValueError) as error:
                print(f"工作台状态写入失败：{error}", file=sys.stderr, flush=True)
