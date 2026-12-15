"""Start the local TerraSense workbench server."""

from __future__ import annotations
import errno
import os
import shutil
import subprocess
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from uuid import uuid4
from TerraSense.platform_io import configure_rendering
from TerraSense.paths import PACKAGE_ROOT, workspace_directory, workbench_config_directory
from TerraSense.terrains.workbench_session import load_workbench_session, session_reference, session_resource


def open_workbench(url: str) -> None:
    try:
        browser = None
        if not os.environ.get("BROWSER") and shutil.which("xdg-mime"):
            try:
                association = subprocess.run(
                    ["xdg-mime", "query", "default", "x-scheme-handler/http"],
                    capture_output=True, text=True, timeout=2,
                ).stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                association = ""
            if association.lower() == "chatgpt.desktop":
                for name in ("firefox", "google-chrome", "chromium"):
                    try:
                        browser = webbrowser.get(name)
                        break
                    except webbrowser.Error:
                        continue
        if (browser or webbrowser.get()).open(url, new=2):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f"请在浏览器打开 {url}", file=sys.stderr, flush=True)


def run_terrain_viewer(
    config_path: Path | None, port: int | None, *, open_browser: bool = False, trajectory_path: Path | None = None,
    manifest: Path | None = None, episode_id: str | None = None
) -> None:
    configure_rendering()
    workspace = workspace_directory()
    config_dir = workbench_config_directory("terrain", workspace)
    session_default = workspace / ".terrasense/workbench.json"
    human_dir = os.getenv("TERRASENSE_HUMAN_MODEL_DIR") or workbench_config_directory("human", workspace)
    motion_path = os.getenv("TERRASENSE_WALK_CONFIG_PATH") or workbench_config_directory("motion", workspace) / "workbench_walk.json"
    os.environ.setdefault("XDG_CACHE_HOME", str(workspace / ".terrasense/cache"))
    from TerraSense.terrains.preview import (
        PreviewRenderer,
        TerrainPreview,
    )
    from TerraSense.models.workbench import HumanWorkbench

    session_path = workspace / Path(os.environ.get("TERRASENSE_SESSION_PATH", session_default)).expanduser()
    preview = TerrainPreview(config_path)
    human = HumanWorkbench(
        workspace / Path(human_dir),
        workspace / Path(motion_path),
        workspace,
    )
    job = None
    if config_path is None:
        from TerraSense.recording.episodes import read_episode_jobs
        from TerraSense.motion.trajectory_archive import find_trajectory

        previous = load_workbench_session(session_path, workspace) if manifest is None else None
        previous_manifest = session_resource(previous.manifest, workspace) if previous and previous.manifest else None
        if manifest is None:
            candidates = [workspace / "recording.jsonc", workspace / "recording.json", previous_manifest]
            manifest = next((path for path in candidates if path and path.is_file()), None)
        if manifest:
            manifest = manifest.resolve(strict=True)
            jobs = read_episode_jobs(manifest)
            if previous_manifest != manifest:
                previous = None
            selected_id = episode_id or (previous.episode_id if previous else None)
            job = next((item for item in jobs if item.episode_id == selected_id), jobs[0])
            if episode_id and job.episode_id != episode_id:
                raise ValueError(f"任务清单中找不到 {episode_id}。")
            links = {"terrain": job.terrain, "human": job.human, "walk": job.motion_preference, "sensors": job.sensors}
            sources = {key: session_reference(path, workspace) for key, path in links.items()}
            if previous and (previous.episode_id != job.episode_id or previous.inputs.get("sources") != sources):
                previous = None
            copies = previous.inputs.get("copies", {}) if previous else {}
            folder = workspace / ".terrasense" / "inputs" / f"{job.episode_id}-{uuid4().hex[:8]}"
            for key, path in links.items():
                if path.is_relative_to(workspace) and not path.is_relative_to(PACKAGE_ROOT):
                    continue
                saved = workspace / copies[key] if key in copies else None
                if saved is None or not saved.is_file():
                    saved = folder / key / path.name
                    saved.parent.mkdir(parents=True)
                    shutil.copyfile(path, saved)
                    copies[key] = saved.relative_to(workspace).as_posix()
                links[key] = saved
            task_terrain = links.pop("terrain")
            human.task_inputs = links
        if previous is not None:
            try:
                preview.restore_session(previous)
                human.sync_terrain(preview.scene)
                if previous.walk_config and previous.walk_config in human._panel_paths("walk"):
                    human._activate_walk_config(human._panel_paths("walk")[previous.walk_config])
                if previous.sensor_config and previous.sensor_config in human._panel_paths("sensors"):
                    human._activate_sensor_config(human._panel_paths("sensors")[previous.sensor_config])
                if previous.human_model_id:
                    human.load_model(previous.human_model_id, previous.human_focus)
                if previous.trajectory_path and trajectory_path is None and human.model is not None:
                    saved = session_resource(previous.trajectory_path, workspace)
                    if saved.is_file():
                        human.open_trajectory(saved)
                        human.edit({"action": "walk_seek", "time_s": min(previous.trajectory_time_s, float(human.trajectory.time_s[-1]))})
            except (OSError, ValueError, RuntimeError) as error:
                print(f"上次工作台的配置载入失败：{error}", file=sys.stderr, flush=True)
                previous = None
        if previous is None:
            config_path = task_terrain if job else config_dir / "terrain_preview.json"
            preview.open_config(config_path)
            human.sync_terrain(preview.scene)
            if job:
                human._activate_walk_config(human.task_inputs["walk"])
                human._activate_sensor_config(human.task_inputs["sensors"])
            human.load_model(human.task_inputs["human"].stem if job else "upper_body_pitch", "terrain")
            if trajectory_path is None:
                trajectory_path = job.trajectory if job and job.trajectory else find_trajectory(human.generation_conditions())
    if trajectory_path is not None:
        human.sync_terrain(preview.scene)
        if human.model is None:
            human.load_model("upper_body_pitch", "terrain")
        human.open_trajectory(trajectory_path)
    from functools import partial
    from TerraSense.ui.workbench_application import WorkbenchApplication
    from TerraSense.ui.workbench_http import WorkbenchRequestHandler

    render_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="terrasense-render")
    renderer = PreviewRenderer()
    app = WorkbenchApplication(preview, human, workspace, session_path, config_dir, render_worker, renderer)
    if job:
        app.episode_id = job.episode_id
        app.task_terrain = task_terrain
        app.task_manifest = session_reference(manifest, workspace)
        app.task_inputs = {"sources": sources, "copies": copies}
    handler = partial(WorkbenchRequestHandler, app=app)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8765 if port is None else port), handler)
    except OSError as error:
        if port is not None or error.errno != errno.EADDRINUSE:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    with server, render_worker:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"TerraSense  {url}", flush=True)
        if preview.scene is not None:
            print(f"配置文件  {preview.scene.config.path}", flush=True)
            if config_path is not None:
                app.remember_workbench()
        if open_browser:
            Thread(target=open_workbench, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        finally:
            render_worker.submit(renderer.close).result()
