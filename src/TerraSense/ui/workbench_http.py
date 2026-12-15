"""Serve the local HTTP interface for scenes, configuration and sensor observations."""

from __future__ import annotations
import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from TerraSense.platform_io import relative_reference
from TerraSense.configuration import parse_json_object
from TerraSense.paths import PACKAGE_ROOT
from TerraSense.motion.walk_errors import WalkGenerationError, describe_walk_failure
from TerraSense.terrains.preview import ConfigConflictError, build_terrain_camera


MATERIAL_LIBRARY = PACKAGE_ROOT / "assets/materials/library.json"
UI_DIR = PACKAGE_ROOT / "ui/terrain_preview"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/localization.js": ("localization.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/recording.js": ("recording.js", "text/javascript; charset=utf-8"),
    "/sensor-dock.js": ("sensor-dock.js", "text/javascript; charset=utf-8"),
    "/locales/localized_text.json": ("locales/localized_text.json", "application/json; charset=utf-8"),
}
CAMERA_PARAMS = {
    "azimuth": (60.0, -360.0, 360.0),
    "elevation": (-32.0, -89.0, 89.0),
    "distance_scale": (1.0, 0.4, 4.0),
    "pan_x": (0.0, -50.0, 50.0),
    "pan_y": (0.0, -50.0, 50.0),
    "pan_z": (0.0, -50.0, 50.0),
}


class WorkbenchRequestHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, app, **kwargs):
        self.app = app
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: object) -> None:
        if args and len(args) > 1 and str(args[1]).startswith("5"):
            super().log_message(format, *args)

    def send_content(self, status: HTTPStatus, content: bytes, content_type: str, *, frame=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if frame is not None:
            self.send_header("X-TerraSense-Frame", frame)
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            return

    def send_json(self, status: HTTPStatus, value: dict) -> None:
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_content(status, payload, "application/json; charset=utf-8")

    def send_state(self, state: dict) -> None:
        path = Path(state["config_path"]) if state["config_path"] is not None else None
        label = Path(relative_reference(path, self.app.workspace)).with_suffix("").as_posix() if path else None
        can_delete = (path is not None and path.suffix.lower() in (".json", ".jsonc")
                      and path.is_relative_to(self.app.config_dir.resolve()))
        self.send_json(HTTPStatus.OK, state | {
            "config_label": label,
            "config_name": path.stem if path else None,
            "can_delete_config": can_delete,
        })

    def request_is_local(self) -> bool:
        address = self.headers.get("Host")
        port_number = self.server.server_address[1]
        origins = {f"127.0.0.1:{port_number}", f"localhost:{port_number}"}
        origin = self.headers.get("Origin")
        if address in origins and (origin is None or origin == f"http://{address}"):
            return True
        self.send_json(HTTPStatus.FORBIDDEN, {"error": "请从本机预览地址访问。"})
        return False

    def read_request_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= 65_536:
            raise ValueError("请求正文的长度须在 1 至 65536 字节之间。")
        if self.headers.get_content_type() != "application/json":
            raise ValueError("请求须使用 application/json。")
        return parse_json_object(self.rfile.read(length))

    def do_GET(self) -> None:
        if not self.request_is_local():
            return
        try:
            url = urlsplit(self.path)
            if url.path in STATIC_FILES:
                name, content_type = STATIC_FILES[url.path]
                self.send_content(HTTPStatus.OK, (UI_DIR / name).read_bytes(), content_type)
            elif url.path == "/api/configs":
                directory = self.app.config_dir.relative_to(self.app.workspace).as_posix()
                configs = [
                    {"path": path.relative_to(self.app.workspace).as_posix(),
                     "label": path.relative_to(self.app.config_dir).with_suffix("").as_posix()}
                    for path in sorted(self.app.config_dir.rglob("*"))
                    if path.suffix.lower() in (".json", ".jsonc") and path.is_file()
                ]
                linked = self.app.task_terrain
                if linked and not linked.is_relative_to(self.app.config_dir):
                    configs.insert(0, {"label": linked.stem, "path": relative_reference(linked, self.app.workspace)})
                self.send_json(HTTPStatus.OK, {
                    "paths": [config["path"] for config in configs],
                    "configs": configs,
                    "directory": directory,
                })
            elif url.path == "/api/recording":
                self.send_json(HTTPStatus.OK, self.app.recording.describe())
            elif url.path == "/api/generation-status":
                self.send_json(HTTPStatus.OK, self.app.progress.describe())
            elif url.path == "/api/state":
                with self.app.scene_lock:
                    state = self.app.describe_workbench(self.app.preview.describe())
                self.send_state(state)
            elif url.path == "/api/playback":
                query = parse_qs(url.query)
                with self.app.scene_lock:
                    self.app.human.advance_playback()
                    playback = {
                        "workbench_revision": self.app.workbench_revision(), "frame_revision": self.app.frame_revision(),
                        "generating": self.app.walk_generation_running, "trajectory": self.app.human.describe_playback(),
                        "sensor_target_distances": self.app.human.sensor_target_distances(),
                    }
                    if query.get("pose") == ["1"]:
                        playback["pose_controls"] = self.app.human.describe_pose_controls()
                self.send_json(HTTPStatus.OK, playback)
            elif url.path == "/api/materials/preview":
                query = parse_qs(url.query)
                with self.app.scene_lock:
                    scene = self.app.preview.current_render_scene(query.get("revision", [""])[-1])
                    material = scene.config.materials.get(query.get("material_id", [""])[-1])
                    texture = material.texture_file if material is not None else None
                    frame = texture.read_bytes() if texture is not None else None
                if frame is None:
                    self.send_json(HTTPStatus.NOT_FOUND, {"error": "此材质使用程序预览或纯色。"})
                else:
                    self.send_content(HTTPStatus.OK, frame, "image/png")
            elif url.path == "/api/sensors/chart":
                from TerraSense.sensors.charts import render_sensor_chart
                query = parse_qs(url.query)
                with self.app.scene_lock:
                    chart = render_sensor_chart(
                        self.app.human, query.get("kind", ["imu"])[-1],
                        rig=query.get("rig", ["both"])[-1],
                        left=query.get("left", ["thigh"])[-1], right=query.get("right", ["thigh"])[-1],
                        waist=query.get("waist", ["0"])[-1] == "1",
                    )
                self.send_content(HTTPStatus.OK, chart, "image/svg+xml")
            elif url.path == "/api/sensors/imu":
                with self.app.scene_lock:
                    if self.app.preview.scene is None:
                        raise ValueError("请先加载地形配置。")
                    curves = self.app.human.imu_curves(self.app.human.sensor_config)
                self.send_json(HTTPStatus.OK, curves)
            elif url.path == "/api/sensors/tof":
                with self.app.scene_lock:
                    if self.app.preview.scene is None:
                        raise ValueError("请先加载地形配置。")
                    curve = self.app.human.tof_curve(self.app.human.sensor_config)
                self.send_json(HTTPStatus.OK, curve)
            elif url.path == "/api/sensors/rgb":
                query = parse_qs(url.query, keep_blank_values=True)
                rig_id = query.get("rig", ["knee"])[-1]
                mode = query.get("mode", ["rgb"])[-1]
                if rig_id not in ("waist", "knee") or mode not in ("rgb", "depth"):
                    raise ValueError("传感器预览须选择 waist/knee 与 rgb/depth。")
                with self.app.scene_lock:
                    if self.app.preview.scene is None:
                        raise ValueError("请先加载地形配置。")
                    frame = self.app.require_frame(query)
                    camera = self.app.human.build_rgb_camera(rig_id)
                    model, qpos = self.app.human.model, self.app.human.data.qpos.copy()
                    width, height = self.app.human.sensor_config[rig_id]["rgb"]["resolution_px"]
                image = self.app.render_worker.submit(
                    self.app.renderer.render, f"sensor-{rig_id}-{mode}", model, qpos, camera,
                    width=width, height=height, depth=mode == "depth", rig_id=rig_id,
                ).result()
                self.send_content(HTTPStatus.OK, image, "image/png", frame=frame)
            elif url.path == "/api/render":
                query = parse_qs(url.query, keep_blank_values=True)
                camera = {}
                for key, (default, minimum, maximum) in CAMERA_PARAMS.items():
                    value = float(query.get(key, [default])[-1])
                    if not math.isfinite(value) or not minimum <= value <= maximum:
                        raise ValueError(f"相机参数 {key} 超出范围。")
                    camera[key] = value
                with self.app.scene_lock:
                    frame = self.app.require_frame(query)
                    revision = query.get("revision", [""])[-1]
                    scene = self.app.preview.current_render_scene(revision)
                    if scene.default_frame is None:
                        raise ConfigConflictError("请先添加一个地形段。")
                    if revision == self.app.preview.preview_revision and not (query.keys() & CAMERA_PARAMS.keys()):
                        camera = self.app.preview.camera
                    image = None
                    tof_rays = None
                    sensor_visuals = None
                    if self.app.human.model is not None and scene is self.app.preview.scene:
                        model, qpos = self.app.human.model, self.app.human.data.qpos.copy()
                        view_camera = self.app.human.build_preview_camera(camera)
                        tof_rays = self.app.human.tof_preview_rays()
                        sensor_visuals = self.app.human.preview_sensor_visuals(self.app.human.sensor_config)
                    elif all(camera[key] == bounds[0] for key, bounds in CAMERA_PARAMS.items()):
                        image = scene.default_frame
                    else:
                        model, qpos = scene.model, scene.data.qpos.copy()
                        view_camera = build_terrain_camera(model, **camera)
                if image is None:
                    image = self.app.render_worker.submit(
                        self.app.renderer.render, "terrain", model, qpos, view_camera,
                        tof_rays=tof_rays, sensor_visuals=sensor_visuals,
                    ).result()
                self.send_content(HTTPStatus.OK, image, "image/png", frame=frame)
            else:
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "地址不存在。"})
        except ConfigConflictError as error:
            self.send_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (OSError, ValueError, RuntimeError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def do_POST(self) -> None:
        if not self.request_is_local():
            return
        if self.path not in ("/api/open", "/api/create", "/api/edit", "/api/delete", "/api/panel-config", "/api/recording"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "地址不存在。"})
            return
        try:
            payload = self.read_request_json()
            if self.path == "/api/recording":
                with self.app.scene_lock:
                    if payload.get("revision") != self.app.workbench_revision():
                        raise ConfigConflictError("工作台已更新，请重新读取页面。")
                    result = self.app.recording.start(self.app.human, self.app.episode_id, payload.get("only"))
                self.send_json(HTTPStatus.ACCEPTED, result)
                return
            if self.path == "/api/edit" and payload.get("action") == "walk_generate":
                state = self.app.generate_workbench_walk(payload)
                with self.app.scene_lock:
                    self.app.remember_workbench()
                self.send_state(state)
                return
            with self.app.scene_lock:
                if self.path == "/api/edit":
                    action = payload.get("action")
                    if (isinstance(action, str) and action.startswith(("human_", "walk_"))) or action in (
                        "trajectory_load", "set_sensor_field", "set_rig_aim_distance", "set_rig_aim_lateral",
                    ):
                        if payload.get("editor_revision") != self.app.preview.preview_revision:
                            raise ConfigConflictError("工作台已更新，请重新读取页面。")
                        self.app.human.sync_terrain(self.app.preview.scene)
                        old_focus = self.app.human.focus
                        self.app.human.edit(payload)
                        if self.app.preview.scene is not None and old_focus != self.app.human.focus:
                            self.app.preview.edit_camera({"operation": "reset"})
                        state = self.app.preview.describe()
                    elif action == "camera" and self.app.human.focus_extent_m() is not None:
                        if payload.get("editor_revision") != self.app.preview.preview_revision:
                            raise ConfigConflictError("工作台已更新，请重新读取页面。")
                        self.app.preview.edit_camera(payload, camera_extent_m=self.app.human.focus_extent_m())
                        state = self.app.preview.describe()
                    else:
                        state = self.app.preview.edit_workbench(payload)
                elif self.path == "/api/panel-config":
                    if payload.get("editor_revision") != self.app.preview.preview_revision:
                        raise ConfigConflictError("工作台已更新，请重新读取页面。")
                    old_focus = self.app.human.focus
                    self.app.human.panel_config_action(payload, self.app.recycle_dir)
                    if self.app.preview.scene is not None and old_focus != self.app.human.focus:
                        self.app.preview.edit_camera({"operation": "reset"})
                    state = self.app.describe_workbench(self.app.preview.describe())
                elif self.path == "/api/delete":
                    revision = payload.get("revision")
                    if not isinstance(revision, str):
                        raise ValueError("缺少配置版本。请先重新读取。")
                    state = self.app.preview.delete_config(revision, self.app.config_dir, self.app.recycle_dir)
                elif self.path == "/api/create" and "name" in payload:
                    name = payload["name"]
                    if not isinstance(name, str):
                        raise ValueError("请输入配置文件名。")
                    name = name.strip()
                    if name.lower().endswith(".json"):
                        name = name[:-5].rstrip()
                    if (name in ("", ".", "..") or "/" in name or "\\" in name
                            or any(ord(character) < 32 for character in name)):
                        raise ValueError("请输入单个配置文件名。")
                    state = self.app.preview.create_config(self.app.config_dir / f"{name}.json", MATERIAL_LIBRARY)
                else:
                    value = payload.get("path")
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError("请输入配置文件路径。")
                    path = Path(value.strip()).expanduser()
                    if self.path == "/api/create":
                        if not path.suffix:
                            path = path.with_suffix(".json")
                        if path.suffix.lower() not in (".json", ".jsonc"):
                            raise ValueError("配置文件扩展名须为 .json 或 .jsonc。")
                        directory = self.app.config_dir if len(path.parts) == 1 else self.app.workspace
                        state = self.app.preview.create_config(directory / path, MATERIAL_LIBRARY)
                    else:
                        state = self.app.preview.open_config(self.app.workspace / path)
                state = self.app.describe_workbench(state)
                self.app.remember_workbench()
            self.send_state(state)
        except (ConfigConflictError, FileExistsError) as error:
            self.send_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except WalkGenerationError as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error), "walk_failure": describe_walk_failure(error)})
        except (OSError, ValueError, RuntimeError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})

    def do_PUT(self) -> None:
        if not self.request_is_local():
            return
        if self.path != "/api/config":
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "地址不存在。"})
            return
        try:
            payload = self.read_request_json()
            if not isinstance(payload.get("revision"), str):
                raise ValueError("缺少配置版本。请先重载配置。")
            with self.app.scene_lock:
                state = self.app.preview.apply_config(payload.get("config"), payload["revision"])
                state = self.app.describe_workbench(state)
                self.app.remember_workbench()
            self.send_state(state)
        except ConfigConflictError as error:
            self.send_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (OSError, ValueError, RuntimeError) as error:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
