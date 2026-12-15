"""Create editable task configurations, solve trajectories and render sensor data."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from TerraSense.platform_io import configure_rendering, relative_reference
from TerraSense.configuration import read_config_file
from TerraSense.paths import PACKAGE_ROOT, new_recording_directory
from TerraSense.scripts.recording_progress import RecordingProgressBar
from TerraSense.terrains.config import BOUNDARY_DEFAULTS, DEFAULT_ENVIRONMENT_GROUND, DEFAULT_LIGHTING, DEFAULT_RENDERING, save_json_config


DEFAULTS = {
    "terrain": "examples/terrains/terrain_preview.json",
    "human": "models/human_7link/upper_body_pitch.json",
    "motion": "motion/configs/workbench_walk.json",
    "sensors": "sensors/configs/default.json",
}
NAMES = {kind: f"{kind}.jsonc" for kind in DEFAULTS} | {"manifest": "recording.jsonc"}
MANIFEST_FIELDS = {"terrain": "terrain", "human": "human", "motion": "motion_preference", "sensors": "sensors"}
HINTS = {
    "material_library": "随工程提供的材质库，路面和边界的 material_id 从中选取。",
    "origin_m": "路线起点 [向前、向左、向上]，单位 m。",
    "segments": "按行走顺序排列，每段用独立的整数 segment_id。",
    "segment_id": "第一段从 0 开始，排序沿用原段号。",
    "terrain": "地形代码可选 LG、RA、RD、SA、SD。",
    "gap_m": "本段入口和前段出口之间的水平距离，单位 m。",
    "params": "尺寸用米，坡角用度。",
    "boundaries": "left、right 可填 null 或边界对象。墙用 wall，围栏用 fence；完整例见 01_terrain.md。",
    "lighting": "分别配置点光源、自然光和面光源，enabled 控制开关。",
    "rendering": "frequency_hz 为工作台预览刷新率。",
    "segment_motion": "分段覆盖按 defaults、terrains、segments 逐级细化。段号键用十进制整数字符串。",
    "environment_ground": "可选环境地面，间距从最低底面起算。",
    "geometry": "人体长度用米，左右肢体按模型镜像。",
    "pelvis_asis_midpoint_m": "髂前上棘中点相对双髋中心，单位 m。",
    "individual": "可选，按范围填写个人步态，如 hip_mean（度）、knee_peak_phase 和 double_support_of_next_step（比例）。",
    "rate_limits": "可选，独立覆盖全路线速率上限，如 knee_flexion_rate_deg_s、translation_x_m_s、rotation_y_rad_s。",
    "joint_limits_deg": "各关节的活动范围，单位度。",
    "standing_pose_deg": "初始站姿，取值需处于对应关节限位内。",
    "inertials": "质量用 kg，质心用 m，惯量用 kg·m²。",
    "speed_mps": "基础行走速度，单位 m/s。",
    "cadence_spm": "每分钟步数。路段偏好可覆盖全局值。",
    "method_id": "行走方法为 recorded_course_pose。",
    "imus": "右腿安装参数镜像到左腿。腰部 IMU 与腰部 RGB 共用位置和光学坐标轴。",
    "knee": "膝部组安装于右小腿。", "waist": "腰部传感器随上身运动。",
    "aim_distance_m": "初始目标沿路线前向的距离，单位 m。",
    "aim_mode": "distance 按目标距离初始化，angle 使用安装角；随后随刚体运动。",
    "position_m": "相对安装刚体的局部坐标，单位 m。",
    "frequency_hz": "采样频率，单位 Hz。",
    "episodes": "每行一条任务。相对路径从本清单所在目录解析。",
}


def create_template(kind, path, paths=None):
    if path.exists():
        if not path.is_file():
            raise ValueError(f"{path} 须为文件")
        return
    paths = paths or NAMES
    if kind == "manifest":
        job = {"id": "walk"} | {field: str(paths[k]) for k, field in MANIFEST_FIELDS.items()}
        value = {"episodes": [job]}
    else:
        value = read_config_file(PACKAGE_ROOT / DEFAULTS[kind])
        if kind == "terrain":
            value.setdefault("environment_ground", DEFAULT_ENVIRONMENT_GROUND)
            value.setdefault("lighting", DEFAULT_LIGHTING)
            value.setdefault("rendering", DEFAULT_RENDERING)
            for segment in value["segments"]:
                segment.setdefault("boundaries", {"left": None, "right": {"type": "wall", **deepcopy(BOUNDARY_DEFAULTS["wall"])}})
        elif kind == "motion":
            value.setdefault("segment_motion", {"defaults": {}, "terrains": {}, "segments": {}})
            value.setdefault("individual", {"defaults": {}, "terrains": {}, "segments": {}})
            value.setdefault("rate_limits", {})
    lines = json.dumps(value, ensure_ascii=False, indent=2).splitlines()
    if path.suffix.lower() == ".jsonc":
        for index, line in enumerate(lines):
            match = re.match(r'\s*"([^"]+)":', line)
            key = match.group(1) if match else ""
            hint = HINTS.get(key)
            if kind == "manifest" and key in MANIFEST_FIELDS.values():
                hint = "输入配置路径，可以使用 .jsonc 或 .json。"
            if hint:
                lines[index] += "  // " + hint
    elif path.suffix.lower() != ".json":
        raise ValueError("配置文件扩展名应为 .jsonc 或 .json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def start_workspace():
    for kind, name in NAMES.items():
        create_template(kind, Path(name))


def open_editor(path):
    if not path.is_file():
        raise ValueError(f"找不到配置 {path}")
    print(path.resolve(), flush=True)
    if not sys.stdin.isatty():
        return
    editor = os.getenv("EDITOR") or os.getenv("VISUAL")
    if os.name != "nt":
        subprocess.run([*shlex.split(editor or shutil.which("nano") or "vi"), str(path.resolve())], check=True)
        return
    if editor:
        command = subprocess.list2cmdline([editor]) if Path(editor).is_file() else editor
        subprocess.run(command + " " + subprocess.list2cmdline([str(path.resolve())]), check=True)
        return
    if os.getenv("VSCODE_IPC_HOOK_CLI") and shutil.which("code"):
        command = [shutil.which("code"), "--wait"]
    elif os.getenv("SSH_CONNECTION") or os.getenv("SSH_CLIENT"):
        terminal_editor = shutil.which("edit") or shutil.which("vim") or shutil.which("vi")
        if not terminal_editor:
            git = shutil.which("git")
            git_vim = Path(git).parent.parent / "usr/bin/vim.exe" if git else None
            if git_vim is None or not git_vim.is_file():
                raise ValueError("请设置 EDITOR 或 VISUAL 以便在 SSH 终端打开配置。")
            terminal_editor = str(git_vim)
        command = [terminal_editor]
    else:
        command = ["notepad.exe"]
    subprocess.run([*command, str(path.resolve())], check=True)


def edit_task(kind, filename):
    manifest = Path(NAMES["manifest"])
    if not manifest.exists():
        paths = NAMES.copy()
        if filename:
            paths[kind] = relative_reference(filename, manifest.parent)
        create_template("manifest", manifest, paths)
    document = read_config_file(manifest)
    jobs = document["episodes"]
    field = MANIFEST_FIELDS[kind]
    if len(jobs) == 1:
        job = jobs[0]
        path = Path(filename or job[field])
        for other, key in MANIFEST_FIELDS.items():
            create_template(other, path if other == kind else Path(job[key]))
        if filename and Path(job[field]).resolve() != path.resolve():
            job[field] = relative_reference(path, manifest.parent)
            save_json_config(manifest, document)
    else:
        path = Path(filename or NAMES[kind])
        create_template(kind, path)
    open_editor(path)


def resolve_manifest(path):
    if path.is_file() or len(path.parts) != 1:
        return path
    example = PACKAGE_ROOT / "examples/datasets" / path / "recording.json"
    return example if example.is_file() else path


def check_terrain(args):
    from TerraSense.terrains.config import TERRAIN_CODE_TO_GROUP, load_preview_config, update_preview_config
    from TerraSense.terrains.preview import build_checked_terrain

    config = load_preview_config(args.config)
    if args.terrain is not None:
        if len(config.values["segments"]) != 1:
            raise ValueError("--terrain 仅用于单段路线配置。")
        segment = config.values["segments"][0]
        group = TERRAIN_CODE_TO_GROUP[args.terrain]
        defaults = {
            "flat": {"length_m": 3.0, "width_m": 1.5, "height_m": 0.15},
            "slope": {"length_m": 2.5, "width_m": 1.5, "angle_deg": 8.0},
            "stairs": {"step_count": 5, "step_height_m": 0.15, "tread_depth_m": 0.3, "width_m": 1.2},
        }
        params = defaults[group] | {key: value for key, value in segment["params"].items()
                                     if key in defaults[group]}
        segment = segment | {"terrain": args.terrain, "params": params}
        config = update_preview_config(config.path, config.values | {
            "segments": [segment | ({"material_id": args.material} if args.material is not None else {})]
        })
    elif args.material is not None:
        segments = [segment | {"material_id": args.material} for segment in config.values["segments"]]
        config = update_preview_config(config.path, config.values | {"segments": segments})
    _, _, report = build_checked_terrain(config)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if report["passed"] else 1


def main(argv=None):
    from TerraSense.terrains.config import TERRAIN_CODES
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    parser = argparse.ArgumentParser(prog="terrasense", description="配置、轨迹与穿戴传感器录制")
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="打开任务或示例工作台")
    run.add_argument("manifest", type=Path, nargs="?")
    run.add_argument("episode", nargs="?")
    run.add_argument("--config", type=Path, help="直接加载地形")
    run.add_argument("--trajectory", type=Path, help="选择轨迹")
    run.add_argument("--port", type=int)
    run.add_argument("--no-browser", action="store_true")
    check = commands.add_parser("check", help="无窗口检查地形并输出 JSON")
    check.add_argument("config", type=Path)
    check.add_argument("--terrain", choices=TERRAIN_CODES)
    check.add_argument("--material")
    commands.add_parser("examples", help="列出随包数据集和录制清单")
    new = commands.add_parser("new", help="创建带注释的配置模板")
    new.add_argument("kind", choices=NAMES, nargs="?")
    new.add_argument("file", type=Path, nargs="?")
    commands.add_parser("edit", help="打开配置文件").add_argument("file", type=Path)
    for kind in DEFAULTS:
        commands.add_parser(kind, help=f"创建或编辑 {NAMES[kind]}").add_argument("file", type=Path, nargs="?")
    for action, help_text in (("solve", "取得轨迹 NPZ"), ("render", "从已有轨迹录制整程"),
                              ("render-frame", "在最近的物理步采样指定毫秒"),
                              ("record", "生成或复用轨迹并录制整程")):
        command = commands.add_parser(action, help=help_text)
        if action == "record":
            command.add_argument("--solve-workers", type=int, default=1)
            command.add_argument("--render-workers", type=int, default=1)
        if action == "render-frame":
            command.add_argument("milliseconds", type=float, metavar="MS")
        command.add_argument("manifest", type=Path, nargs="?", default=Path("recording.jsonc"))
        if action != "solve":
            command.add_argument("output", type=Path, nargs="?")
            command.add_argument("--only", metavar="STREAMS", help="逗号分隔，如 waist.rgb,waist.depth,knee.tof,imu")
    args = parser.parse_args(argv)
    try:
        if args.action == "check":
            configure_rendering()
            return check_terrain(args)
        if args.action == "run":
            if args.port is not None and not 0 <= args.port <= 65535:
                parser.error("--port 须在 0 至 65535 之间。")
            if args.manifest and (args.config or args.trajectory):
                parser.error("清单任务的地形和轨迹由清单指定。")
            from TerraSense.ui.workbench_server import run_terrain_viewer
            run_terrain_viewer(args.config, args.port, open_browser=not args.no_browser,
                               trajectory_path=args.trajectory,
                               manifest=resolve_manifest(args.manifest) if args.manifest else None,
                               episode_id=args.episode)
        elif args.action == "examples":
            for path in sorted((PACKAGE_ROOT / "examples/datasets").glob("*/recording.json")):
                print(path.parent.name, len(read_config_file(path)["episodes"]), path)
        elif args.action == "new":
            if args.kind:
                create_template(args.kind, args.file or Path(NAMES[args.kind]))
            else:
                start_workspace()
        elif args.action == "edit":
            open_editor(args.file)
        elif args.action in DEFAULTS:
            edit_task(args.action, args.file)
        else:
            configure_rendering()
            from TerraSense.recording.episodes import generate_trajectories, read_episode_jobs, record_episodes
            args.manifest = resolve_manifest(args.manifest)
            if args.action == "solve":
                paths, failures = generate_trajectories(read_episode_jobs(args.manifest))
                for episode_id, path in paths.items():
                    print(episode_id, path)
                for episode_id, error in failures.items():
                    print(f"{episode_id}: {error}", file=sys.stderr)
                return int(bool(failures))
            else:
                output = args.output or new_recording_directory()
                code = record_episodes(args.manifest, output, allow_solve=args.action == "record",
                                       solve_workers=getattr(args, "solve_workers", 1),
                                       render_workers=getattr(args, "render_workers", 1),
                                       only=args.only, frame_ms=getattr(args, "milliseconds", None),
                                       progress_callback=RecordingProgressBar(),
                                       command=["terrasense", *(sys.argv[1:] if argv is None else argv)])
                for path in sorted(output.glob("*/episode.h5")):
                    print(path.resolve())
                return code
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"TerraSense: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
