"""Generate a terrain-aware course pose from model, route and motion preferences."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import gzip
import json
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version
import sys
from time import perf_counter

from TerraSense.platform_io import relative_reference
import mujoco
import numpy as np

from TerraSense.motion.contact_event_scoring import score_contact_events
from TerraSense.motion.course_gait import prepare_course_walk
from TerraSense.motion.terrain_step_limits import describe_step_execution, stair_transition_indices
from TerraSense.models.human_7link.model import build_human_scene, read_human_config
from TerraSense.terrains.config import load_preview_config
from TerraSense.terrains.course import motion_terrain


from TerraSense.paths import PACKAGE_ROOT

METHOD_ID = "recorded_course_pose"
MOTION_PRIOR_PATH = PACKAGE_ROOT / "assets/motion_priors/population_contact_atlas_v1.json.gz"
COM_SOFT_SCALE_PATH = PACKAGE_ROOT / "assets/motion_priors/com_soft_scale_v1.json"
TORSO_ORIENTATION_PRIOR_PATH = PACKAGE_ROOT / "assets/motion_priors/torso_orientation_prior_v1.json.gz"


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _load_motion_prior(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少已拟合的 多地形动作先验：{path}")
    prior = json.loads(gzip.decompress(path.read_bytes()))
    required_terrains = {"flat", "slope_up", "slope_down", "stairs_up", "stairs_down"}
    if prior.get("version") != 1 or not required_terrains.issubset(prior.get("terrains", {})):
        raise ValueError("动作先验版本或地形覆盖不完整")
    if prior.get("channels") != [
        "hip_flexion_deg", "knee_flexion_deg", "ankle_dorsiflexion_deg",
        "asis_forward_mm", "asis_left_mm", "asis_vertical_mm", "pelvis_pitch_deg",
        "sacrum_c7_pitch_deg", "asis_contact_x_per_stride", "asis_contact_y_per_leg",
        "asis_contact_z_per_leg",
    ]:
        raise ValueError("动作先验通道顺序不匹配")
    for terrain in required_terrains:
        values = np.asarray(prior["terrains"][terrain], dtype=float)
        if values.shape != (11, 101) or not np.isfinite(values).all():
            raise ValueError(f"动作先验 {terrain} 通道形状或数值无效")
    return prior


def _build_centroidal_orientation_prior(motion_prior: dict) -> dict:
    """Return the measured world-frame thorax/pelvis orientation curves in radians."""
    if "terrains" not in motion_prior:
        raise ValueError("缺少五地形胸廓/骨盆朝向先验")
    terrains = {}
    for terrain, values in motion_prior["terrains"].items():
        curves = np.asarray(values, dtype=float)
        if curves.shape != (6, 101) or not np.isfinite(curves).all():
            raise ValueError(f"{terrain} 的胸廓/骨盆朝向曲线必须为 6×101 弧度")
        terrains[terrain] = curves.tolist()
    required = {"flat", "slope_up", "slope_down", "stairs_up", "stairs_down"}
    if not required.issubset(terrains):
        raise ValueError("胸廓/骨盆朝向先验缺少一种或多种支持地形")
    return {"terrains": terrains, "axis_order": motion_prior["axis_order"],
            "contributor_count": len(motion_prior.get("contributors", []))}


def _load_torso_orientation_prior(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少五地形胸廓/骨盆朝向先验：{path}")
    record = json.loads(gzip.decompress(path.read_bytes()))
    if record.get("axis_order") != "thorax and pelvis, each intrinsic YXZ in world walking coordinates; radians":
        raise ValueError("胸廓/骨盆朝向先验的旋转顺序或单位不匹配")
    return _build_centroidal_orientation_prior(record)


def _load_com_soft_scale(path: Path) -> tuple[np.ndarray, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"缺少数据集标定的 CoM 软尺度：{path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    sigma_m = np.asarray(record.get("sigma_m"), dtype=float)
    if (record.get("schema_version") != 1
            or record.get("axes") != ["walking_forward", "walking_lateral", "up"]
            or sigma_m.shape != (3,) or not np.isfinite(sigma_m).all()
            or np.any(sigma_m <= 0.0)):
        raise ValueError("CoM 软尺度版本、坐标轴或数据范围无效")
    return sigma_m, {
        "path": path.relative_to(PACKAGE_ROOT).as_posix(),
        "sigma_m": sigma_m.tolist(),
        "role": record.get("role"),
        "source_calibration": record.get("source_calibration"),
        "pooling": record.get("pooling"),
        "subjects": record.get("subjects"),
    }


def _planned_contact_events(problem) -> list[dict]:
    events = []
    for index, step in enumerate(problem.steps):
        side = int(step.side_index)
        heel_offset = (problem.heel_offsets_m[side] if problem.heel_offsets_m is not None
                       else problem.foot_offsets_m[side, 1])
        target_heel = step.end.center_m + step.end.rotation @ heel_offset
        events.append({
            "step_index": index,
            "side": ("left", "right")[side],
            "target_surface": step.end.surface.shape.name,
            "touchdown_s": float(step.touchdown_s),
            "liftoff_s": float(step.liftoff_s),
            "target_heel_world_m": target_heel.tolist(),
            "target_foot_rotation_matrix": step.end.rotation.tolist(),
        })
    return events


def _actual_step_metrics(contact_score: dict) -> tuple[dict, dict]:
    events = sorted(
        (row for row in contact_score["actual_events"]
         if row["classification"] == "matched_stable_touchdown"),
        key=lambda row: float(row["time_s"]),
    )
    pairs = [(first, second) for first, second in zip(events, events[1:])
             if int(second["planned_step_index"]) == int(first["planned_step_index"]) + 1]
    step_lengths = [abs(float(second.get("landing_heel_world_m", second["heel_world_m"])[0])
                        - float(first.get("landing_heel_world_m", first["heel_world_m"])[0]))
                    for first, second in pairs]
    planar_step_lengths = [float(np.linalg.norm(
        np.asarray(second.get("landing_heel_world_m", second["heel_world_m"])[:2])
        - np.asarray(first.get("landing_heel_world_m", first["heel_world_m"])[:2])))
        for first, second in pairs]
    cadences = [60.0 / (float(second["time_s"]) - float(first["time_s"]))
                for first, second in pairs
                if float(second["time_s"]) > float(first["time_s"])]
    lengths = {
        "median": float(np.median(step_lengths)) if step_lengths else None,
        "per_interval": step_lengths,
        "planar_median": float(np.median(planar_step_lengths)) if planar_step_lengths else None,
        "planar_per_interval": planar_step_lengths,
        "scored_adjacent_plan_intervals": len(step_lengths),
        "basis": "相邻稳定触地事件的初触支点按计划足底朝向归一后的鞋跟位置",
    }
    cadence = {
        "median": float(np.median(cadences)) if cadences else None,
        "per_interval": cadences,
        "scored_adjacent_plan_intervals": len(cadences),
        "basis": "相邻稳定鞋底接触事件的实际时间差",
    }
    return lengths, cadence


def _segment_motion(problem, trajectory, contact_score: dict) -> dict:
    transitions = stair_transition_indices(problem)
    matched_by_segment: dict[int, list[dict]] = {}
    for event in contact_score["actual_events"]:
        if event["classification"] != "matched_stable_touchdown":
            continue
        step_index = int(event["planned_step_index"])
        segment_index = int(problem.steps[step_index].end.surface.segment.index)
        matched_by_segment.setdefault(segment_index, []).append(event)
    rows = []
    segment_indices = np.asarray(trajectory.segment_indices, dtype=int)
    for segment in problem.geometry.layout:
        index = int(segment.index)
        frames = np.flatnonzero(segment_indices == index)
        events = sorted(matched_by_segment.get(index, []), key=lambda row: row["time_s"])
        pairs = [(first, second) for first, second in zip(events, events[1:])
                 if int(second["planned_step_index"]) == int(first["planned_step_index"]) + 1
                 and int(second["planned_step_index"]) not in transitions]
        lengths = [abs(float(second["heel_world_m"][0]) - float(first["heel_world_m"][0]))
                   for first, second in pairs]
        cadences = [60.0 / (float(second["time_s"]) - float(first["time_s"]))
                    for first, second in pairs
                    if float(second["time_s"]) > float(first["time_s"])]
        planned_count = sum(int(step.end.surface.segment.index) == index for step in problem.steps)
        speed = None
        if len(frames) > 1:
            duration_s = float(trajectory.time_s[frames[-1]] - trajectory.time_s[frames[0]])
            if duration_s > 0:
                delta = trajectory.pelvis_positions_m[frames[-1], :2] - trajectory.pelvis_positions_m[frames[0], :2]
                speed = float(np.linalg.norm(delta) / duration_s)
        rows.append({
            "segment_index": index,
            "segment_id": f"segment_{index}",
            "terrain": segment.terrain,
            "measured_step_length_m": float(np.median(lengths)) if lengths else None,
            "measured_cadence_spm": float(np.median(cadences)) if cadences else None,
            "measured_speed_mps": speed,
            "complete_steps": len(pairs),
            "touchdowns": len(events),
            "planned_touchdowns": planned_count,
            "speed_basis": "分段骨盆水平位移除以该段轨迹耗时",
        })
    return {"rows": rows}


def solve_course_pose(
    output: Path, *, human_path: Path, terrain_path: Path, parameters: dict,
    first_update_osqp_iterations: int, later_update_osqp_iterations: int, active_set_tolerance: float,
    segment_targets: list[dict] | None = None, refine_contacts=False, event_callback=None,
) -> tuple[dict, object]:
    """Solve the fitted-prior trajectory using the production staged whole-body QP."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    human_path = Path(human_path).resolve()
    terrain_path = Path(terrain_path).resolve()
    input_paths = (human_path, terrain_path, MOTION_PRIOR_PATH,
                   TORSO_ORIENTATION_PRIOR_PATH, COM_SOFT_SCALE_PATH)
    if not all(path.is_file() for path in input_paths):
        raise FileNotFoundError("参数化生成需要已选的人体参数与路线配置文件")

    started = datetime.now().astimezone().isoformat()
    timer = perf_counter()
    stage_elapsed_s = {}
    try:
        distribution_version = version("terrasense")
    except PackageNotFoundError:
        distribution_version = "source checkout"
    inputs = [relative_reference(path, output) for path in input_paths]
    payload = {
        "schema_version": 1,
        "status": "pending",
        "execution_status": "pending",
        "data_verification_status": "pending",
        "trajectory_geometry_status": "pending",
        "algorithm_effect_status": "pending",
        "start": started,
        "stage": "preparing",
        "command": "TerraSense.motion.course_pose.generate_course_pose",
        "cwd": relative_reference(Path.cwd(), output), "input_base": "run_directory",
        "run_directory": ".",
        "execution_host": "local project workspace",
        "python": sys.version,
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
        "terrasense_version": distribution_version,
        "generation_mode": "parameterized_course_pose",
        "generation_inputs": ["human_model_parameters", "terrain_route", "motion_preferences",
                              "installed_fitted_motion_prior", "measured_multi_terrain_body_orientation_prior",
                              "dataset_derived_com_soft_scale"],
        "inputs": inputs,
        "human_config": relative_reference(human_path, output),
        "terrain_config": relative_reference(terrain_path, output),
        "fitted_motion_prior": MOTION_PRIOR_PATH.relative_to(PACKAGE_ROOT).as_posix(),
        "motion_preferences": parameters,
        "segment_targets": segment_targets,
        "refine_contacts": refine_contacts,
        "solver_options": {
            "first_update_iterations": first_update_osqp_iterations,
            "later_update_iterations": later_update_osqp_iterations,
            "active_set_tolerance": active_set_tolerance,
        },
    }
    run_path = output / "run.json"
    progress_path = output / "progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    _write_json(run_path, payload)

    def progress(item: dict) -> None:
        row = dict(item)
        row.setdefault("elapsed_s", perf_counter() - timer)
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if event_callback is not None:
            event_callback(row)

    try:
        human = read_human_config(human_path)
        terrain = motion_terrain(load_preview_config(terrain_path))
        model, standing = build_human_scene(terrain, human, three_axis_torso=True)
        build_start = perf_counter()
        problem = prepare_course_walk(
            model, standing, terrain, parameters,
            segment_targets=segment_targets,
        )
        plan = describe_step_execution(problem)
        stage_elapsed_s["route_and_footstep_plan"] = perf_counter() - build_start
        progress({"stage": "course_generation", "solver_stage": "prepare", "fraction": 0.0})
        prior_start = perf_counter()
        motion_prior = _load_motion_prior(MOTION_PRIOR_PATH)
        torso_orientation_prior = _load_torso_orientation_prior(TORSO_ORIENTATION_PRIOR_PATH)
        com_soft_sigma_m, com_scale_record = _load_com_soft_scale(COM_SOFT_SCALE_PATH)
        stage_elapsed_s["load_fitted_motion_prior"] = perf_counter() - prior_start
        generation_start = perf_counter()
        from TerraSense.motion.population_gait import generate_population_course_walk
        trajectory = generate_population_course_walk(
            model, standing, parameters, motion_prior,
            prepared_problem=problem, refine_contacts=refine_contacts,
            first_update_osqp_iterations=first_update_osqp_iterations,
            later_update_osqp_iterations=later_update_osqp_iterations,
            active_set_tolerance=active_set_tolerance,
            com_soft_sigma_m=com_soft_sigma_m,
            torso_atlas=torso_orientation_prior,
            progress_callback=lambda fraction: progress({
                "stage": "course_generation", "solver_stage": "fitted_population_prior",
                "fraction": float(fraction),
            }),
        )
        trajectory.report["motion_prior"] = {
            "path": MOTION_PRIOR_PATH.relative_to(PACKAGE_ROOT).as_posix(),
            "version": motion_prior["version"],
            "source": motion_prior["source"],
            "development_subjects_by_terrain": motion_prior["subjects"],
            "role": "离线真人拟合形成的多地形相位先验；运行时读取拟合产物，不读取原始录制",
        }
        trajectory.report["body_orientation_prior"] = {
            "path": TORSO_ORIENTATION_PRIOR_PATH.relative_to(PACKAGE_ROOT).as_posix(),
            "terrain_count": len(torso_orientation_prior["terrains"]),
            "contributor_count": torso_orientation_prior["contributor_count"],
            "axis_order": torso_orientation_prior["axis_order"],
            "role": "五地形实测世界坐标胸廓与骨盆三轴朝向先验",
        }
        stage_elapsed_s["fitted_prior_pose_and_contact_generation"] = perf_counter() - generation_start
        progress({"stage": "course_generation", "solver_stage": "complete", "fraction": 1.0})

        geometry_start = perf_counter()
        from TerraSense.motion.course_geometry import (
            GEOMETRY_SCAN_DT_S, scan_course_geometry, rate_summary, summarize_contact_dynamics,
        )
        geometry = scan_course_geometry(
            model, problem, trajectory, scan_dt_s=GEOMETRY_SCAN_DT_S,
            progress=lambda item: progress(item),
        )
        stage_elapsed_s["two_ms_geometry_scan"] = perf_counter() - geometry_start
        planned_events = _planned_contact_events(problem)
        contact_score = score_contact_events(
            planned_events, geometry["sole_contact_event_detection"]["all_contact_crossings"],
        )
        actual_events = contact_score["actual_events"]
        from TerraSense.motion.course_gait import apply_stance_coverage
        apply_stance_coverage(trajectory, contact_score)
        geometry["sole_contact_event_detection"]["all_contact_crossings"] = actual_events
        matched = [row for row in actual_events if row["classification"] == "matched_stable_touchdown"]
        heel_errors = [float(row["heel_target_error_m"]) for row in matched]
        raw_heel_errors = [float(row["touchdown_raw_heel_error_m"]) for row in matched
                           if row.get("touchdown_raw_heel_error_m") is not None]
        step_length, cadence = _actual_step_metrics(contact_score)
        route_duration_s = float(trajectory.time_s[-1] - trajectory.time_s[0])
        pelvis_delta_m = trajectory.pelvis_positions_m[-1, :2] - trajectory.pelvis_positions_m[0, :2]
        pelvis_speed_mps = float(np.linalg.norm(pelvis_delta_m) / route_duration_s) if route_duration_s > 0 else None

        effective_rows = [row for row in plan["rows"]
                          if int(row.get("steady_steps", 0)) and row.get("planned_step_length_m") is not None]
        planned_length = (float(np.average(
            [row["planned_step_length_m"] for row in effective_rows],
            weights=[int(row["steady_steps"]) for row in effective_rows],
        )) if effective_rows else None)
        cadence_rows = [row for row in effective_rows if row.get("planned_cadence_spm") is not None]
        planned_cadence = (float(np.average(
            [row["planned_cadence_spm"] for row in cadence_rows],
            weights=[int(row["steady_steps"]) for row in cadence_rows],
        )) if cadence_rows else None)

        rates = rate_summary(model, trajectory.time_s, trajectory.qpos, segment_targets)
        joint_limit_pass = bool(np.all(trajectory.qpos[:, list(problem.refs.joint_qpos.values())]
                                       >= problem.refs.lower_limits - 1e-9)
                                and np.all(trajectory.qpos[:, list(problem.refs.joint_qpos.values())]
                                           <= problem.refs.upper_limits + 1e-9))
        lower_rate_pass = bool(
            all(row.get("samples_over_gate") == 0 for name, row in rates.items()
                if name.startswith(("left_", "right_")))
            and rates["pelvis_root_translation"]["pass"]
            and rates["pelvis_root_rotation"]["pass"]
        )
        whole_body_solver_report = trajectory.report.get("whole_body_solve")
        whole_body_solver_pass = bool(
            whole_body_solver_report is not None and whole_body_solver_report.get("status") == "success"
        )
        geometry_pass = bool(
            (geometry["nonfoot_min_clearance_m"] is None or geometry["nonfoot_min_clearance_m"] >= 0.0)
            and max(geometry["shoe_max_penetration_by_side_m"], default=0.0) <= 0.002
            and max(geometry["max_stance_anchor_error_by_side_m"], default=0.0) <= 0.002
            and contact_score["schedule_pass"]
            and len(heel_errors) == len(problem.steps)
            and max(heel_errors, default=0.0) <= 0.002
        )
        route_complete = bool(contact_score["schedule_pass"] and problem.steps)
        effect_status = "success" if (
            geometry_pass and trajectory.report.get("route_covered")
            and joint_limit_pass and lower_rate_pass and whole_body_solver_pass
        ) else "fail"
        dynamics = summarize_contact_dynamics(model, trajectory)
        segment_motion = _segment_motion(problem, trajectory, contact_score)
        score = {
            "schema_version": 1,
            "trajectory_acceptance": "fitted population gait prior conditioned on human model, terrain route and motion preferences",
            "fitted_motion_prior": trajectory.report["motion_prior"],
            "fitted_body_orientation_prior": trajectory.report["body_orientation_prior"],
            "requested_motion_preferences": parameters,
            "effective_motion_preferences": parameters,
            "workbench_segment_inputs": segment_targets,
            "footstep_plan": problem.footstep_plan,
            "requested_step_length_m": float(parameters["speed_mps"] * 60.0 / parameters["cadence_spm"]),
            "requested_nominal_step_length_m": float(parameters["speed_mps"] * 60.0 / parameters["cadence_spm"]),
            "effective_planned_step_length_m": planned_length,
            "effective_planned_cadence_spm": planned_cadence,
            "generic_leg_length_cap_applied": False,
            "requested_step_execution": plan,
            "effective_step_execution": plan,
            "actual_step_length_m": step_length,
            "actual_cadence_spm": cadence,
            "actual_touchdown_heel_error_m": {
                "max": max(heel_errors, default=None),
                "median": float(np.median(heel_errors)) if heel_errors else None,
                "all_steps_m": heel_errors,
                "basis": "初触支点绕到计划足底朝向后重建的落地足跟；足部滚动高度不计为落点误差",
                "raw_touchdown_heel_3d_error_m": {
                    "max": max(raw_heel_errors, default=None),
                    "median": float(np.median(raw_heel_errors)) if raw_heel_errors else None,
                    "all_steps_m": raw_heel_errors,
                },
            },
            "actual_contact_event_scoring": {
                key: value for key, value in contact_score.items() if key != "actual_events"
            },
            "actual_contact_schedule_pass": bool(contact_score["schedule_pass"]),
            "actual_segment_motion": segment_motion,
            "actual_pelvis_horizontal_motion": {
                "displacement_m": pelvis_delta_m.tolist(),
                "duration_s": route_duration_s,
                "speed_mps": pelvis_speed_mps,
                "basis": "整段骨盆水平位移除以实际耗时",
            },
            "geometry_2ms": geometry,
            "joint_ranges_respected": joint_limit_pass,
            "lower_limb_rate_gate_pass": lower_rate_pass,
            "joint_limit_and_rate_pass": bool(joint_limit_pass and lower_rate_pass),
            "joint_rate_summary": rates,
            "com_soft_tracking": {
                **(trajectory.report.get("whole_body_solve", {}).get("com_soft_tracking") or {}),
                "scale_source": com_scale_record,
            },
            "whole_body_solver": trajectory.report.get("whole_body_solve"),
            "whole_body_solver_acceptance": whole_body_solver_pass,
            "whole_body_event_constraints": trajectory.report.get("whole_body_event_constraints"),
            "centroidal_course_solver": trajectory.report.get("centroidal_course"),
            "event_clock": trajectory.report.get("population_phase", {}).get("time_allocation"),
            "population_phase_diagnostics": {
                "liftoff_target_geometry_adjustments": trajectory.report.get(
                    "population_phase", {}).get("liftoff_target_geometry_adjustments", []),
                "swing_target_adjustment_peak_m": trajectory.report.get(
                    "population_phase", {}).get("swing_target_adjustment_peak_m"),
                "swing_clearance_profile_method": trajectory.report.get(
                    "population_phase", {}).get("swing_clearance_profile_method"),
                "swing_clearance_profiles": trajectory.report.get(
                    "population_phase", {}).get("swing_clearance_profiles", []),
            },
            "centroidal_force_soft_readout": dynamics,
            "hard_kinematic_geometry_pass": geometry_pass,
            "route_complete": route_complete,
            "route_covered": bool(trajectory.report.get("route_covered")),
            "stance_coverage": trajectory.report.get("stance_coverage"),
            "algorithm_effect_status": effect_status,
            "execution_status": "success",
            "geometry_status": "success" if geometry_pass else "fail",
            "fit_status": "fitted_population_prior_loaded",
            "stage_elapsed_s": stage_elapsed_s,
        }
        trajectory.report["method_id"] = METHOD_ID
        trajectory.report["course_pose_score"] = score
        trajectory.report["course_pose_run_path"] = "."
        trajectory.report["planned_step_execution"] = plan
        trajectory.report["step_execution"] = plan
        trajectory.report["segment_motion"] = segment_motion
        trajectory.report["segment_targets"] = segment_targets or []

        trajectory = replace(
            trajectory,
            liftoff_s=np.asarray([step.liftoff_s for step in problem.steps]),
            touchdown_s=np.asarray([step.touchdown_s for step in problem.steps]),
            landing_side=np.asarray([step.side_index for step in problem.steps]),
        )
        _write_json(output / "score.json", score)
        payload.update({
            "status": "success",
            "execution_status": "success",
            "data_verification_status": "success",
            "trajectory_geometry_status": "success" if geometry_pass else "fail",
            "algorithm_effect_status": effect_status,
            "stage": "finished",
            "finish": datetime.now().astimezone().isoformat(),
            "elapsed_s": perf_counter() - timer,
            "stage_elapsed_s": stage_elapsed_s,
            "surface_count": len(problem.geometry.surfaces),
            "planned_step_count": len(problem.steps),
            "output_files": ["score.json", "progress.jsonl"],
        })
        _write_json(run_path, payload)
        return score, trajectory
    except BaseException as error:
        payload.update({
            "status": "fail",
            "execution_status": "fail",
            "stage": "failed",
            "finish": datetime.now().astimezone().isoformat(),
            "elapsed_s": perf_counter() - timer,
            "error_type": type(error).__name__,
            "error": str(error),
        })
        _write_json(run_path, payload)
        raise
