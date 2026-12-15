"""Workbench adapter for the fitted-prior course-pose method."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

from TerraSense.platform_io import relative_reference
from TerraSense.paths import log_directory
from TerraSense.motion.gait import WalkTrajectory


METHOD_ID = "recorded_course_pose"
METHOD_LABEL = "分阶段全身轨迹生成"
WORKBENCH_SOLVER_VERSION = "staged_contact_joint_clearance_v4"
WORKBENCH_FIRST_UPDATE_ITERATIONS = 2400
WORKBENCH_LATER_UPDATE_ITERATIONS = 240
WORKBENCH_ACTIVE_SET_TOLERANCE = 1e-5


def workbench_parameters(parameters, targets):
    from TerraSense.motion.gait import validate_walk_config
    effective = parameters.copy()
    if targets:
        first = targets[0]
        effective.update({key: first[key] for key in ("cadence_spm", "step_width_m", "toe_out_deg")})
        effective["speed_mps"] = first["step_length_m"] * first["cadence_spm"] / 60.0
    return validate_walk_config(effective)


def generate_course_pose(
    project_root: Path,
    human_path: Path,
    terrain_path: Path,
    parameters: dict,
    segment_targets: list[dict] | None = None,
    event_callback=None,
    *, source_configs=None,
) -> tuple[WalkTrajectory, Path]:
    """Generate from the fitted motion prior, model, route geometry and preferences."""
    from TerraSense.motion.course_pose_generation import solve_course_pose
    from TerraSense.motion.course_spline import SwingClearanceInfeasibleError, SwingPathInfeasibleError

    project_root = Path(project_root).resolve()
    output = log_directory(project_root) / "trajectories" / (
        f"{datetime.now().astimezone():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    )
    from TerraSense.configuration import read_config_file
    documents = source_configs if source_configs is not None else {
        "human_model_json": read_config_file(human_path), "terrain_json": read_config_file(terrain_path)}
    inputs = output / "inputs"
    inputs.mkdir(parents=True)
    for key, document in documents.items():
        (inputs / f"{key}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    human_path = inputs / "human_model_json.json"
    terrain_path = inputs / "terrain_json.json"
    gates = {"execution_status": "执行", "geometry_status": "足地几何", "algorithm_effect_status": "轨迹质量"}
    for refine_contacts, run_path in ((False, output), (True, output / "contact-refinement")):
        try:
            score, trajectory = solve_course_pose(
                output=run_path, human_path=human_path, terrain_path=terrain_path,
                parameters=parameters, segment_targets=segment_targets,
                first_update_osqp_iterations=WORKBENCH_FIRST_UPDATE_ITERATIONS,
                later_update_osqp_iterations=WORKBENCH_LATER_UPDATE_ITERATIONS,
                active_set_tolerance=WORKBENCH_ACTIVE_SET_TOLERANCE,
                refine_contacts=refine_contacts, event_callback=event_callback,
            )
        except (SwingClearanceInfeasibleError, SwingPathInfeasibleError):
            if refine_contacts:
                raise
            continue
        failed = [label for field, label in gates.items() if score[field] != "success"]
        if not failed:
            break
        if refine_contacts:
            raise ValueError(f"轨迹未通过{'、'.join(failed)}验收。详见 {run_path / 'score.json'}")
    output = run_path
    trajectory.report["workbench_solver_version"] = WORKBENCH_SOLVER_VERSION
    trajectory.report["course_pose_score"] = score
    trajectory.report["course_pose_run_path"] = relative_reference(output, project_root)
    effective_cadence_spm = score["effective_motion_preferences"]["cadence_spm"]
    if not segment_targets:
        segment_targets = [{
            "segment_index": 0,
            "segment_id": "course_pose_flat_course",
            "terrain": "flat",
            "gait_pattern": "alternating",
            "step_length_m": score["requested_step_length_m"],
            "cadence_spm": effective_cadence_spm,
            "step_width_m": parameters["step_width_m"],
            "toe_out_deg": parameters["toe_out_deg"],
            "predicted_speed_mps": parameters["speed_mps"],
        }]
    trajectory.report["planned_step_execution"] = score["requested_step_execution"]
    trajectory.report["step_execution"] = score["effective_step_execution"]
    trajectory.report["segment_motion"] = score["actual_segment_motion"]
    trajectory.report["segment_targets"] = segment_targets
    return trajectory, output
