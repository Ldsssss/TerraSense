"""Generate a workbench trajectory through its selected motion method."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import mujoco
from TerraSense.motion.course_pose import generate_course_pose
from TerraSense.terrains.config import TerrainPreviewConfig


@dataclass(frozen=True)
class WalkGeneration:
    conditions: dict
    pose_revision: int
    model: mujoco.MjModel
    config: TerrainPreviewConfig
    parameters: dict
    segment_targets: list[dict] | None = None
    project_root: Path | None = None
    human_path: Path | None = None
    sources: dict | None = None

    def solve(self, progress_callback=None, *, phase_progress_callback=None):
        stages = {
            "prepare": (0.00, 0.04, "准备人体、路线与足印约束"),
            "pose_ik": (0.04, 0.55, "分阶段求解全身姿态与足地接触"),
            "contact": (0.55, 0.98, "恢复几何接触并执行 2 ms 检查"),
            "finalize": (0.98, 1.00, "整理轨迹与验收指标"),
        }
        last_progress = 0.0
        stage_weights = {name: end - start for name, (start, end, _label) in stages.items()}

        def report_progress(stage: str, fraction: float) -> None:
            nonlocal last_progress
            if progress_callback is None and phase_progress_callback is None:
                return
            start, end, label = stages[stage]
            fraction = min(1.0, max(0.0, float(fraction)))
            if phase_progress_callback is not None:
                phase_progress_callback(stage, fraction, stage_weights[stage], stage_weights)
            if progress_callback is not None:
                progress = max(last_progress, min(end, start + (end - start) * fraction))
                last_progress = progress
                progress_callback(progress, label)

        report_progress("prepare", 0.0)
        if self.project_root is None or self.human_path is None:
            raise ValueError("生成请求缺少工程根目录或人体配置。")

        def course_pose_event_progress(item):
            stage = item.get("stage")
            if stage == "course_generation":
                report_progress("pose_ik", 0.90 * float(item.get("fraction", 0.0)))
            elif stage == "geometry_recovery":
                report_progress("contact", 0.60 * float(item.get("fraction", 0.0)))
            elif stage == "two_ms_geometry_scan":
                report_progress("contact", 0.60 + 0.37 * float(item.get("elapsed_fraction", 0.0)))

        report_progress("prepare", 1.0)
        trajectory, _ = generate_course_pose(
            self.project_root, self.human_path, self.config.path, self.parameters,
            segment_targets=self.segment_targets,
            event_callback=course_pose_event_progress, source_configs=self.sources,
        )
        if trajectory.qpos.shape[1] != self.model.nq:
            raise ValueError("输出人体拓扑与工作台当前人体模型不一致。")
        if self.segment_targets is not None:
            trajectory.report["segment_targets"] = self.segment_targets
        report_progress("finalize", 0.0)
        report_progress("finalize", 1.0)
        return trajectory
