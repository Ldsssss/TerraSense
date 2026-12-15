"""Track generation phases and estimate remaining time from completed phases."""

from threading import Lock
from time import monotonic


class GenerationProgress:
    def __init__(self):
        self.lock = Lock()
        self.history: dict[str, dict[str, list[float]]] = {}
        self.state = {
            "generating": False, "progress": 0.0, "phase": "", "started_monotonic": None,
            "estimated_total_s": None, "generation_key": None,
            "phase_key": None, "phase_fraction": 0.0, "phase_weight": 0.0,
            "phase_started_monotonic": None, "stage_order": (), "stage_weights": {},
            "stage_duration_estimates_s": {},
        }

    def begin(self) -> None:
        with self.lock:
            self.state.update(
                generating=True, progress=0.0, phase="准备路线与地形约束",
                started_monotonic=monotonic(), estimated_total_s=None, generation_key=None,
                phase_key=None, phase_fraction=0.0, phase_weight=0.0,
                phase_started_monotonic=None, stage_order=(), stage_weights={},
                stage_duration_estimates_s={},
            )

    def set_method(self, generation_key: str) -> None:
        with self.lock:
            if self.state["generating"]:
                self.state["generation_key"] = generation_key

    def _finish_phase(self, now: float) -> None:
        stage = self.state["phase_key"]
        started = self.state["phase_started_monotonic"]
        fraction = self.state["phase_fraction"]
        if stage is None or started is None or fraction < 0.8:
            return
        duration_s = (now - started) / max(fraction, 0.8)
        if duration_s < 0.05:
            return
        self.state["stage_duration_estimates_s"][stage] = duration_s
        generation_key = self.state["generation_key"]
        if generation_key is not None:
            stage_history = self.history.setdefault(generation_key, {}).setdefault(stage, [])
            stage_history.append(duration_s)
            del stage_history[:-5]

    def update_phase(self,
        stage: str, fraction: float, stage_weight: float, stage_weights: dict[str, float],
    ) -> None:
        now = monotonic()
        with self.lock:
            if not self.state["generating"]:
                return
            if self.state["phase_key"] != stage:
                self._finish_phase(now)
                self.state.update(
                    phase_key=stage, phase_fraction=0.0, phase_weight=stage_weight,
                    phase_started_monotonic=now, stage_order=tuple(stage_weights),
                    stage_weights=dict(stage_weights),
                )
            self.state["phase_fraction"] = max(
                self.state["phase_fraction"], min(1.0, max(0.0, float(fraction))),
            )

    def update(self, progress: float, phase: str) -> None:
        with self.lock:
            if not self.state["generating"]:
                return
            progress = max(self.state["progress"], min(1.0, max(0.0, float(progress))))
            self.state.update(
                progress=progress, phase=phase,
            )

    def finish(self, succeeded: bool) -> None:
        with self.lock:
            now = monotonic()
            self._finish_phase(now)
            started = self.state["started_monotonic"]
            elapsed_s = now - started if started is not None else 0.0
            self.state.update(
                generating=False,
                progress=1.0 if succeeded else self.state["progress"],
                phase="生成完成" if succeeded else "生成失败",
                estimated_total_s=elapsed_s if succeeded else self.state["estimated_total_s"],
            )

    def _estimate_remaining_s(self, status: dict, now: float) -> float | None:
        phase_key = status["phase_key"]
        phase_started = status["phase_started_monotonic"]
        phase_fraction = status["phase_fraction"]
        phase_weight = status["phase_weight"]
        if (phase_key is None or phase_started is None or phase_weight <= 0
                or status["progress"] < 0.20 or phase_fraction < 0.15):
            return None
        phase_elapsed_s = now - phase_started
        if phase_elapsed_s < 4.0:
            return None

        generation_key = status["generation_key"]
        history = self.history.get(generation_key, {}) if generation_key is not None else {}
        stage_order = status["stage_order"]
        try:
            current_index = stage_order.index(phase_key)
            pose_index = stage_order.index("pose_ik")
        except ValueError:
            return None
        has_heavy_stage_sample = any(history.get(stage) for stage in ("pose_ik", "contact"))
        if current_index < pose_index and not has_heavy_stage_sample:
            return None
        current_phase_history = history.get(phase_key, [])
        current_phase_rate = phase_elapsed_s / phase_fraction
        if current_phase_history:
            current_phase_rate = max(current_phase_rate, max(current_phase_history))

        stage_weights = status["stage_weights"]
        observed_durations = status["stage_duration_estimates_s"]
        cost_per_progress_weight = [
            duration_s / stage_weights[stage]
            for stage, duration_s in observed_durations.items()
            if stage_weights.get(stage, 0.0) > 0
        ]
        cost_per_progress_weight.extend(
            max(samples) / stage_weights[stage]
            for stage, samples in history.items()
            if stage_weights.get(stage, 0.0) > 0 and samples
        )
        cost_per_progress_weight.append(current_phase_rate / phase_weight)
        fallback_cost = max(cost_per_progress_weight)

        remaining_s = current_phase_rate * (1.0 - phase_fraction)
        for stage in stage_order[current_index + 1:]:
            samples = history.get(stage, [])
            if samples:
                remaining_s += max(samples)
            elif stage in observed_durations:
                remaining_s += observed_durations[stage]
            else:
                remaining_s += fallback_cost * stage_weights[stage] * 1.35
        return remaining_s * 1.20

    def describe(self) -> dict:
        with self.lock:
            status = self.state.copy()
            now = monotonic()
            remaining_s = (self._estimate_remaining_s(status, now) if status["generating"]
                           else (0.0 if status["progress"] >= 1.0 else None))
        started = status.pop("started_monotonic")
        elapsed_s = now - started if started is not None else 0.0
        status["estimated_total_s"] = elapsed_s + remaining_s if remaining_s is not None else None
        for key in ("generation_key", "phase_key", "phase_fraction", "phase_weight",
                    "phase_started_monotonic", "stage_order", "stage_weights",
                    "stage_duration_estimates_s"):
            status.pop(key, None)
        return status | {"elapsed_s": elapsed_s, "remaining_s": remaining_s}
