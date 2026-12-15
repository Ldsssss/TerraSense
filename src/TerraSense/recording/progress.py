"""Relay per-episode progress from spawned workers to the batch owner."""

from contextlib import contextmanager
import sys
from threading import Thread
from time import perf_counter


_events = None


def connect_worker(events):
    global _events
    _events = events


class EpisodeProgress:
    def __init__(self, episode_id, phase):
        self.episode_id = episode_id
        self.phase = phase
        self.start = perf_counter()
        self.last = self.start - 1
        self.reference = None
        self.update(0)

    def update(self, fraction, *, finalizing=False):
        if _events is None:
            return
        now = perf_counter()
        if not finalizing and now - self.last < 0.2:
            return
        self.last = now
        elapsed = now - self.start
        # Exclude opening the renderer and the first QP factorization from throughput.
        remaining = None
        if self.reference is not None:
            first, timestamp = self.reference
            if fraction > first:
                remaining = (now - timestamp) * (1 - fraction) / (fraction - first)
        elif fraction > 0:
            self.reference = (fraction, now)
        _events.put((self.episode_id, "finalize" if finalizing else self.phase, fraction, elapsed, remaining))

    def solve_event(self, event):
        stage = event.get("stage")
        if stage == "course_generation":
            value = event["fraction"]
            # The contact QP iterations occupy 45–75% of the solver's event scale.
            if value == 0 and self.reference is not None:
                self.start = perf_counter()
                self.reference = None
                self.phase = "refine"
            if value < 0.45:
                return
            self.update(0.04 + 0.86 * min(1, (value - 0.45) / 0.30))
        elif stage == "two_ms_geometry_scan":
            self.update(0.90 + 0.09 * event["elapsed_fraction"])


@contextmanager
def batch_progress(context, jobs, output, callback):
    """Serialize callbacks, draining worker events even if a consumer raises."""
    if callback is None:
        yield None
        return
    events = context.SimpleQueue()

    def dispatch():
        listener = callback
        completed = 0
        for episode_id, phase, fraction, elapsed, remaining in iter(events.get, None):
            if phase == "complete":
                completed += 1
            if listener is None:
                continue
            try:
                listener({
                    "episode_id": episode_id, "phase": phase, "progress": fraction,
                    "elapsed_s": elapsed, "remaining_s": remaining,
                    "completed": completed, "total": len(jobs),
                    "directory": str(output), "path": str(output / episode_id / "episode.h5"),
                })
            except Exception as error:
                listener = None
                print(f"录制进度回调已停止：{error}", file=sys.stderr)

    thread = Thread(target=dispatch, name="terrasense-progress")
    thread.start()
    try:
        events.put((jobs[0].episode_id, "prepare", 0, 0, None))
        yield events
    finally:
        events.put(None)
        thread.join()
        events.close()
