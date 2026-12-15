"""Render the recorder's progress events on stderr."""

import math
import sys


class RecordingProgressBar:
    def __init__(self):
        self.last = {}
        self.inline = sys.stderr.isatty()
        self.width = 0

    def __call__(self, event):
        key = event["episode_id"]
        phase = event["phase"]
        percent = int(100 * event["progress"])
        previous = self.last.get(key)
        if previous is None:
            self._write(event["path"])
        if not self.inline and previous == (phase, percent // 5):
            return
        self.last[key] = (phase, percent // 5)
        stage = {"prepare": "准备", "solve": "轨迹求解", "refine": "接触调整",
                 "record": "录制", "finalize": "写入", "complete": "已保存", "fail": "失败"}[phase]
        done = event["completed"]
        if phase == "fail":
            self._write(f"{key} {stage}")
            return
        filled = percent // 5
        bar = "#" * filled + "-" * (20 - filled)
        seconds = event["remaining_s"]
        eta = "估算中" if seconds is None else f"预计剩余 {math.ceil(seconds)} 秒"
        self._write(f"{done}/{event['total']} {key} {stage} [{bar}] {percent:3d}% {eta}",
                    refresh=phase != "complete")

    def _write(self, line, *, refresh=False):
        if self.inline:
            clear = "\r" + " " * self.width + "\r" if self.width else ""
            self.width = len(line.encode("utf-8")) if refresh else 0
            line = clear + line
        print(line, file=sys.stderr, end="" if self.inline and refresh else "\n", flush=True)
