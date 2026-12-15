"""Assign route labels at IMU sampling times from the adjoining two footprints."""
import mujoco
import numpy as np

from TerraSense.terrains.course import build_course_layout


# The leading footprint assigns a transition to the upcoming terrain.
# The trailing footprint assigns it to the preceding terrain.
IMU_LABEL_FOOTPRINT = "front"


def segment_at_position(x_m, layout, segments):
    if not np.isfinite(x_m) or not segments:
        return "NONE", -1
    index = min(range(len(layout)), key=lambda i: max(layout[i].start_x_m - x_m, 0., x_m - layout[i].end_x_m))
    segment = segments[index]
    return segment["terrain"], int(segment["segment_id"])


class FootprintLabels:
    def __init__(self, model, trajectory, terrain, mode=None):
        self.mode = IMU_LABEL_FOOTPRINT if mode is None else mode
        if self.mode not in ("front", "rear"):
            raise ValueError("IMU_LABEL_FOOTPRINT 须为 front 或 rear")
        self.clock = trajectory.time_s
        self.layout = build_course_layout(terrain)
        self.segments = terrain.values["segments"]
        with np.load(trajectory.path, allow_pickle=False) as archive:
            self.contacts = np.asarray(archive["foot_contact"], dtype=bool)
            foot_targets = archive["foot_targets_m"]
        self.future_x = np.full(self.contacts.shape, np.nan)
        self.previous_x = np.full(self.contacts.shape, np.nan)
        sites = [model.site(f"{side}_sole_ref").id for side in ("left", "right")]
        data = mujoco.MjData(model)

        def sole_x(frame, side):
            data.qpos[:] = trajectory.qpos[frame]
            mujoco.mj_kinematics(model, data)
            return data.site_xpos[sites[side], 0]

        for side in (0, 1):
            stance = self.contacts[:, side]
            boundaries = np.flatnonzero(np.diff(np.r_[True, stance, True]))
            for first, end in boundaries.reshape(-1, 2):
                if first:
                    self.previous_x[first:end, side] = sole_x(first - 1, side)
                if end < len(stance):
                    self.future_x[first:end, side] = foot_targets[end, side, 0]

    def at(self, time_s, sole_positions_x):
        frame = int(np.clip(np.searchsorted(self.clock, time_s + 1e-10, side="right") - 1, 0, len(self.clock) - 1))
        stance = self.contacts[frame]
        front = int(np.argmax(sole_positions_x))
        if stance.all():
            x = sole_positions_x[front if self.mode == "front" else 1 - front]
        elif stance.any():
            support = int(np.argmax(stance))
            x = self.future_x[frame, 1 - support] if self.mode == "front" else sole_positions_x[support]
        else:
            x = self.future_x[frame, front] if self.mode == "front" else self.previous_x[frame, 1 - front]
        return segment_at_position(x, self.layout, self.segments)
