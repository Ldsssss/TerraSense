"""Failures reported by the shared route planning and generation backend."""


class WalkGenerationError(ValueError):
    stage = "generation"

    def __init__(self, message, *, kind="unspecified", **details):
        super().__init__(message)
        self.kind = kind
        self.details = details


class WalkParameterError(WalkGenerationError):
    stage = "parameter"


class WalkFootprintError(WalkGenerationError):
    stage = "footprint"


def describe_walk_failure(error):
    labels = {"parameter": "步态参数检查", "footprint": "落脚几何预检",
              "solver": "连续轨迹求解", "readback": "轨迹回放复验"}
    return {"stage": error.stage, "label": labels.get(error.stage, "行走轨迹生成"),
            "kind": error.kind, "details": error.details}
