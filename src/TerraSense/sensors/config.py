"""Wearable sensor configuration and physical limits."""
from copy import deepcopy
from pathlib import Path

from TerraSense.configuration import check_fields, read_config_file, read_number, read_vector


SENSOR_OFFSET_LIMIT_M = 1.0
SENSOR_EULER_LIMIT_DEG = 180.0
SENSOR_AIM_DISTANCE_MIN_M = 0.1
SENSOR_AIM_DISTANCE_MAX_M = 5.0
TOF_MIN_DISTANCE_M = 0.01
TOF_MAX_DISTANCE_M = 10.0


def load_default_sensors():
    return read_config_file(Path(__file__).with_name("configs") / "default.json")["sensors"]


def _validate_sensor_config(values: dict) -> None:
    check_fields(values, "sensors", {"imus", "knee", "waist"})
    imus = values["imus"]
    imu_ids = {"right_thigh", "right_shank", "right_foot", "waist"}
    check_fields(imus, "sensors.imus", imu_ids)
    for sensor_id, sensor in imus.items():
        field = f"sensors.imus.{sensor_id}"
        fields = {"frequency_hz", "channels"}
        if sensor_id != "waist":
            fields.update(("position_m", "euler_deg"))
        check_fields(sensor, field, fields)
        if sensor_id != "waist":
            _validate_sensor_pose(sensor, field)
        _validate_sensor_frequency(sensor["frequency_hz"], f"{field}.frequency_hz")
        channels = sensor["channels"]
        check_fields(channels, f"{field}.channels", {"accelerometer", "gyroscope", "euler"})
        if any(type(enabled) is not bool for enabled in channels.values()):
            raise ValueError(f"{field}.channels 的各通道须为布尔值")
        if not any(channels.values()):
            raise ValueError(f"{field}.channels 至少选择一个显示通道")

    for rig_id, anchor in (("knee", "right_shank"), ("waist", "upper_body")):
        rig = values[rig_id]
        field = f"sensors.{rig_id}"
        required_rig_fields = {"anchor_body", "aim_distance_m", "aim_lateral_m", "rgb", "tof"}
        check_fields(rig, field, required_rig_fields)
        if rig["anchor_body"] != anchor:
            raise ValueError(f"{field}.anchor_body 固定为 {anchor}")
        aim_distance_m = read_number(rig["aim_distance_m"], f"{field}.aim_distance_m")
        if not SENSOR_AIM_DISTANCE_MIN_M <= aim_distance_m <= SENSOR_AIM_DISTANCE_MAX_M:
            raise ValueError(
                f"{field}.aim_distance_m 须在 {SENSOR_AIM_DISTANCE_MIN_M:g}–"
                f"{SENSOR_AIM_DISTANCE_MAX_M:g} m 内"
            )
        aim_lateral_m = read_number(rig["aim_lateral_m"], f"{field}.aim_lateral_m")
        if abs(aim_lateral_m) > SENSOR_OFFSET_LIMIT_M:
            raise ValueError(f"{field}.aim_lateral_m 须在 ±{SENSOR_OFFSET_LIMIT_M:g} m 内")

        for sensor_id in ("rgb", "tof"):
            sensor_field = f"{field}.{sensor_id}"
            sensor = rig[sensor_id]
            required = {"position_m", "euler_deg", "frequency_hz", "aim_mode"}
            if sensor_id == "rgb":
                required.add("resolution_px")
            check_fields(sensor, sensor_field, required)
            if sensor["aim_mode"] not in {"distance", "angle"}:
                raise ValueError(f"{sensor_field}.aim_mode 须为 distance 或 angle")
            _validate_sensor_pose(sensor, sensor_field)
            _validate_sensor_frequency(sensor["frequency_hz"], f"{sensor_field}.frequency_hz")
            if sensor_id == "rgb":
                resolution = sensor["resolution_px"]
                if resolution != [640, 480] or any(type(value) is not int for value in resolution):
                    raise ValueError(f"{sensor_field}.resolution_px 按录制协议固定为 [640, 480]")


def validate_sensor_document(document):
    """Resolve the wearable configuration shared by the workbench and recorder."""
    check_fields(document, "sensor_config", {"schema_version", "label", "sensors"})
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("传感器配置版本须为整数 1。")
    if not isinstance(document["label"], str) or not document["label"].strip():
        raise ValueError("传感器配置需要显示名。")
    return document | {"sensors": validate_sensor_config(document["sensors"])}


def validate_sensor_config(values: dict) -> dict:
    """Validate and copy a standalone sensor configuration object."""
    if not isinstance(values, dict):
        raise ValueError("sensors 须为对象。")
    sensors = deepcopy(values)
    imus = sensors.get("imus")
    if isinstance(imus, dict) and "waist" not in imus:
        imus["waist"] = load_default_sensors()["imus"]["waist"]
    _validate_sensor_config(sensors)
    return sensors


def _validate_sensor_frequency(value: object, field: str) -> None:
    if type(value) is not int or not 1 <= value <= 500:
        raise ValueError(f"{field} 须为 1–500 Hz 的整数")


def _validate_sensor_pose(sensor: dict, field: str) -> None:
    position = read_vector(sensor["position_m"], f"{field}.position_m", 3)
    angles = read_vector(sensor["euler_deg"], f"{field}.euler_deg", 3)
    if any(abs(value) > SENSOR_OFFSET_LIMIT_M for value in position):
        raise ValueError(f"{field}.position_m 各轴须在 ±{SENSOR_OFFSET_LIMIT_M:g} m 内")
    if any(abs(value) > SENSOR_EULER_LIMIT_DEG for value in angles):
        raise ValueError(f"{field}.euler_deg 各轴须在 ±{SENSOR_EULER_LIMIT_DEG:g}° 内")
