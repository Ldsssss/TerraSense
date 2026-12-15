"""Render workbench sensor plots from the same physical samples used for recording."""

from xml.etree import ElementTree as ET

import numpy as np


def render_sensor_chart(workbench, kind, *, rig="both", left="thigh", right="thigh", waist=False):
    if kind == "tof" and rig in ("waist", "knee", "both"):
        sensors = workbench.tof_curve(workbench.sensor_config)["sensors"]
        series = []
        for mount, color in (("waist", "#81c7ef"), ("knee", "#f2c674")):
            if rig not in ("both", mount):
                continue
            curve = sensors[mount]
            values = np.where(curve["valid"], curve["distance_m"], np.nan)
            series.append((curve["time_s"], values, color, "none"))
        panels = [("m", series)]
    elif kind == "imu":
        selected = []
        for side, segment, dash in (("right", right, "none"), ("left", left, "5 3")):
            if segment == "off":
                continue
            if segment not in ("thigh", "shank", "foot"):
                raise ValueError("IMU 部位可选 thigh、shank、foot 或 off。")
            selected.append((f"{side}_{segment}", f"right_{segment}", dash))
        if waist:
            selected.append(("waist", "waist", "1 2"))
        curves = workbench.imu_curves(workbench.sensor_config)["sensors"] if selected else {}
        panels = []
        for channel, field, unit in (("euler", "euler_deg", "°"), ("accelerometer", "accelerometer_mps2", "m/s²"),
                                     ("gyroscope", "angular_velocity_rad_s", "rad/s")):
            series = []
            for name, config_key, dash in selected:
                if workbench.sensor_config["imus"][config_key]["channels"][channel]:
                    curve = curves[name]
                    for axis, color in zip("xyz", ("#efad84", "#86d6b9", "#88bdec")):
                        series.append((curve["time_s"], curve[field][axis], color, dash))
            if series:
                panels.append((unit, series))
    else:
        raise ValueError("请选择 ToF 或 IMU 曲线。")

    height = max(len(panels), 1) * 59
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 328 {height}",
                     fill="none", **{"font-family": "sans-serif", "font-size": "10"})
    def label(x, y, value):
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill="#b7c7c8").text = value
    if not panels:
        label(8, 28, "请选择 IMU 部位")
    for index, (unit, series) in enumerate(panels):
        offset = index * 59
        values = np.concatenate([np.asarray(v) for _, v, _, _ in series])
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        duration = max(float(t[-1]) for t, *_ in series)
        label(1, offset + 11, f"{high:.3g} {unit}")
        label(1, offset + 43, f"{low:.3g}")
        label(42, offset + 56, "0")
        label(277, offset + 56, f"{duration:.1f} s")
        ET.SubElement(svg, "path", d=f"M42 {offset + 7}h282 M42 {offset + 42}h282", stroke="#34444a")
        for times, samples, color, dash in series:
            parts = []
            start = True
            for time, value in zip(times, samples):
                if np.isfinite(value):
                    x = 42 + 282 * time / max(duration, 1e-12)
                    y = offset + 42 - 35 * (value - low) / max(high - low, 1e-12)
                    parts.append(f"{'M' if start else 'L'}{x:.1f},{y:.1f}")
                    start = False
                else:
                    start = True
            ET.SubElement(svg, "path", d=" ".join(parts), stroke=color,
                          **{"stroke-width": "1.2", "stroke-dasharray": dash})
    return ET.tostring(svg, encoding="utf-8")
