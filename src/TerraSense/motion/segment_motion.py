"""Resolve horizontal, heel-referenced walking targets for each terrain instance."""

import math
import re
from decimal import Decimal

from TerraSense.configuration import check_fields
from TerraSense.motion.course_pose import METHOD_ID as COURSE_POSE_METHOD_ID
from TerraSense.motion.gait import WALK_PARAMETER_LIMITS, validate_walk_config
from .individual_gait import SUPPORT_FIELD, resolve_rate_limits, validate_individual
from .gait import _DOUBLE_SUPPORT_FRACTION
from TerraSense.motion.walk_errors import WalkParameterError
from TerraSense.terrains.config import TERRAIN_CODE_TO_KIND, TERRAIN_KINDS


SEGMENT_FIELDS = {
    'step_length_m': ('后跟水平单步长', 'm', 0.001),
    'cadence_spm': ('触地事件步频', '步/min', 0.1),
    'step_width_m': ('后跟步宽', 'm', 0.001),
    'toe_out_deg': ('足尖外展角', '°', 0.1),
}
_GROUPS = {'defaults', 'terrains', 'segments'}


def _check_fields(fields):
    if not isinstance(fields, dict) or set(fields) - SEGMENT_FIELDS.keys():
        raise ValueError('分段运动配置存在无效输入字段。')
    for key, value in fields.items():
        try:
            valid = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f'{key} 须为有限数值。')
        if key in ('step_length_m', 'cadence_spm'):
            if value <= 0 or not math.isfinite(60 / value):
                raise ValueError(f'{key} 须为可计算步时或步频的有限正数。')
        else:
            low, high = WALK_PARAMETER_LIMITS[key]
            if not low <= value <= high:
                raise ValueError(f'{key} 超出行走输入范围。')


def _check_groups(config, check_values=_check_fields):
    if not isinstance(config, dict) or set(config) - _GROUPS:
        raise ValueError('分段运动配置分组无效。')
    check_values(config.get('defaults', {}))
    for group in ('terrains', 'segments'):
        entries = config.get(group, {})
        if not isinstance(entries, dict):
            raise ValueError('分段运动配置的覆盖项须按地形类型或路段标识保存。')
        for key, values in entries.items():
            if not isinstance(key, str) or not key.strip() or (group == 'terrains' and key not in TERRAIN_KINDS):
                raise ValueError(f'无效的运动配置标识 {key}。')
            if group == "segments" and not re.fullmatch(r"0|-?[1-9][0-9]*", key):
                raise ValueError(f"segment_motion.segments.{key} 须使用整数段号。")
            check_values(values)


def validate_segment_motion(document):
    config = document.get('segment_motion', {})
    if not isinstance(config, dict):
        raise ValueError('分段运动配置须为对象。')
    _check_groups(config)
    return config


def _parse_motion(document):
    """Validate a complete motion document and return its effective global parameters."""
    check_fields(document, "", {"method_id", "parameters"}, {"segment_motion", "individual", "rate_limits"})
    if document["method_id"] != COURSE_POSE_METHOD_ID:
        raise ValueError(f"运动偏好 method_id 须为 {COURSE_POSE_METHOD_ID}。")
    config = validate_segment_motion(document)
    _check_groups(document.get("individual", {}), validate_individual)
    limits = resolve_rate_limits(document.get("rate_limits", {}))
    return validate_walk_config(document["parameters"]), config, limits


def validate_motion_preference(document):
    return _parse_motion(document)[0]


def prepare_segment_edit(document):
    """Return the current segmented-walking configuration for in-place edits."""
    document.setdefault('segment_motion', {})
    return validate_segment_motion(document)


def unmatched_segment_ids(terrain, motion):
    configured = {key for name in ("segment_motion", "individual")
                  for key in motion.get(name, {}).get("segments", {})}
    available = {str(row["segment_id"]) for row in terrain["segments"]}
    return sorted(configured - available, key=int)


def _scope_entries(config, terrain_code, segment_id):
    return (config.get('defaults', {}), config.get('terrains', {}).get(terrain_code, {}),
            config.get('segments', {}).get(str(segment_id), {}))


def _derive_step_length_m(numerator, denominator):
    """Derive decimal step length from the global speed and cadence inputs."""
    return float(60 * Decimal(str(numerator)) / Decimal(str(denominator)))


def resolve_motion(terrain_config, walk_document):
    params, config, limits = _parse_motion(walk_document)
    individual = walk_document.get("individual", {})
    base = {k: params[k] for k in SEGMENT_FIELDS if k != 'step_length_m'}
    base['step_length_m'] = _derive_step_length_m(params['speed_mps'], params['cadence_spm'])
    rows = []
    for index, segment in enumerate(terrain_config.values['segments']):
        terrain_code, segment_id = segment['terrain'], segment['segment_id']
        terrain = TERRAIN_CODE_TO_KIND[terrain_code]
        values = base.copy()
        sources = dict.fromkeys(base, 'parameters')
        scopes = {}
        for scope, changes in zip(('defaults', 'terrain', 'segment'),
                                  _scope_entries(config, terrain_code, segment_id)):
            values.update(changes)
            sources.update(dict.fromkeys(changes, scope))
            step_time = 60 / values['cadence_spm']
            prediction = values['step_length_m'] * (values['cadence_spm'] / 60)
            if not math.isfinite(prediction) or prediction <= 0 or not math.isfinite(step_time):
                raise WalkParameterError('步长与事件步频组合产生不可表示的步时或预测步速。', kind='clock_resolution')
            keys = set(changes)
            scopes[scope] = dict(values=values.copy(), sources=sources.copy(), overrides=sorted(keys),
                                 predicted_speed_mps=prediction, step_time_s=step_time)
        preferences = {SUPPORT_FIELD: _DOUBLE_SUPPORT_FRACTION}
        for fields in _scope_entries(individual, terrain_code, segment_id):
            preferences.update(fields)
        rows.append(dict(individual=preferences, rate_limits=limits.copy(),
                         segment_index=index, segment_id=segment_id, terrain=terrain,
                         terrain_code=terrain_code,
                         geometry=dict(segment['params']), gait_pattern='step_over_step' if terrain.startswith('stairs_') else 'alternating',
                         **values, sources=sources | {'speed_mps': 'derived'}, scopes=scopes,
                         requested_step_length_m=values['step_length_m'], requested_cadence_spm=values['cadence_spm'],
                         speed_mps=prediction, predicted_speed_mps=prediction, step_time_s=step_time,
                         input_protocol='heel_step_length_event_cadence'))
    return params, rows


def resolve_segment_motion(terrain_config, walk_document):
    return resolve_motion(terrain_config, walk_document)[1]


# Several simultaneous candidate/replay buffers retain full double-precision
# state, force, torque, and foot measurements at every physics tick.
_MAX_NATIVE_FRAMES = 250_000


def check_segment_plan_size(rows, sample_rate_hz, timestep_s):
    """Bound the actual initial plan before allocating footprints or dense native traces."""
    native_frames = 0.
    for row in rows:
        length = row['step_length_m']
        period = row['step_time_s']
        if not math.isfinite(period) or period < 2 * timestep_s:
            raise WalkParameterError(
                f"第 {row['segment_index'] + 1} 段初始步时 {period:g} s 无法区分离地和触地两个物理时刻。",
                kind='clock_resolution', field='cadence_spm', physics_step_s=float(timestep_s))
        geometry = row['geometry']
        treads = geometry.get('step_count', 0)
        span = geometry.get('length_m', treads * geometry.get('tread_depth_m', 0.))
        span += 2 * geometry.get('landing_length_m', 0.)
        # Include first/last footprints and the individual treads. The planning
        # clock is allocated before timing is adjusted to the reachable heel prints.
        estimated_steps = max(treads, span / length) + 3
        native_frames += estimated_steps * period * max(1 / timestep_s, sample_rate_hz)
        if not math.isfinite(native_frames) or native_frames > _MAX_NATIVE_FRAMES:
            raise WalkParameterError(
                f"分段初始时钟预计超过单次规划的 {_MAX_NATIVE_FRAMES} 帧存储预算（至第 {row['segment_index'] + 1} 段）。",
                kind='plan_capacity', field='step_length_m', max_frames=_MAX_NATIVE_FRAMES)
