"""Read JSON and round-trip annotated JSONC configuration files."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re


_LEXEME = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/|[{}\[\],:]|[^\s{}\[\],:"/]+')
_COMMENTS = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/')


def mask_comments(text):
    """Mask comments while retaining string literals and source locations."""
    return _COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else re.sub(r'[^\r\n]', ' ', m[0]), text)


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"重复字段 {name}")
        result[name] = value
    return result


def parse_json_object(content):
    value = json.loads(content, object_pairs_hook=_unique_fields)
    if not isinstance(value, dict):
        raise ValueError("内容须为 JSON 对象")
    return value


def read_config_file(path):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
        return parse_json_object(mask_comments(text) if path.suffix.lower() == ".jsonc" else text)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


@dataclass
class _AnnotatedValue:
    value: object
    start: int
    end: int = 0
    children: dict = field(default_factory=dict)
    before: list = field(default_factory=list)
    after: list = field(default_factory=list)
    opening: list = field(default_factory=list)
    closing: list = field(default_factory=list)


def _read_annotations(source, values):
    """Attach inline comments to the preceding member, and full lines to the next."""
    tokens = iter(_LEXEME.finditer(source))
    token = next(tokens, None)

    def take():
        nonlocal token
        current = token
        token = next(tokens, None)
        return current

    def comments(after=None):
        found = []
        while token is not None and token[0].startswith('/'):
            if after is not None and '\n' in source[after:token.start()]:
                break
            current = take()
            found.append(current[0])
            after = current.end() if after is not None else None
        return found

    def parse(value):
        first = take()
        node = _AnnotatedValue(value, first.start(), first.end())
        if first[0] not in ('[', '{'):
            return node
        close = ']' if first[0] == '[' else '}'
        node.opening = comments(first.end())
        while True:
            before = comments()
            if token[0] == close:
                node.closing = before
                node.end = take().end()
                return node
            key = len(node.children)
            if isinstance(value, dict):
                key = json.loads(take()[0])
                before.extend(comments())
                take()  # colon
                before.extend(comments())
            child = parse(value[key])
            child.before = before
            child.after = comments(child.end)
            node.children[key] = child
            between = comments()
            if token[0] == ',':
                child.after.extend(between)
                comma = take()
                child.after.extend(comments(comma.end()))
            else:
                node.closing = between
                node.end = take().end()
                return node

    comments()
    return parse(values)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _array_annotations(node, values):
    # Segment identity survives moves and edits. Other arrays use unchanged values
    # first, then their original index for edits such as a coordinate adjustment.
    keyed = {child.value['segment_id']: child for child in node.children.values()
             if isinstance(child.value, dict) and 'segment_id' in child.value}
    equal = defaultdict(deque)
    for i, child in node.children.items():
        equal[_json(child.value)].append(i)
    selected, used = {}, set()
    for i, value in enumerate(values):
        if isinstance(value, dict) and 'segment_id' in value:
            selected[i] = keyed.get(value['segment_id'])
        elif equal[_json(value)]:
            j = equal[_json(value)].popleft()
            selected[i] = node.children[j]
            used.add(j)
    for i in range(len(values)):
        if i not in selected and i not in used:
            selected[i] = node.children.get(i)
    return selected


def serialize_config(path, values):
    """Keep comments with their fields and route segments across structural edits."""
    path = Path(path)
    formatted = json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.suffix.lower() != ".jsonc" or not path.is_file():
        return formatted
    source = path.read_text(encoding="utf-8")
    root = _read_annotations(source, parse_json_object(mask_comments(source)))

    def render(value, node, depth):
        if node is not None and _json(node.value) == _json(value):
            return source[node.start:node.end]
        if not isinstance(value, (list, dict)):
            return _json(value)
        indent = "  " * depth
        child_indent = indent + "  "
        mapping = isinstance(value, dict)
        opening, closing = ('{', '}') if mapping else ('[', ']')
        entries = list(value.items() if mapping else enumerate(value))
        old = {}
        if node is not None and type(node.value) is type(value):
            old = node.children if mapping else _array_annotations(node, value)
        lines = [opening]
        if node and node.opening:
            lines[0] += '  ' + ('\n' + child_indent).join(node.opening)
        for index, (key, item) in enumerate(entries):
            child = old.get(key)
            if child:
                lines.extend(child_indent + comment for comment in child.before)
            line = child_indent + (_json(key) + ': ' if mapping else '') + render(item, child, depth + 1)
            if index + 1 < len(entries):
                line += ','
            if child and child.after:
                line += '  ' + ('\n' + child_indent).join(child.after)
            lines.append(line)
        if node:
            lines.extend(child_indent + comment for comment in node.closing)
        if len(lines) == 1 and lines[0] == opening:
            return opening + closing
        return '\n'.join([*lines, indent + closing])

    return source[:root.start] + render(values, root, 0) + source[root.end:]


def check_fields(values: object, field: str, required: set[str], optional: set[str] | None = None) -> None:
    if not isinstance(values, dict):
        raise ValueError(f"{field} 须为对象")
    prefix = f"{field}." if field else ""
    missing = sorted(required - values.keys())
    if missing:
        raise ValueError(f"缺少字段 {prefix}{missing[0]}")
    unexpected = sorted(values.keys() - required - (optional or set()))
    if unexpected:
        raise ValueError(f"未知字段 {prefix}{unexpected[0]}")


def read_number(value: object, field: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} 须为有限数值")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} 须为有限数值") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} 须为有限数值")
    return number


def read_vector(value: object, field: str, length: int) -> tuple:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{field} 须为包含 {length} 个数值的数组")
    return tuple(read_number(item, f"{field}[{index}]") for index, item in enumerate(value))
