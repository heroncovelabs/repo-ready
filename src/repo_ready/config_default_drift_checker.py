"""Check that code defaults agree with example configuration templates.

A public repo or private repo often ships an example configuration file
(``config.example.json``, ``settings.example.toml``) next to the defaults that
the code actually applies.  The two drift apart silently.  This module compares
them and classifies every disagreement as a :class:`DefaultDrift`:

- ``"missing_from_template"``: the code defines a default the template omits;
- ``"unknown_in_template"``: the template sets a key the code does not know;
- ``"type_mismatch"``: both sides define the key with different value types;
- ``"value_mismatch"``: both sides define the key with the same type but
  different values.

Nested tables are flattened to dotted keys (``{"db": {"port": 1}}`` becomes
``db.port``); lists are compared as whole values.  Types follow the JSON/TOML
data model: booleans are never numbers, while integers and floats are both
numbers and compare by value, so ``8`` and ``8.0`` agree.

Templates are parsed with :mod:`json` or :mod:`tomllib`; code defaults may be a
mapping or a dataclass type.  Every result is sorted by key and kind, so the
output is deterministic.  Only the standard library is used.
"""

from __future__ import annotations

import dataclasses
import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "DefaultDrift",
    "DriftKind",
    "DriftReport",
    "MISSING_FROM_TEMPLATE",
    "TYPE_MISMATCH",
    "TemplateFormat",
    "UNKNOWN_IN_TEMPLATE",
    "VALUE_MISMATCH",
    "check_default_drift",
    "check_template_text",
    "defaults_from_dataclass",
    "detect_format",
    "flatten_config",
    "parse_template",
    "render_markdown",
    "render_report",
]

MISSING_FROM_TEMPLATE: Literal["missing_from_template"] = "missing_from_template"
UNKNOWN_IN_TEMPLATE: Literal["unknown_in_template"] = "unknown_in_template"
TYPE_MISMATCH: Literal["type_mismatch"] = "type_mismatch"
VALUE_MISMATCH: Literal["value_mismatch"] = "value_mismatch"

DriftKind = Literal[
    "missing_from_template", "unknown_in_template", "type_mismatch", "value_mismatch"
]
TemplateFormat = Literal["json", "toml"]

_KINDS = (MISSING_FROM_TEMPLATE, UNKNOWN_IN_TEMPLATE, TYPE_MISMATCH, VALUE_MISMATCH)
_FORMATS = ("json", "toml")
_SUFFIXES: dict[str, TemplateFormat] = {".json": "json", ".toml": "toml"}
_SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class DefaultDrift:
    """One key on which the code default and the template disagree.

    ``code_value`` and ``template_value`` hold the original values; the absent
    side of a ``missing_from_template`` or ``unknown_in_template`` record is
    ``None``.  ``kind`` is authoritative because a present side may hold
    ``None`` itself.
    """

    key: str
    kind: DriftKind
    code_value: Any = None
    template_value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TypeError("DefaultDrift key must be a non-empty string")
        if self.kind not in _KINDS:
            raise ValueError(f"unknown DefaultDrift kind: {self.kind!r}")


@dataclass(frozen=True)
class DriftReport:
    """All drift found between code defaults and one template."""

    template_name: str
    drifts: tuple[DefaultDrift, ...]

    @property
    def is_clean(self) -> bool:
        """Return ``True`` when the template matches the code defaults."""
        return not self.drifts

    def by_kind(self, kind: DriftKind) -> tuple[DefaultDrift, ...]:
        """Return the drift records of one ``kind`` in report order."""
        if kind not in _KINDS:
            raise ValueError(f"unknown DefaultDrift kind: {kind!r}")
        return tuple(drift for drift in self.drifts if drift.kind == kind)


def detect_format(filename: str) -> TemplateFormat:
    """Return the template format implied by ``filename``'s suffix.

    ``config.example.json`` is ``"json"`` and ``settings.toml`` is ``"toml"``;
    the suffix match is case-insensitive.  Raises :class:`ValueError` for any
    other suffix and :class:`TypeError` when ``filename`` is not a string.
    """
    if not isinstance(filename, str):
        raise TypeError("filename must be a string")
    lowered = filename.lower()
    for suffix, fmt in _SUFFIXES.items():
        if lowered.endswith(suffix):
            return fmt
    raise ValueError(f"cannot detect template format for {filename!r}")


def parse_template(text: str, fmt: TemplateFormat) -> dict[str, Any]:
    """Parse template ``text`` written in ``fmt`` (``"json"`` or ``"toml"``).

    The document must be a top-level object/table.  Raises :class:`TypeError`
    when ``text`` is not a string and :class:`ValueError` for an unknown
    format, malformed content, or a non-object JSON document.
    """
    if not isinstance(text, str):
        raise TypeError("template text must be a string")
    if fmt not in _FORMATS:
        raise ValueError(f"unsupported template format: {fmt!r}")
    if fmt == "toml":
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"invalid TOML template: {exc}") from exc
    try:
        document = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON template: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError("JSON template must be an object at the top level")
    return document


def flatten_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested mappings into a dict keyed by dotted paths.

    Keys that already contain dots are accepted, so pre-flattened defaults
    such as ``{"db.port": 5432}`` work unchanged.  Empty nested mappings are
    kept as leaf values so they are still compared.  Raises
    :class:`TypeError` for a non-mapping input or a non-string key and
    :class:`ValueError` for an empty key or two paths that flatten to the same
    dotted key.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    flat: dict[str, Any] = {}
    _flatten_into(config, "", flat)
    return flat


def defaults_from_dataclass(cls: type) -> dict[str, Any]:
    """Return the flattened defaults declared on dataclass type ``cls``.

    Fields with a ``default`` or ``default_factory`` contribute a value; a
    field without a default is skipped because the code supplies none.  Nested
    dataclass instances are converted to mappings before flattening.  Raises
    :class:`TypeError` when ``cls`` is not a dataclass type.
    """
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise TypeError("cls must be a dataclass type")
    defaults: dict[str, Any] = {}
    for field in dataclasses.fields(cls):
        if field.default is not dataclasses.MISSING:
            value = field.default
        elif field.default_factory is not dataclasses.MISSING:
            value = field.default_factory()
        else:
            continue
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = dataclasses.asdict(value)
        defaults[field.name] = value
    return flatten_config(defaults)


def check_default_drift(
    code_defaults: Mapping[str, Any],
    template: Mapping[str, Any],
    *,
    template_name: str = "template",
) -> DriftReport:
    """Compare ``code_defaults`` against a parsed ``template`` mapping.

    Both mappings are flattened with :func:`flatten_config` first.  Returns a
    :class:`DriftReport` whose records are sorted by key.  Raises the errors
    of :func:`flatten_config` for invalid mappings and :class:`TypeError` for
    an empty or non-string ``template_name``.
    """
    if not isinstance(template_name, str) or not template_name:
        raise TypeError("template_name must be a non-empty string")
    code = flatten_config(code_defaults)
    documented = flatten_config(template)

    drifts: list[DefaultDrift] = []
    for key in sorted(code.keys() | documented.keys()):
        if key not in documented:
            drifts.append(DefaultDrift(key, MISSING_FROM_TEMPLATE, code[key], None))
        elif key not in code:
            drifts.append(DefaultDrift(key, UNKNOWN_IN_TEMPLATE, None, documented[key]))
        elif _type_name(code[key]) != _type_name(documented[key]):
            drifts.append(DefaultDrift(key, TYPE_MISMATCH, code[key], documented[key]))
        elif not _values_equal(code[key], documented[key]):
            drifts.append(DefaultDrift(key, VALUE_MISMATCH, code[key], documented[key]))
    return DriftReport(template_name=template_name, drifts=tuple(drifts))


def check_template_text(
    code_defaults: Mapping[str, Any],
    text: str,
    filename: str,
) -> DriftReport:
    """Parse template ``text`` named ``filename`` and compare it to the defaults.

    The format is chosen by :func:`detect_format`; ``filename`` also becomes
    the report's ``template_name``.  Raises the errors of the functions used.
    """
    fmt = detect_format(filename)
    return check_default_drift(
        code_defaults, parse_template(text, fmt), template_name=filename
    )


def render_report(report: DriftReport) -> str:
    """Render ``report`` as plain text, one line per drift record.

    Each line reads ``<kind> <key>: code=<value> template=<value>`` with values
    in compact sorted-key JSON; absent sides render as ``<absent>``.  A clean
    report renders a single ``OK`` line.  Raises :class:`TypeError` when
    ``report`` is not a :class:`DriftReport`.
    """
    _require_report(report)
    if report.is_clean:
        return f"OK {report.template_name}: matches code defaults\n"
    return "".join(_render_line(drift) + "\n" for drift in report.drifts)


def render_markdown(report: DriftReport) -> str:
    """Render ``report`` as a Markdown summary signed by the maintainers.

    The table lists every drift record in report order; a clean report states
    that the template matches.  Raises :class:`TypeError` when ``report`` is not
    a :class:`DriftReport`.
    """
    _require_report(report)
    lines = [f"## Config default drift: `{report.template_name}`", ""]
    if report.is_clean:
        lines.append("The template matches every code default.")
    else:
        lines.append(f"Found {len(report.drifts)} drift record(s).")
        lines.extend(
            [
                "",
                "| Kind | Key | Code default | Template value |",
                "| --- | --- | --- | --- |",
            ]
        )
        for drift in report.drifts:
            code, documented = _render_sides(drift)
            lines.append(
                f"| {drift.kind} | `{drift.key}` | {_md_cell(code)} | {_md_cell(documented)} |"
            )
    lines.extend(["", f"-- {_SIGNATURE}", ""])
    return "\n".join(lines)


def _flatten_into(config: Mapping[str, Any], prefix: str, flat: dict[str, Any]) -> None:
    for key, value in config.items():
        if not isinstance(key, str):
            raise TypeError(f"config keys must be strings, got {type(key).__name__}")
        if not key:
            raise ValueError("config keys must be non-empty")
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            _flatten_into(value, path + ".", flat)
        elif path in flat:
            raise ValueError(f"duplicate flattened config key: {path!r}")
        else:
            flat[path] = dict(value) if isinstance(value, Mapping) else value


def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "table"
    return type(value).__name__


def _values_equal(left: Any, right: Any) -> bool:
    kind = _type_name(left)
    if kind != _type_name(right):
        return False
    if kind == "array":
        return len(left) == len(right) and all(map(_values_equal, left, right))
    if kind == "table":
        return left.keys() == right.keys() and all(
            _values_equal(left[key], right[key]) for key in left
        )
    if kind == "number" and left != right:
        return math.isnan(left) and math.isnan(right)
    return bool(left == right)


def _render_line(drift: DefaultDrift) -> str:
    code, documented = _render_sides(drift)
    return f"{drift.kind} {drift.key}: code={code} template={documented}"


def _render_sides(drift: DefaultDrift) -> tuple[str, str]:
    code = "<absent>" if drift.kind == UNKNOWN_IN_TEMPLATE else _display(drift.code_value)
    documented = (
        "<absent>" if drift.kind == MISSING_FROM_TEMPLATE else _display(drift.template_value)
    )
    return code, documented


def _display(value: object) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        )
    except ValueError:
        return repr(value)


def _md_cell(text: str) -> str:
    return "`" + text.replace("|", "\\|").replace("`", "'") + "`"


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON template: non-standard constant {name}")


def _require_report(report: object) -> None:
    if not isinstance(report, DriftReport):
        raise TypeError("report must be a DriftReport")
