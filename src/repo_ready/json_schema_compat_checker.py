"""Lightweight JSON Schema backwards-compatibility checker.

Pure standard library.  :func:`check_schema_compat` compares an ``old`` and a
``new`` schema (already-parsed mappings) and reports changes that can break
existing producers of documents valid under ``old``:

- ``required-added``: a property became newly required;
- ``property-removed``: a property present in ``old`` is gone in ``new``;
- ``enum-narrowed``: an enum lost one or more allowed values.

Nested ``properties``, ``items`` (single schema) and ``$defs``/``definitions``
are walked.  Output is sorted and deterministic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

RULE_REQUIRED_ADDED = "required-added"
RULE_PROPERTY_REMOVED = "property-removed"
RULE_ENUM_NARROWED = "enum-narrowed"


@dataclass(frozen=True)
class CompatIssue:
    rule: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "path": self.path, "message": self.message}


def _as_dict(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _required(schema: Mapping[str, Any]) -> list[str]:
    req = schema.get("required")
    if isinstance(req, (list, tuple)):
        return [r for r in req if isinstance(r, str)]
    return []


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _compare(old: Any, new: Any, path: str, out: list[CompatIssue]) -> None:
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return

    old_props = _as_dict(old.get("properties"))
    new_props = _as_dict(new.get("properties"))

    for name in sorted(set(_required(new)) - set(_required(old))):
        out.append(CompatIssue(
            RULE_REQUIRED_ADDED, f"{path}/required/{name}",
            f"property '{name}' is newly required",
        ))

    for name in sorted(old_props):
        if name not in new_props:
            out.append(CompatIssue(
                RULE_PROPERTY_REMOVED, f"{path}/properties/{name}",
                f"property '{name}' was removed",
            ))
        else:
            _compare(old_props[name], new_props[name],
                     f"{path}/properties/{name}", out)

    old_enum = old.get("enum")
    new_enum = new.get("enum")
    if isinstance(old_enum, list) and isinstance(new_enum, list):
        kept = {_key(v) for v in new_enum}
        removed = sorted(_key(v) for v in old_enum if _key(v) not in kept)
        if removed:
            out.append(CompatIssue(
                RULE_ENUM_NARROWED, f"{path}/enum",
                "enum no longer allows: " + ", ".join(removed),
            ))

    if "items" in old and "items" in new:
        _compare(old["items"], new["items"], f"{path}/items", out)

    for kw in ("$defs", "definitions"):
        old_defs = _as_dict(old.get(kw))
        new_defs = _as_dict(new.get(kw))
        for name in sorted(old_defs):
            if name in new_defs:
                _compare(old_defs[name], new_defs[name],
                         f"{path}/{kw}/{name}", out)


def check_schema_compat(old: Any, new: Any) -> list[CompatIssue]:
    """Return the sorted list of breaking changes from ``old`` to ``new``."""
    out: list[CompatIssue] = []
    _compare(old, new, "#", out)
    return sorted(out, key=lambda i: (i.path, i.rule, i.message))


def is_backward_compatible(old: Any, new: Any) -> bool:
    return not check_schema_compat(old, new)


def render_report(issues: list[CompatIssue]) -> str:
    if not issues:
        return "Schema is backwards compatible."
    lines = [f"{len(issues)} breaking change(s):"]
    lines += [f"- [{i.rule}] {i.path}: {i.message}" for i in issues]
    return "\n".join(lines)
