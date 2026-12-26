"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text into :class:`Spec`
entries (comments, quoted values and ``# type: int|bool|url|secret``
annotations are supported).  ``check_env`` validates a candidate mapping and
returns sorted :class:`Issue` records.  Values of secret-annotated or
sensitive-named keys are always masked in diagnostics.  Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "Issue",
    "Spec",
    "check_env",
    "format_issues",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class Spec:
    name: str
    type: str = "str"
    default: str = ""
    required: bool = True
    sensitive: bool = False


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_RE.search(name))


def mask_value(value: object) -> str:
    """Return a fixed mask; never reveals content or length."""
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        q = rest[0]
        out: list[str] = []
        i = 1
        while i < len(rest):
            c = rest[i]
            if q == '"' and c == "\\" and i + 1 < len(rest):
                nxt = rest[i + 1]
                out.append({"n": "\n", "t": "\t"}.get(nxt, nxt))
                i += 2
                continue
            if c == q:
                return "".join(out), rest[i + 1 :]
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    return rest, ""


def parse_env_example(text: str) -> dict[str, Spec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    A ``# type: X`` annotation may trail the line or sit on the comment line
    directly above.  ``# optional`` marks a key as not required.
    """
    specs: dict[str, Spec] = {}
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            pending = ""
            continue
        if line.startswith("#"):
            pending = line
            continue
        m = _LINE_RE.match(line)
        if not m:
            pending = ""
            continue
        name, rest = m.group(1), m.group(2)
        value, comment = _split_value(rest)
        ann = f"{pending} {comment}"
        tm = _TYPE_RE.search(ann)
        typ = tm.group(1).lower() if tm else "str"
        if typ not in TYPES:
            raise ValueError(f"unknown type {typ!r} for {name}")
        optional = bool(re.search(r"#\s*optional\b", ann, re.I))
        specs[name] = Spec(
            name=name,
            type=typ,
            default=value,
            required=not optional,
            sensitive=typ == "secret" or is_sensitive_name(name),
        )
        pending = ""
    return specs


def _type_ok(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        v = value.strip()
        try:
            p = urlsplit(v)
        except ValueError:
            return False
        return bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", v)
    if typ == "secret":
        return value != ""
    return True


def check_env(specs: Mapping[str, Spec], env: Mapping[str, str]) -> list[Issue]:
    """Validate ``env`` against ``specs``; issues are sorted by (kind, name)."""
    issues: list[Issue] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                issues.append(Issue("missing", name, f"{name}: missing required key"))
            continue
        value = str(env[name])
        if not _type_ok(spec.type, value):
            shown = mask_value(value) if spec.sensitive else repr(value)
            issues.append(
                Issue("type", name, f"{name}: expected {spec.type}, got {shown}")
            )
    for name in sorted(env):
        if name not in specs:
            issues.append(Issue("extra", name, f"{name}: undocumented key"))
    order = {"missing": 0, "extra": 1, "type": 2}
    return sorted(issues, key=lambda i: (order[i.kind], i.name))


def format_issues(issues: list[Issue]) -> str:
    return "\n".join(f"[{i.kind}] {i.message}" for i in issues)
