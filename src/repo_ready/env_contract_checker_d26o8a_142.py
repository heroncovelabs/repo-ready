"""Deterministic .env.example vs runtime environment contract checker.

All diagnostics mask secret-annotated or sensitive-named values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
MASK = "****"
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    default: str
    type: str = "str"
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Issue:
    kind: str  # missing | extra | type_mismatch | unknown_type
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    return bool(SENSITIVE_RE.search(key))


def mask(value: str) -> str:
    """Mask a value; reveals only whether it is empty."""
    return MASK if value else "<empty>"


def _split_value(rest: str) -> tuple[str, str]:
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        out = []
        i = 1
        while i < len(rest):
            c = rest[i]
            if q == '"' and c == "\\" and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == q:
                return "".join(out), rest[i + 1:]
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start():]
    if rest.startswith("#"):
        return "", rest
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text. Annotation: ``KEY=val # type: int|bool|url|secret``.

    A preceding ``# type: X`` comment line also applies to the next key.
    ``# optional`` in the inline comment marks a key as not required.
    """
    specs: dict[str, EnvSpec] = {}
    pending: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            pending = None
            continue
        if line.startswith("#"):
            m = _TYPE_RE.search(line)
            if m:
                pending = m.group(1).lower()
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        key = m.group(1)
        value, comment = _split_value(m.group(2))
        tm = _TYPE_RE.search(comment)
        typ = tm.group(1).lower() if tm else (pending or "str")
        pending = None
        required = not re.search(r"\boptional\b", comment, re.I)
        specs[key] = EnvSpec(key, value, typ, required)
    return specs


def _valid(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        p = urlparse(value.strip())
        return bool(p.scheme and p.netloc)
    if typ == "secret":
        return value != ""
    return True


def check_env(spec: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Issue]:
    """Return sorted issues; messages never contain raw sensitive values."""
    issues: list[Issue] = []
    for key in sorted(spec):
        s = spec[key]
        if s.type not in TYPES:
            issues.append(Issue("unknown_type", key, f"unknown type '{s.type}'"))
            continue
        if key not in env:
            if s.required:
                issues.append(Issue("missing", key, "required key is missing"))
            continue
        val = env[key]
        if not _valid(s.type, val):
            shown = mask(val) if s.sensitive else repr(val)
            issues.append(
                Issue("type_mismatch", key, f"expected {s.type}, got {shown}")
            )
    for key in sorted(set(env) - set(spec)):
        shown = mask(env[key]) if is_sensitive_name(key) else repr(env[key])
        issues.append(Issue("extra", key, f"undocumented key (value {shown})"))
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract OK"
    return "\n".join(str(i) for i in issues)
