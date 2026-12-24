"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text into :class:`EnvSpec`
entries (comments, quoted values and inline ``# type: int|bool|url|secret``
annotations are supported).  ``check_env`` validates a candidate mapping
against those entries and reports missing required keys, extra undocumented
keys and type mismatches as :class:`Issue` objects.

Values of secret-annotated or sensitive-named keys are never included in any
diagnostic; they are rendered as :data:`MASK`.  Only the standard library is
used and identical input always yields identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvSpec",
    "Issue",
    "check_env",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "******"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)",
    re.IGNORECASE,
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"#.*\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of the contract."""

    name: str
    type: str = "str"
    default: str = ""
    required: bool = True
    secret: bool = False


@dataclass(frozen=True)
class Issue:
    """One diagnostic; ``message`` never contains a raw secret value."""

    kind: str  # "missing" | "extra" | "type"
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_RE.search(name))


def mask_value(value: object) -> str:
    """Return the fixed mask, regardless of the value."""
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        out = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                return "".join(out), rest[i + 1 :].strip()
            out.append(ch)
            i += 1
        return "".join(out), ""  # unterminated: take the rest
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{name: EnvSpec}`` (file order).

    A ``# type: X`` comment on the line, or alone on the preceding line,
    sets the type.  Unknown types raise ``ValueError``.  A comment containing
    the word ``optional`` marks the key as not required.
    """
    specs: dict[str, EnvSpec] = {}
    pending_type: str | None = None
    pending_optional = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            pending_type, pending_optional = None, False
            continue
        if line.startswith("#"):
            m = _TYPE_RE.search(line)
            if m:
                pending_type = m.group(1).lower()
            if _OPTIONAL_RE.search(line):
                pending_optional = True
            continue
        m = _LINE_RE.match(line)
        if not m:
            raise ValueError(f"line {lineno}: not a KEY=value entry")
        name = m.group(1)
        value, comment = _split_value(m.group(2))
        tm = _TYPE_RE.search(comment)
        typ = tm.group(1).lower() if tm else pending_type
        optional = pending_optional or bool(_OPTIONAL_RE.search(comment))
        pending_type, pending_optional = None, False
        if typ is None:
            typ = "secret" if is_sensitive_name(name) else "str"
        if typ not in TYPES:
            raise ValueError(f"line {lineno}: unknown type for {name}")
        secret = typ == "secret" or is_sensitive_name(name)
        specs[name] = EnvSpec(
            name=name,
            type=typ,
            default=value,
            required=not optional,
            secret=secret,
        )
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    """Return a reason the value is invalid for its type, or ``None``."""
    if spec.type == "int":
        return None if _INT_RE.match(value.strip()) else "expected int"
    if spec.type == "bool":
        return None if value.strip().lower() in _BOOLS else "expected bool"
    if spec.type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected url"
        if parts.scheme and parts.netloc and not any(c.isspace() for c in value.strip()):
            return None
        return "expected url"
    if spec.type == "secret":
        return None if value.strip() else "expected non-empty secret"
    return None


def check_env(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[Issue]:
    """Validate ``env`` against ``specs``; issues sorted by (kind, name)."""
    issues: list[Issue] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                issues.append(Issue("missing", name, f"{name}: missing required key"))
            continue
        value = str(env[name])
        reason = _type_error(spec, value)
        if reason:
            shown = MASK if spec.secret or is_sensitive_name(name) else repr(value)
            issues.append(
                Issue("type", name, f"{name}: {reason}, got {shown}")
            )
    for name in sorted(env):
        if name not in specs:
            issues.append(Issue("extra", name, f"{name}: undocumented key"))
    order = {"missing": 0, "type": 1, "extra": 2}
    issues.sort(key=lambda i: (order[i.kind], i.name))
    return issues


def format_report(issues: list[Issue]) -> str:
    """Render issues as deterministic text."""
    if not issues:
        return "env contract: OK"
    lines = [f"env contract: {len(issues)} issue(s)"]
    lines += [f"[{i.kind}] {i.message}" for i in issues]
    return "\n".join(lines)
