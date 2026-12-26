"""Deterministic .env.example vs runtime environment contract checker.

Diagnostics never contain raw values of secret-annotated or sensitive-named keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

MASK = "****"
VALID_TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.IGNORECASE
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    type: str = "str"
    default: str = ""
    required: bool = True
    secret: bool = False


@dataclass(frozen=True)
class Issue:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive(key: str, type_name: str = "str") -> bool:
    return type_name == "secret" or bool(SENSITIVE_RE.search(key))


def mask(value: object) -> str:
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) for the text after '='."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        i = 1
        out = []
        while i < len(rest):
            c = rest[i]
            if quote == '"' and c == "\\" and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == quote:
                return "".join(out), rest[i + 1 :]
            out.append(c)
            i += 1
        return rest[1:], ""
    if rest.startswith("#"):
        return "", rest
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        key = m.group(1)
        value, comment = _split_value(m.group(2))
        tm = _TYPE_RE.search(comment)
        type_name = tm.group(1).lower() if tm else "str"
        if type_name not in VALID_TYPES:
            type_name = "str"
        specs[key] = EnvSpec(
            key=key,
            type=type_name,
            default=value,
            required=value == "",
            secret=is_sensitive(key, type_name),
        )
    return specs


def _type_ok(type_name: str, value: str) -> bool:
    v = value.strip()
    if type_name == "int":
        return re.fullmatch(r"[+-]?\d+", v) is not None
    if type_name == "bool":
        return v.lower() in _BOOLS
    if type_name == "url":
        p = urlparse(v)
        return bool(p.scheme) and bool(p.netloc) and " " not in v
    if type_name == "secret":
        return v != ""
    return True


def _show(spec: EnvSpec, value: object) -> str:
    return mask(value) if spec.secret else repr(str(value))


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Issue]:
    """Validate env against specs; issues are ordered deterministically."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env or str(env[key]) == "":
            if spec.required:
                issues.append(Issue("missing", key, f"{key}: required key is missing"))
            continue
        value = str(env[key])
        if not _type_ok(spec.type, value):
            issues.append(
                Issue(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {_show(spec, value)}",
                )
            )
    for key in sorted(env):
        if key not in specs:
            shown = mask(env[key]) if is_sensitive(key) else repr(str(env[key]))
            issues.append(Issue("extra", key, f"{key}: undocumented key (value {shown})"))
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract OK"
    return "\n".join(f"[{i.kind}] {i.message}" for i in issues)


def check_text(example_text: str, env: Mapping[str, str]) -> list[Issue]:
    return check_env(parse_env_example(example_text), env)
