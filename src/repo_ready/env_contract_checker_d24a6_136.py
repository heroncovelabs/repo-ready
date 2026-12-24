"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text supporting comments,
quoted values and inline type annotations such as ``# type: int``
(``str``, ``int``, ``bool``, ``url`` or ``secret``).  A key with a non-empty
default is optional; a key with an empty value is required unless annotated
``# optional``.  ``check_env`` validates a candidate mapping and reports
missing, extra and mistyped keys.  Values of secret-annotated or
sensitive-named keys are always masked in diagnostics.  Standard library only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

__all__ = [
    "EnvContractError",
    "EnvSpec",
    "Issue",
    "MASK",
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
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


class EnvContractError(ValueError):
    """Raised for malformed ``.env.example`` content."""


@dataclass(frozen=True)
class EnvSpec:
    key: str
    type: str
    default: str
    required: bool
    secret: bool


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    return bool(SENSITIVE_RE.search(key))


def mask_value(value: object) -> str:
    """Return a fixed mask that reveals nothing about the value."""
    return MASK


def _split_value(rest: str) -> tuple[str, str]:
    """Split text after ``=`` into (value, trailing comment)."""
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
        raise EnvContractError("unterminated quoted value")
    if rest.startswith("#"):
        return "", rest
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        key, rest = line.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {lineno}: invalid key")
        if key in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {key}")
        try:
            value, comment = _split_value(rest)
        except EnvContractError as exc:
            # Never echo the raw value.
            raise EnvContractError(f"line {lineno}: {exc}") from None
        typ = "str"
        m = _TYPE_RE.search(comment)
        if m:
            typ = m.group(1).lower()
            if typ not in TYPES:
                raise EnvContractError(f"line {lineno}: unknown type {typ!r}")
        optional = bool(re.search(r"#.*\boptional\b", comment, re.I))
        specs[key] = EnvSpec(
            key=key,
            type=typ,
            default=value,
            required=(value == "" and not optional),
            secret=(typ == "secret" or is_sensitive_name(key)),
        )
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    t = spec.type
    if t == "int":
        if not re.fullmatch(r"[+-]?\d+", value.strip()):
            return "expected int"
    elif t == "bool":
        if value.strip().lower() not in _BOOLS:
            return "expected bool"
    elif t == "url":
        p = urlparse(value.strip())
        if not p.scheme or not p.netloc or re.search(r"\s", value.strip()):
            return "expected url"
    elif t == "secret":
        if value == "":
            return "expected non-empty secret"
    return None


def check_env(
    spec: Mapping[str, EnvSpec] | str, env: Mapping[str, str]
) -> list[Issue]:
    """Validate ``env`` against the contract; issues are sorted and masked."""
    if isinstance(spec, str):
        spec = parse_env_example(spec)
    issues: list[Issue] = []
    for key in sorted(spec):
        s = spec[key]
        if key not in env:
            if s.required:
                issues.append(Issue("missing", key, f"{key}: required key is missing"))
            continue
        value = str(env[key])
        if value == "" and not s.required and s.type != "secret":
            continue
        err = _type_error(s, value)
        if err:
            shown = MASK if s.secret else repr(value)
            issues.append(Issue("type", key, f"{key}: {err}, got {shown}"))
        elif value == "" and s.required:
            issues.append(Issue("missing", key, f"{key}: required key is empty"))
    for key in sorted(set(env) - set(spec)):
        shown = MASK if is_sensitive_name(key) else repr(str(env[key]))
        issues.append(Issue("extra", key, f"{key}: undocumented key (value {shown})"))
    return issues


def format_issues(issues: list[Issue]) -> str:
    return "\n".join(f"[{i.kind}] {i.message}" for i in issues)
