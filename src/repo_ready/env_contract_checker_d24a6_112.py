"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text (comments, quoted values,
inline ``# type: int|bool|url|secret`` annotations).  ``check_env`` validates
a candidate mapping against the contract.  Every diagnostic masks values of
secret-annotated or sensitive-named keys, so raw secrets never appear in
output.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

VALID_TYPES = ("str", "int", "bool", "url", "secret")
MASK = "***"
SENSITIVE_PATTERN = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)",
    re.IGNORECASE,
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    default: str
    type: str
    required: bool
    line: int


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


def is_sensitive(key: str, type_: str = "str") -> bool:
    return type_ == "secret" or bool(SENSITIVE_PATTERN.search(key))


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) from the text after ``=``."""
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
                return "".join(out), rest[i + 1 :].strip()
            out.append(c)
            i += 1
        return rest[1:], ""
    if rest.startswith("#"):
        return "", rest
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{key: EnvSpec}`` (file order).

    A key is optional when its comment contains ``optional``; otherwise it is
    required.  Unknown type names raise ``ValueError``.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if not m:
            raise ValueError(f"line {lineno}: invalid syntax")
        key, rest = m.group(1), m.group(2)
        value, comment = _split_value(rest)
        type_ = "str"
        required = True
        if comment:
            tm = _TYPE_RE.search(comment)
            if tm:
                type_ = tm.group(1).lower()
                if type_ not in VALID_TYPES:
                    raise ValueError(f"line {lineno}: unknown type {type_!r} for {key}")
            if re.search(r"\boptional\b", comment, re.IGNORECASE):
                required = False
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        specs[key] = EnvSpec(key, value, type_, required, lineno)
    return specs


def _type_error(type_: str, value: str) -> str | None:
    if type_ == "int":
        return None if re.fullmatch(r"[+-]?\d+", value.strip()) else "expected int"
    if type_ == "bool":
        return None if value.strip().lower() in _BOOLS else "expected bool"
    if type_ == "url":
        v = value.strip()
        p = urlparse(v)
        ok = bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", v)
        return None if ok else "expected url"
    if type_ == "secret":
        return None if value != "" else "expected non-empty secret"
    return None


def check_env(spec: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Issue]:
    """Validate ``env`` against ``spec``; issues are ordered deterministically."""
    issues: list[Issue] = []
    for key in sorted(spec):
        s = spec[key]
        if key not in env:
            if s.required:
                issues.append(Issue("missing", key, f"{key}: missing required key"))
            continue
        value = str(env[key])
        err = _type_error(s.type, value)
        if err:
            shown = MASK if is_sensitive(key, s.type) else repr(value)
            issues.append(
                Issue("type", key, f"{key}: {err}, got {shown} (type: {s.type})")
            )
    for key in sorted(env):
        if key not in spec:
            issues.append(Issue("extra", key, f"{key}: undocumented key"))
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract OK"
    return "\n".join(f"[{i.kind}] {i.message}" for i in issues)


def check_text(example_text: str, env: Mapping[str, str]) -> str:
    return format_report(check_env(parse_env_example(example_text), env))
