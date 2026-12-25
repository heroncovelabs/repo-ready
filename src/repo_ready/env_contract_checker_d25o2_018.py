"""Deterministic .env.example vs runtime environment contract checker.

Diagnostics never contain raw values of secret-annotated or sensitive-named keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.IGNORECASE
)
MASK = "****"
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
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
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    return bool(SENSITIVE_NAME_RE.search(key))


def mask_value(value: object) -> str:
    return MASK if value not in (None, "") else ""


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) from the text after '='."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        out = []
        i = 1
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
        return "".join(out), ""
    m = re.search(r"(?:^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text. A preceding comment line may carry ``# type: X``."""
    specs: dict[str, EnvSpec] = {}
    pending_type: str | None = None
    pending_optional = False
    for raw in text.splitlines():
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
            continue
        key = m.group(1)
        value, comment = _split_value(m.group(2))
        typ = pending_type
        tm = _TYPE_RE.search(comment)
        if tm:
            typ = tm.group(1).lower()
        optional = pending_optional or bool(_OPTIONAL_RE.search(comment))
        if typ not in TYPES:
            typ = "str"
        specs[key] = EnvSpec(key, value, typ, not optional)
        pending_type, pending_optional = None, False
    return specs


def _valid(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        p = urlparse(value.strip())
        return bool(p.scheme) and bool(p.netloc)
    return True


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Issue]:
    """Validate ``env`` against ``specs``; issues are sorted deterministically."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            if spec.required:
                issues.append(Issue("missing", key, "required key is not set"))
            continue
        value = str(env[key])
        if not _valid(spec.type, value):
            shown = MASK if spec.sensitive else repr(value)
            issues.append(Issue("type_mismatch", key, f"expected {spec.type}, got {shown}"))
    for key in sorted(set(env) - set(specs)):
        issues.append(Issue("extra", key, "key is not documented in .env.example"))
    return sorted(issues, key=lambda i: (i.key, i.kind))


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    return "\n".join(["env contract: FAILED"] + [f"- {i}" for i in issues])


def check_text(example_text: str, env: Mapping[str, str]) -> list[Issue]:
    return check_env(parse_env_example(example_text), env)
