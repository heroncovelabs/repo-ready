"""Deterministic .env.example vs runtime environment contract checker.

All diagnostics mask secret-annotated or sensitive-named values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

MASK = "***"
VALID_TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH)", re.I
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class Spec:
    key: str
    type: str = "str"
    default: str = ""
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Issue:
    kind: str  # missing | extra | type
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    return bool(SENSITIVE_RE.search(key))


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) from text after '='."""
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
                return "".join(out), rest[i + 1 :]
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :]
    if rest.startswith("#"):
        return "", rest
    return rest, ""


def parse_env_example(text: str) -> dict[str, Spec]:
    """Parse .env.example text into specs, preserving file order."""
    specs: dict[str, Spec] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, rest = line.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            continue
        value, comment = _split_value(rest)
        m = _TYPE_RE.search(comment)
        typ = m.group(1).lower() if m else "str"
        if typ not in VALID_TYPES:
            typ = "str"
        specs[key] = Spec(key, typ, value, required=value == "")
    return specs


def _type_error(spec: Spec, value: str) -> str | None:
    t = spec.type
    if t == "int":
        if not re.fullmatch(r"[+-]?\d+", value.strip()):
            return "expected int"
    elif t == "bool":
        if value.strip().lower() not in _BOOLS:
            return "expected bool"
    elif t == "url":
        p = urlparse(value.strip())
        if not p.scheme or not p.netloc:
            return "expected url"
    elif t == "secret":
        if value == "":
            return "expected non-empty secret"
    return None


def _show(spec: Spec | None, key: str, value: str) -> str:
    sensitive = spec.sensitive if spec else is_sensitive_name(key)
    return MASK if sensitive else repr(value)


def check_env(
    specs: Mapping[str, Spec], env: Mapping[str, str], *, strict_extra: bool = True
) -> list[Issue]:
    """Validate env against specs; returns issues sorted deterministically."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            if spec.required:
                issues.append(Issue("missing", key, f"{key}: missing required key"))
            continue
        value = str(env[key])
        if value == "" and not spec.required:
            continue
        err = _type_error(spec, value)
        if err:
            issues.append(
                Issue("type", key, f"{key}: {err}, got {_show(spec, key, value)}")
            )
    if strict_extra:
        for key in sorted(k for k in env if k not in specs):
            shown = _show(None, key, str(env[key]))
            issues.append(
                Issue("extra", key, f"{key}: undocumented key (value {shown})")
            )
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    lines = [f"env contract: {len(issues)} issue(s)"]
    lines += [f"  [{i.kind}] {i.message}" for i in issues]
    return "\n".join(lines)
