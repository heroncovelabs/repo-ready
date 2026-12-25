"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example`` reads KEY=value lines (comments, quoted values and an
inline ``# type: int|bool|url|secret`` annotation).  ``check_env`` reports
missing, extra and mistyped keys.  Diagnostics never contain raw values of
secret-annotated or sensitive-named keys; only int/bool values of
non-sensitive keys are ever echoed.  Malformed input raises ``ValueError``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

TYPES = ("int", "bool", "url", "secret")
MASK = "***"
SENSITIVE_PARTS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class Spec:
    name: str
    default: str
    type: Optional[str]
    line: int


@dataclass(frozen=True)
class Finding:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    upper = name.upper()
    return any(p in upper for p in SENSITIVE_PARTS)


def _parse_comment(comment: str, lineno: int) -> Optional[str]:
    m = _TYPE_RE.match(comment.strip())
    if m is None:
        return None
    t = m.group(1).lower()
    if t not in TYPES:
        raise ValueError(f"line {lineno}: unknown type annotation {m.group(1)!r}")
    return t


def _parse_value(rest: str, lineno: int):
    """Return (value, comment_or_None)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        end = rest.find(q, 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[end + 1:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], (tail[1:] if tail else None)
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end():]
    return rest, None


def parse_env_example(text: str) -> Dict[str, Spec]:
    specs: Dict[str, Spec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key, rest = line.split("=", 1)
        key = key.strip()
        if not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid key name")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(rest, lineno)
        t = _parse_comment(comment, lineno) if comment is not None else None
        specs[key] = Spec(key, value, t, lineno)
    return specs


def _valid(type_: str, value: str) -> bool:
    if type_ == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if type_ == "bool":
        return value.lower() in _BOOLS
    if type_ == "url":
        try:
            parts = urlsplit(value)
            return bool(parts.scheme) and bool(parts.netloc) and not re.search(r"\s", value)
        except ValueError:
            return False
    if type_ == "secret":
        return value != ""
    return True


def _shown(spec: Spec, value: str) -> str:
    if spec.type in ("int", "bool") and not is_sensitive_name(spec.name):
        return repr(value)
    return MASK


def check_env(specs: Mapping[str, Spec], env: Mapping[str, str]) -> List[Finding]:
    findings: List[Finding] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            findings.append(Finding("missing", key, f"{key}: required key is missing"))
            continue
        value = env[key]
        if not isinstance(value, str):
            raise ValueError(f"value for {key} must be a string")
        if spec.type and not _valid(spec.type, value):
            findings.append(
                Finding(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {_shown(spec, value)}",
                )
            )
    for key in sorted(env):
        if key not in specs:
            findings.append(Finding("extra", key, f"{key}: undocumented key"))
    return findings


def render_report(findings: List[Finding]) -> str:
    if not findings:
        return "env contract: OK"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
