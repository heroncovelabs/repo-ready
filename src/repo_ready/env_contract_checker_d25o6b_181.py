"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example`` reads an example file (comments, quoted values and
inline ``# type: int|bool|url|secret`` annotations) into a contract.
``check_env`` validates a candidate mapping against it and reports missing
required keys, undocumented extra keys and type mismatches.  Values of
secret-annotated or sensitive-named keys are masked in every diagnostic.
Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvSpec",
    "Issue",
    "check_env",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
TYPES = ("str", "int", "bool", "url", "secret")
_SENSITIVE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_KEY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    key: str
    default: str
    type: str = "str"
    required: bool = True
    secret: bool = False


@dataclass(frozen=True)
class Issue:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    return bool(_SENSITIVE.search(key))


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        i = 1
        out = []
        while i < len(rest):
            c = rest[i]
            if c == "\\" and quote == '"' and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == quote:
                tail = rest[i + 1 :].strip()
                return "".join(out), tail[1:].strip() if tail.startswith("#") else ""
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end() :].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse example text into ``{key: EnvSpec}`` (later duplicates win).

    A ``# type: X`` annotation sits inline after the value or on a comment
    line directly above the key.  ``optional`` in the note marks a key as
    not required.
    """
    specs: dict[str, EnvSpec] = {}
    pending: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            pending = []
            continue
        if line.startswith("#"):
            pending.append(line[1:].strip())
            continue
        m = _KEY.match(line)
        if not m:
            raise ValueError(f"line {lineno}: not a KEY=value line")
        key = m.group(1)
        value, comment = _split_value(m.group(2))
        note = " ".join(pending + [comment])
        pending = []
        typ = "str"
        tm = _TYPE.search(note)
        if tm:
            typ = tm.group(1).lower()
            if typ not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {typ!r} for {key}")
        required = not re.search(r"\boptional\b", note, re.I)
        secret = typ == "secret" or is_sensitive_name(key)
        specs[key] = EnvSpec(key, value, typ, required, secret)
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    v = value.strip()
    if spec.type == "int":
        if not re.fullmatch(r"[+-]?\d+", v):
            return "expected int"
    elif spec.type == "bool":
        if v.lower() not in _BOOLS:
            return "expected bool"
    elif spec.type == "url":
        try:
            p = urlsplit(v)
        except ValueError:
            return "expected url"
        if not p.scheme or not p.netloc or re.search(r"\s", v):
            return "expected url"
    elif spec.type == "secret":
        if not v:
            return "expected non-empty secret"
    return None


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Issue]:
    """Validate ``env``; issues are ordered by kind then key."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            if spec.required:
                issues.append(Issue("missing", key, f"{key}: required key is missing"))
            continue
        value = str(env[key])
        err = _type_error(spec, value)
        if err:
            shown = MASK if spec.secret else repr(value)
            issues.append(Issue("type", key, f"{key}: {err}, got {shown}"))
    for key in sorted(env):
        if key not in specs:
            issues.append(Issue("extra", key, f"{key}: undocumented key"))
    order = {"missing": 0, "type": 1, "extra": 2}
    issues.sort(key=lambda i: (order[i.kind], i.key))
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    lines = [f"env contract: {len(issues)} issue(s)"]
    lines += [f"- [{i.kind}] {i.message}" for i in issues]
    return "\n".join(lines)
