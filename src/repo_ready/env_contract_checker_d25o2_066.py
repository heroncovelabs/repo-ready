"""Deterministic ``.env.example`` vs runtime environment contract checker.

Pure standard library.  Secret values never appear in diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.I)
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
    return bool(SENSITIVE_RE.search(key))


def _split_value(rest: str) -> tuple[str, str]:
    """Return (value, trailing comment) for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        out = []
        i = 1
        while i < len(rest):
            c = rest[i]
            if c == "\\" and q == '"' and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if c == q:
                return "".join(out), rest[i + 1 :].strip()
            out.append(c)
            i += 1
        return "".join(out), ""
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.start() :].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text.

    A ``# type: X`` annotation may trail the line or sit on the preceding
    comment line.  ``# optional`` marks a key as not required.
    """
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
            if re.search(r"\boptional\b", line, re.I):
                pending_optional = True
            continue
        m = _LINE_RE.match(line)
        if not m:
            continue
        key, rest = m.group(1), m.group(2)
        value, comment = _split_value(rest)
        tm = _TYPE_RE.search(comment)
        typ = tm.group(1).lower() if tm else pending_type
        if typ is None:
            typ = "secret" if is_sensitive_name(key) else "str"
        if typ not in TYPES:
            typ = "str"
        optional = pending_optional or bool(re.search(r"\boptional\b", comment, re.I))
        specs[key] = EnvSpec(key, value, typ, not optional)
        pending_type, pending_optional = None, False
    return specs


def _type_ok(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        p = urlparse(value.strip())
        return bool(p.scheme) and bool(p.netloc)
    return True


def _safe(spec: EnvSpec | None, key: str, value: object) -> str:
    if (spec is not None and spec.sensitive) or is_sensitive_name(key):
        return MASK
    return repr(str(value))


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, object]) -> list[Issue]:
    """Validate ``env`` against ``specs``; issues are sorted deterministically."""
    issues: list[Issue] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env or env[key] is None or str(env[key]) == "":
            if spec.required:
                issues.append(Issue("missing", key, "required key is not set"))
            continue
        val = str(env[key])
        if not _type_ok(spec.type, val):
            issues.append(
                Issue(
                    "type_mismatch",
                    key,
                    f"expected {spec.type}, got {_safe(spec, key, val)}",
                )
            )
    for key in sorted(k for k in env if k not in specs):
        issues.append(
            Issue("extra", key, f"undocumented key (value {_safe(None, key, env[key])})")
        )
    return issues


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "env contract: OK"
    return "\n".join(
        [f"env contract: {len(issues)} issue(s)"] + [str(i) for i in issues]
    )
