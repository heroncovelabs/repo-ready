"""Check a runtime environment mapping against a ``.env.example`` contract.

Every key documented in the example file is required.  Types come from an
inline annotation comment (``KEY=value  # type: int``); allowed types are
``str`` (default), ``int``, ``bool``, ``url`` and ``secret``.  Values of
secret-typed or sensitive-named keys are always masked in diagnostics.
Malformed example input raises :class:`ValueError` (never echoing values).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
_SENSITIVE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|KEY|CREDENTIAL|PRIVATE|AUTH|SIGNATURE",
    re.IGNORECASE,
)
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_COMMENT = re.compile(r"^\s*type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://[^\s/?#]+[^\s]*$")
_INT = re.compile(r"^[+-]?\d+$")


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str = "str"
    default: str = ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE.search(name))


def mask_value(value: object) -> str:
    return MASK


def _parse_comment(comment: str, lineno: int) -> str | None:
    m = _TYPE_COMMENT.match(comment)
    if not m:
        return None
    t = m.group(1).lower()
    if t not in TYPES:
        raise ValueError(f"line {lineno}: unknown type annotation")
    return t


def _parse_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return (value, comment text or '')."""
    rest = rest.lstrip()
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
                break
            out.append(c)
            i += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[i + 1:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(out), tail[1:] if tail else ""
    m = re.search(r"\s#", " " + rest)
    if m:
        idx = m.start()  # index in rest equals idx (offset by the prefix space)
        return rest[:idx].strip(), rest[idx + 1:]
    return rest.strip(), ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, rest = line.split("=", 1)
        name = name.strip()
        if not _NAME.match(name):
            raise ValueError(f"line {lineno}: invalid variable name")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _parse_value(rest, lineno)
        vtype = _parse_comment(comment, lineno) if comment.strip() else None
        specs[name] = EnvSpec(name, vtype or "str", value)
    return specs


def _type_ok(vtype: str, value: str) -> bool:
    if vtype == "int":
        return bool(_INT.match(value.strip()))
    if vtype == "bool":
        return value.strip().lower() in _BOOLS
    if vtype == "url":
        return bool(_URL.match(value.strip()))
    if vtype == "secret":
        return value != ""
    return True


def check_env(
    specs: Mapping[str, EnvSpec], candidate: Mapping[str, object]
) -> list[Finding]:
    """Validate ``candidate`` against ``specs``; sorted, masked findings."""
    findings: list[Finding] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in candidate:
            findings.append(Finding("missing", name, f"{name}: required key is missing"))
            continue
        value = candidate[name]
        if not isinstance(value, str):
            ok = False
        else:
            ok = _type_ok(spec.type, value)
        if not ok:
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                Finding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in sorted(k for k in candidate if k not in specs):
        findings.append(Finding("extra", str(name), f"{name}: undocumented key"))
    return findings


def format_report(findings: list[Finding]) -> str:
    if not findings:
        return "env contract: OK"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
