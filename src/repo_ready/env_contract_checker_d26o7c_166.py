"""Check a runtime environment mapping against a ``.env.example`` contract.

Deterministic and pure standard library. Diagnostics never contain raw values of
secret-annotated (``# type: secret``) or sensitive-named variables.

Line syntax: ``NAME=value  # type: int|bool|url|secret`` plus optional
``# optional`` marker. Values may be single or double quoted. Blank lines and
full-line comments are ignored. Anything else raises :class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "***"
SENSITIVE_PARTS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "_KEY", "APIKEY",
                   "PRIVATE_KEY", "CREDENTIAL", "ACCESS_KEY")

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_LINE = re.compile(r"(?:export\s+)?([^=\s]+)\s*=(.*)\Z")
_TYPE = re.compile(r"\btype\s*:\s*([^\s,;]+)")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+\S*\Z")


@dataclass(frozen=True)
class Spec:
    name: str
    type: str = "str"
    required: bool = True
    default: str = ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    kind: str  # missing | extra | type_mismatch
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    upper = name.upper()
    return any(p in upper for p in SENSITIVE_PARTS)


def mask_value(name: str, value: str, spec: Spec | None = None) -> str:
    if is_sensitive_name(name) or (spec is not None and spec.sensitive):
        return MASK
    return value


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        q = rest[0]
        end = rest.find(q, 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[end + 1:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return rest[1:end], tail[1:]
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[:m.start()].strip(), rest[m.end():]
    return rest, ""


def parse_env_example(text: str) -> dict[str, Spec]:
    """Parse ``.env.example`` text into ``{name: Spec}`` (fail-closed)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    specs: dict[str, Spec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m or not _NAME.match(m.group(1)):
            raise ValueError(f"line {lineno}: malformed entry")
        name = m.group(1)
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(m.group(2), lineno)
        typ = "str"
        tm = _TYPE.search(comment)
        if tm:
            typ = tm.group(1).lower()
            if typ not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {typ!r}")
        elif comment.strip() and not re.fullmatch(r"\s*optional\s*", comment):
            pass  # free-form comment
        optional = bool(re.search(r"\boptional\b", comment))
        default = "" if (typ == "secret" or is_sensitive_name(name)) else value
        specs[name] = Spec(name, typ, not optional, default)
    return specs


def _type_ok(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if typ == "bool":
        return value.strip().lower() in _BOOLS
    if typ == "url":
        return _URL.match(value.strip()) is not None
    if typ == "secret":
        return value != ""
    return True


def check_env(specs: Mapping[str, Spec], env: Mapping[str, str]) -> list[Finding]:
    """Return sorted findings for missing, extra and mistyped variables."""
    out: list[Finding] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                out.append(Finding("missing", name, f"{name}: required key is missing"))
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string")
        if not _type_ok(spec.type, value):
            shown = mask_value(name, value, spec)
            out.append(Finding("type_mismatch", name,
                               f"{name}: expected {spec.type}, got {shown!r}"))
    for name in sorted(set(env) - set(specs)):
        out.append(Finding("extra", name, f"{name}: undocumented key"))
    return out


def format_report(findings: list[Finding]) -> str:
    if not findings:
        return "env contract: ok"
    return "\n".join(f"[{f.kind}] {f.message}" for f in findings)
