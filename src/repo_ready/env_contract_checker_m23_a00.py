"""Check a runtime environment mapping against a ``.env.example`` contract.

Line format: ``KEY=value  # type: int|bool|url|secret``.  Blank lines and
full-line comments are ignored; values may be single or double quoted.  Keys
without a type annotation are plain strings.  Unknown types and malformed
lines raise :class:`ValueError`.  Every key in the example is required.

Diagnostics never contain raw values of secret-annotated or sensitive-named
keys (they are replaced by ``MASK``); URL values are never echoed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

MASK = "***"
TYPES = ("int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|(^|_)KEY($|_))",
    re.IGNORECASE,
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^#\s*type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_BOOLS = {"true", "false", "1", "0", "yes", "no"}
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+\S*$")
_INT_RE = re.compile(r"^[+-]?\d+$")


@dataclass(frozen=True)
class EnvSpec:
    key: str
    value: str
    type: str  # "str" or one of TYPES

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.key, self.type)


@dataclass(frozen=True)
class Diagnostic:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive(key: str, type_name: str = "str") -> bool:
    return type_name == "secret" or bool(SENSITIVE_RE.search(key))


def mask_value(key: str, value: object, type_name: str = "str") -> str:
    """Return the value for display, masked when sensitive or a URL."""
    if is_sensitive(key, type_name) or type_name == "url":
        return MASK
    return str(value)


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return (value, trailing comment) for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        i = 1
        out = []
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1:].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {lineno}: unexpected text after quoted value")
                return "".join(out), rest
            out.append(ch)
            i += 1
        raise ValueError(f"line {lineno}: unterminated quoted value")
    m = re.search(r"\s#", raw)
    if m:
        return raw[: m.start()].strip(), raw[m.start():].strip()
    if raw.startswith("#"):
        return "", raw
    return raw, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key, _, rest = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(rest, lineno)
        type_name = "str"
        if comment:
            m = _TYPE_RE.match(comment)
            if m:
                type_name = m.group(1).lower()
                if type_name not in TYPES:
                    raise ValueError(f"line {lineno}: unknown type {m.group(1)!r}")
        specs[key] = EnvSpec(key, value, type_name)
    return specs


def _type_ok(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.match(value))
    if type_name == "bool":
        return value.lower() in _BOOLS
    if type_name == "url":
        return bool(_URL_RE.match(value))
    if type_name == "secret":
        return value != ""
    return True


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Diagnostic]:
    """Validate ``env`` against ``specs``; deterministic, sorted output."""
    out: list[Diagnostic] = []
    for key in sorted(specs):
        spec = specs[key]
        if key not in env:
            out.append(Diagnostic("missing", key, f"{key}: required key is missing"))
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"environment value for {key} must be a string")
        if not _type_ok(spec.type, value):
            shown = mask_value(key, value, spec.type)
            out.append(
                Diagnostic(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {shown}",
                )
            )
    for key in sorted(k for k in env if k not in specs):
        out.append(Diagnostic("extra", key, f"{key}: undocumented key"))
    return out


def check_env_text(example_text: str, env: Mapping[str, str]) -> list[Diagnostic]:
    return check_env(parse_env_example(example_text), env)


def format_report(diagnostics: list[Diagnostic]) -> str:
    if not diagnostics:
        return "env contract: OK"
    return "\n".join(f"[{d.kind}] {d.message}" for d in diagnostics)
