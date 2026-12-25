"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  Values of secret-annotated
(``# type: secret``) or sensitive-named keys are always rendered as ``***``
in every diagnostic, so raw values never appear in output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_PARTS = (
    "SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE", "AUTH",
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^\s*type\s*:\s*(\S+)\s*$")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str = "str"
    optional: bool = False


@dataclass(frozen=True)
class Diagnostic:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    upper = name.upper()
    return any(part in upper for part in SENSITIVE_PARTS)


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return (value, trailing comment) from text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[end + 1:].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return raw[1:end], rest[1:]
    m = re.search(r"(^|\s)#", raw)
    if m:
        return raw[:m.start()].strip(), raw[m.end():]
    return raw, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs.  Malformed input raises ValueError."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[7:].lstrip()
        if "=" not in stripped:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, _, rest = stripped.partition("=")
        name = name.strip()
        if not _NAME_RE.match(name):
            raise ValueError(f"line {lineno}: invalid key name")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        _, comment = _split_value(rest, lineno)
        typ = "str"
        optional = False
        for part in comment.split(";"):
            part = part.strip()
            if not part:
                continue
            if part == "optional":
                optional = True
                continue
            m = _TYPE_RE.match(part)
            if not m:
                continue  # ordinary comment text
            typ = m.group(1)
            if typ not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {typ!r}")
        specs[name] = EnvSpec(name, typ, optional)
    return specs


def _valid(typ: str, value: str) -> bool:
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if typ == "bool":
        return value.lower() in _BOOLS
    if typ == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc) and not re.search(r"\s", value)
    if typ == "secret":
        return value != ""
    return True


def _is_masked(spec: EnvSpec | None, name: str) -> bool:
    return (spec is not None and spec.type == "secret") or is_sensitive_name(name)


def mask_value(value: object, masked: bool) -> str:
    return MASK if masked else repr(value)


def check_env(
    contract: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``env`` against ``contract``; sorted, masked diagnostics."""
    out: list[Diagnostic] = []
    for name in sorted(contract):
        spec = contract[name]
        if name not in env:
            if not spec.optional:
                out.append(Diagnostic("missing", name, f"{name}: required key is missing"))
            continue
        value = env[name]
        if not isinstance(value, str) or not _valid(spec.type, value):
            shown = mask_value(value, _is_masked(spec, name))
            out.append(Diagnostic(
                "type_mismatch", name,
                f"{name}: expected {spec.type}, got {shown}",
            ))
    for name in sorted(set(env) - set(contract)):
        shown = mask_value(env[name], is_sensitive_name(name))
        out.append(Diagnostic("extra", name, f"{name}: undocumented key (value {shown})"))
    return out


def check_env_example(example_text: str, env: Mapping[str, str]) -> list[Diagnostic]:
    return check_env(parse_env_example(example_text), env)


def format_report(diagnostics: list[Diagnostic]) -> str:
    if not diagnostics:
        return "env contract: OK"
    lines = [f"env contract: {len(diagnostics)} problem(s)"]
    lines += [f"- [{d.kind}] {d.message}" for d in diagnostics]
    return "\n".join(lines)
