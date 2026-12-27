"""Check a runtime environment mapping against a .env.example contract.

Diagnostics never contain raw values of secret-annotated or sensitive-named keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_PARTS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE", "AUTH")

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"(?:^|#)\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_BOOL_WORDS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


class EnvContractError(ValueError):
    """Raised for a malformed .env.example file or candidate mapping."""


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str = "str"
    example: str = ""

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True)
class Diagnostic:
    kind: str  # "missing" | "extra" | "type_mismatch"
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive(name: str, type_: str = "str") -> bool:
    upper = name.upper()
    return type_ == "secret" or any(p in upper for p in SENSITIVE_PARTS)


def mask_value(value: object) -> str:
    """Fixed-width mask: reveals neither content nor length."""
    return MASK


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return (value, comment) for the text after '='."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        out = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and quote == '"' and i + 1 < len(raw):
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1:].strip()
                if rest and not rest.startswith("#"):
                    raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
                return "".join(out), rest[1:].strip()
            out.append(ch)
            i += 1
        raise EnvContractError(f"line {lineno}: unterminated quoted value")
    match = re.search(r"(^|\s)#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.end():].strip()
    return raw, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text into a name -> EnvSpec mapping."""
    if not isinstance(text, str):
        raise EnvContractError("env example must be a string")
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        name, _, raw = line.partition("=")
        name = name.strip()
        if not _NAME_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid key name")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_ = "str"
        if comment:
            m = _TYPE_RE.search(comment)
            if m:
                type_ = m.group(1).lower()
                if type_ not in TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type {type_!r}")
        spec = EnvSpec(name, type_, value)
        specs[name] = spec
    return specs


def _valid(type_: str, value: str) -> bool:
    if type_ == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if type_ == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if type_ == "url":
        try:
            parsed = urlparse(value.strip())
        except ValueError:
            return False
        return bool(parsed.scheme) and bool(parsed.netloc) and not re.search(r"\s", value.strip())
    if type_ == "secret":
        return value != ""
    return True


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, object]) -> list[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted and masked."""
    for k, v in env.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise EnvContractError("environment mapping must map str to str")
    diags: list[Diagnostic] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            diags.append(Diagnostic("missing", name, f"required key {name} is missing"))
            continue
        value = env[name]
        if not _valid(spec.type, value):
            shown = mask_value(value) if spec.sensitive else repr(value)
            diags.append(
                Diagnostic("type_mismatch", name, f"{name} expected {spec.type}, got {shown}")
            )
    for name in sorted(set(env) - set(specs)):
        diags.append(Diagnostic("extra", name, f"undocumented key {name}"))
    return diags


def check_env_text(example_text: str, env: Mapping[str, str]) -> list[Diagnostic]:
    return check_env(parse_env_example(example_text), env)


def render_report(diags: list[Diagnostic]) -> str:
    if not diags:
        return "env contract: OK\n"
    lines = [f"env contract: {len(diags)} problem(s)"]
    lines += [f"- {d}" for d in diags]
    return "\n".join(lines) + "\n"
