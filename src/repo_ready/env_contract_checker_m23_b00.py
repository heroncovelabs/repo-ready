"""Deterministic .env.example vs runtime environment contract checker.

``parse_env_example`` reads ``KEY=value`` lines with ``#`` comments, quoted
values and an inline annotation ``# type: int|bool|url|secret`` (default
``str``).  A trailing ``# optional`` marker makes a key optional.  Unknown
types, malformed lines and duplicate keys raise :class:`EnvContractError`.

``check_env`` compares a candidate mapping with the contract and returns
sorted :class:`Diagnostic` items (``missing``, ``extra``, ``type_mismatch``).
Values of secret-typed or sensitive-named keys never appear in diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|(^|_)KEY($|_))",
    re.IGNORECASE,
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+[^\s]*$")
_INT_RE = re.compile(r"^[+-]?\d+$")


class EnvContractError(ValueError):
    """Raised for malformed .env.example input or candidate values."""


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str
    default: str
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class Diagnostic:
    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    return bool(SENSITIVE_RE.search(name))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        i = 1
        out = []
        while i < len(rest):
            c = rest[i]
            if quote == '"' and c == "\\" and i + 1 < len(rest):
                nxt = rest[i + 1]
                out.append({"n": "\n", "t": "\t"}.get(nxt, nxt))
                i += 2
                continue
            if c == quote:
                tail = rest[i + 1:].strip()
                if tail and not tail.startswith("#"):
                    raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
                return "".join(out), tail[1:].strip()
            out.append(c)
            i += 1
        raise EnvContractError(f"line {lineno}: unterminated quoted value")
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end():].strip()
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text into a name -> EnvSpec mapping."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        name, rest = line.split("=", 1)
        name = name.strip()
        if not _NAME_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid variable name")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        vtype, required = "str", True
        if comment:
            for part in re.split(r"[;,#]", comment):
                part = part.strip()
                tm = re.fullmatch(r"type\s*:\s*(\S+)", part, re.IGNORECASE)
                if tm:
                    vtype = tm.group(1).lower()
                    if vtype not in TYPES or vtype == "str":
                        raise EnvContractError(f"line {lineno}: unknown type annotation")
                elif part.lower() == "optional":
                    required = False
                # any other text is a descriptive comment and is ignored
        secret = vtype == "secret" or is_sensitive_name(name)
        specs[name] = EnvSpec(name, vtype, value, required, secret, lineno)
    return specs


def _type_ok(vtype: str, value: str) -> bool:
    if vtype == "int":
        return bool(_INT_RE.match(value.strip()))
    if vtype == "bool":
        return value.strip().lower() in _BOOLS
    if vtype == "url":
        return bool(_URL_RE.match(value.strip()))
    if vtype == "secret":
        return value != ""
    return True


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted and masked."""
    diags: list[Diagnostic] = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
    for name in sorted(specs):
        spec = specs[name]
        if name not in env:
            if spec.required:
                diags.append(Diagnostic("missing", name, "required key is not set"))
            continue
        value = env[name]
        if not _type_ok(spec.type, value):
            shown = MASK if spec.secret else repr(value)
            diags.append(
                Diagnostic("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    for name in sorted(k for k in env if k not in specs):
        diags.append(Diagnostic("extra", name, "key is not documented in .env.example"))
    return sorted(diags, key=lambda d: (d.kind, d.key))


def render_report(diags: list[Diagnostic]) -> str:
    if not diags:
        return "env contract: OK"
    return "\n".join(str(d) for d in diags)


def check_text(example_text: str, env: Mapping[str, str]) -> list[Diagnostic]:
    return check_env(parse_env_example(example_text), env)
