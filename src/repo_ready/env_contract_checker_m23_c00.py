"""Check a runtime environment mapping against a ``.env.example`` contract.

Deterministic and pure standard library.  Every key in the example file is
required.  An inline annotation ``# type: int|bool|url|secret`` declares the
value type.  Values of secret-annotated or sensitive-named keys are replaced
by ``MASK`` in every diagnostic, so raw values never appear in output.
Malformed input raises :class:`EnvContractError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

MASK = "********"
TYPES = ("int", "bool", "url", "secret")
SENSITIVE_PARTS = (
    "SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE", "AUTH",
)
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^type\s*:\s*(\S+)\s*$")
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


class EnvContractError(ValueError):
    """Raised for malformed example files or arguments."""


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str | None
    default: str
    line: int

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    kind: str  # missing | extra | type_mismatch
    name: str
    message: str


def is_sensitive_name(name: str) -> bool:
    upper = name.upper()
    return any(part in upper for part in SENSITIVE_PARTS)


def _parse_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return (value, trailing comment text) for the text after ``=``."""
    rest = rest.lstrip()
    if rest.startswith("#"):
        return "", rest[1:].strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        out = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if ch == "\\" and quote == '"' and i + 1 < len(rest):
                out.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                tail = rest[i + 1:].strip()
                if tail and not tail.startswith("#"):
                    raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
                return "".join(out), tail[1:].strip()
            out.append(ch)
            i += 1
        raise EnvContractError(f"line {lineno}: unterminated quoted value")
    m = re.search(r"\s#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end():].strip()
    return rest.strip(), ""


def parse_env_example(text: str) -> list[EnvSpec]:
    """Parse ``.env.example`` text into specs in file order."""
    if not isinstance(text, str):
        raise EnvContractError("example text must be a string")
    specs: list[EnvSpec] = []
    seen: set[str] = set()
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
        if name in seen:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _parse_value(rest, lineno)
        typ = None
        if comment:
            m = _TYPE_RE.match(comment)
            if m:
                typ = m.group(1)
                if typ not in TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type {typ!r}")
        # Never keep a raw default for secrets beyond the spec itself.
        specs.append(EnvSpec(name, typ, value, lineno))
    return specs


def _type_ok(typ: str | None, value: str) -> bool:
    if typ is None:
        return True
    if typ == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if typ == "bool":
        return value.lower() in _BOOLS
    if typ == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc) and not re.search(r"\s", value)
    if typ == "secret":
        return value != ""
    return False


def mask_value(name: str, value: str, secret: bool | None = None) -> str:
    """Return ``value`` or ``MASK`` when the key is secret or sensitive."""
    if secret is None:
        secret = is_sensitive_name(name)
    return MASK if secret else value


def check_env(specs: list[EnvSpec], env: Mapping[str, str]) -> list[Finding]:
    """Validate ``env`` against ``specs``; findings are sorted deterministically."""
    if not isinstance(env, Mapping):
        raise EnvContractError("env must be a mapping")
    for k, v in env.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise EnvContractError("env keys and values must be strings")
    findings: list[Finding] = []
    known = {s.name for s in specs}
    for s in specs:
        if s.name not in env:
            findings.append(Finding("missing", s.name, f"{s.name}: required key is missing"))
            continue
        value = env[s.name]
        if s.type is None and value == "" and s.default == "":
            continue
        if not _type_ok(s.type, value):
            shown = mask_value(s.name, value, s.secret)
            findings.append(Finding(
                "type_mismatch", s.name,
                f"{s.name}: expected {s.type}, got {shown!r}",
            ))
    for name in env:
        if name not in known:
            findings.append(Finding("extra", name, f"{name}: key is not documented"))
    order = {"missing": 0, "extra": 1, "type_mismatch": 2}
    return sorted(findings, key=lambda f: (order[f.kind], f.name))


def format_report(findings: list[Finding]) -> str:
    """Render findings as text; contains no raw values of secret keys."""
    if not findings:
        return "env contract: OK"
    lines = [f"env contract: {len(findings)} problem(s)"]
    lines += [f"- [{f.kind}] {f.message}" for f in findings]
    return "\n".join(lines)


def check_env_text(example_text: str, env: Mapping[str, str]) -> str:
    """Convenience: parse, check and format."""
    return format_report(check_env(parse_env_example(example_text), env))
