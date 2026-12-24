"""Deterministic .env.example vs runtime environment contract checker.

``parse_env_example`` reads a ``.env.example`` text into :class:`EnvSpec`
entries.  ``check_env`` validates a candidate mapping against them and returns
sorted :class:`Diagnostic` objects.  Values of secret-annotated or
sensitive-named keys are always masked in diagnostics and renderings.

Annotations are inline comments: ``PORT=8080  # type: int``.  Supported types
are ``int``, ``bool``, ``url`` and ``secret``; an unannotated key is a plain
string.  Unknown types, malformed lines and duplicate keys raise
:class:`ValueError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlparse

MASK = "***"
TYPES = ("int", "bool", "url", "secret")
SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)", re.I
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^\s*type\s*:\s*(\S+)\s*$", re.I)
_BOOLS = {"true", "false", "1", "0", "yes", "no", "on", "off"}


@dataclass(frozen=True)
class EnvSpec:
    name: str
    type: str = "str"
    default: str = ""


@dataclass(frozen=True)
class Diagnostic:
    kind: str  # missing | extra | type_mismatch
    key: str
    message: str

    def render(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive(name: str, type_: str = "str") -> bool:
    return type_ == "secret" or bool(SENSITIVE_RE.search(name))


def mask_value(name: str, value: object, type_: str = "str") -> str:
    """Return a display form of value that never exposes sensitive data."""
    if is_sensitive(name, type_):
        return MASK
    return repr(value)


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return (value, comment) for the text after ``=``."""
    rest = rest.strip()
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
                tail = rest[i + 1:].strip()
                if tail and not tail.startswith("#"):
                    raise ValueError(f"line {lineno}: unexpected text after quoted value")
                return "".join(out), tail[1:]
            out.append(c)
            i += 1
        raise ValueError(f"line {lineno}: unterminated quoted value")
    m = re.search(r"(^|\s)#", rest)
    if m:
        return rest[: m.start()].strip(), rest[m.end():]
    return rest, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse .env.example text into specs keyed by variable name."""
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
            raise ValueError(f"line {lineno}: expected KEY=value")
        name, rest = line.split("=", 1)
        name = name.strip()
        if not _KEY_RE.match(name):
            raise ValueError(f"line {lineno}: invalid variable name")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        type_ = "str"
        comment = comment.strip()
        if comment:
            m = _TYPE_RE.match(comment)
            if m:
                type_ = m.group(1).lower()
                if type_ not in TYPES:
                    raise ValueError(f"line {lineno}: unknown type {type_!r}")
        default = MASK if is_sensitive(name, type_) and value else value
        specs[name] = EnvSpec(name, type_, default)
    return specs


def _valid(type_: str, value: str) -> bool:
    if type_ == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if type_ == "bool":
        return value.lower() in _BOOLS
    if type_ == "url":
        try:
            p = urlparse(value)
        except ValueError:
            return False
        return bool(p.scheme) and bool(p.netloc) and not re.search(r"\s", value)
    if type_ == "secret":
        return value != ""
    return True


def check_env(
    specs: Mapping[str, EnvSpec], env: Mapping[str, object]
) -> list[Diagnostic]:
    """Validate env against specs; diagnostics are sorted and masked."""
    diags: list[Diagnostic] = []
    for name in specs:
        if name not in env:
            diags.append(Diagnostic("missing", name, "required key is not set"))
    for name, value in env.items():
        if not isinstance(name, str):
            raise TypeError("environment keys must be strings")
        spec = specs.get(name)
        if spec is None:
            diags.append(Diagnostic("extra", name, "key is not documented"))
            continue
        if not isinstance(value, str):
            diags.append(
                Diagnostic(
                    "type_mismatch", name,
                    f"expected {spec.type}, got non-string {type(value).__name__}",
                )
            )
            continue
        if not _valid(spec.type, value):
            diags.append(
                Diagnostic(
                    "type_mismatch", name,
                    f"expected {spec.type}, got {mask_value(name, value, spec.type)}",
                )
            )
    return sorted(diags, key=lambda d: (d.kind, d.key, d.message))


def check_env_text(example_text: str, env: Mapping[str, object]) -> list[str]:
    """Convenience: parse and check, returning rendered diagnostic lines."""
    return [d.render() for d in check_env(parse_env_example(example_text), env)]
