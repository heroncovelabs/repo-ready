"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvSpec`
entries.  Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` and ``export KEY=value`` assignments;
- single- or double-quoted values (double quotes understand ``\\"``, ``\\\\``
  and ``\\n`` escapes); a ``#`` inside quotes is part of the value;
- an inline comment after whitespace and ``#``, which may carry a type
  annotation ``# type: int|bool|url|secret|str``, optionally followed by
  ``, optional`` to mark the key as not required.  Keys without an annotation
  have type ``str`` and are required.

:func:`check_env_contract` validates a candidate mapping and returns a sorted
list of :class:`Diagnostic` with codes ``missing`` (required key absent),
``extra`` (key not documented in the contract) and ``type`` (value does not
match the annotated type).

Values of keys annotated ``secret`` or whose name looks sensitive (contains
``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY`` ...) are replaced by
:data:`MASK` in every diagnostic.  Parse errors report only the line number,
never the line content, so example values cannot leak either.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ANNOTATION_RE = re.compile(
    r"^#\s*type:\s*(?P<type>\w+)\s*(?:,\s*(?P<optional>optional)\s*)?$", re.IGNORECASE
)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` never contains a sensitive value."""

    key: str
    code: str
    message: str


def is_sensitive(spec: Optional[EnvSpec], key: str) -> bool:
    """Return whether the value of ``key`` must be masked."""
    if spec is not None and spec.type == "secret":
        return True
    return bool(_SENSITIVE_RE.search(key))


def _parse_quoted(rest: str, lineno: int) -> tuple:
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if quote == '"' and ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        if ch == quote:
            return "".join(chars), rest[i + 1 :]
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> tuple:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, tail = _parse_quoted(rest, lineno)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail
    if rest.startswith("#"):
        return "", rest
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.start() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_name, required = "str", True
        annotation = _ANNOTATION_RE.match(comment) if comment else None
        if annotation is not None:
            type_name = annotation.group("type").lower()
            required = annotation.group("optional") is None
            if type_name not in TYPES:
                raise ValueError(f"line {lineno}: unknown type {type_name!r} for {key}")
        specs[key] = EnvSpec(key, type_name, required, value, lineno)
    return specs


def load_env_example(path: str) -> Dict[str, EnvSpec]:
    """Read and parse a ``.env.example`` file."""
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def matches_type(type_name: str, value: str) -> bool:
    """Return whether ``value`` is a valid ``type_name`` value."""
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def _show(spec: Optional[EnvSpec], key: str, value: str) -> str:
    return MASK if is_sensitive(spec, key) else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Optional[Mapping[str, str]] = None
) -> List[Diagnostic]:
    """Validate ``env`` (default: ``os.environ``) against ``specs``.

    Diagnostics are sorted by key, then code, so output is deterministic.
    """
    if env is None:
        env = os.environ
    diagnostics: List[Diagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic(key, "missing", f"{key}: required key is missing")
                )
            continue
        value = env[key]
        if not matches_type(spec.type, value):
            diagnostics.append(
                Diagnostic(
                    key,
                    "type",
                    f"{key}: expected {spec.type}, got {_show(spec, key, value)}",
                )
            )
    for key in env:
        if key not in specs:
            diagnostics.append(
                Diagnostic(
                    key,
                    "extra",
                    f"{key}: undocumented key (value {_show(None, key, env[key])})",
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line as ``[code] message``."""
    return "\n".join(f"[{d.code}] {d.message}" for d in diagnostics)
