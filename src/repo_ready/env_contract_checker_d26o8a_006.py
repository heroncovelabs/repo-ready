"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into a tuple of :class:`EnvSpec`, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with those specs, returning a sorted list of
:class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  An unquoted value
  ends at the first ``#`` preceded by whitespace.
- A trailing comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str``, ``int``, ``bool``, ``url`` or ``secret`` (default
  ``str``), and the word ``optional`` to mark the key as not required, as in
  ``# type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number; the offending value itself is never echoed.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a value does not satisfy its annotated type.

Values of ``secret``-annotated keys and of keys with a sensitive name (one
containing ``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``, ``CREDENTIAL``
and similar) are replaced by :data:`MASK` in every message, so raw values never
appear in diagnostic output.  A value of any other key that contains one of
those secret values is masked as well, and ``missing``/``extra`` diagnostics
never include values at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|COOKIE|SALT|SIGNATURE",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # Example values may be real secrets pasted by mistake; keep them out of repr.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` never holds a raw sensitive value."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in seen:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(rest, lineno)
        specs.append(_make_spec(key, value, comment, lineno))
    return tuple(specs)


def load_env_example(path: str) -> tuple[EnvSpec, ...]:
    """Read and parse the ``.env.example`` file at ``path``."""
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def check_env_contract(
    specs: tuple[EnvSpec, ...] | list[EnvSpec], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``env`` against ``specs``; results are sorted by key then code."""
    documented = {spec.name: spec for spec in specs}
    for key, value in env.items():
        if not isinstance(value, str):
            raise TypeError(f"value of {key} must be a string")
    # Secret values copied into other keys must stay hidden there too.
    secret_values = [
        value
        for key, value in env.items()
        if value and (is_sensitive_name(key) or (key in documented and documented[key].sensitive))
    ]
    diagnostics: list[Diagnostic] = []
    for spec in documented.values():
        if spec.name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", spec.name, f"{spec.name} is required but not set")
                )
            continue
        value = env[spec.name]
        if not _matches_type(value, spec.type):
            leaks = spec.sensitive or any(secret in value for secret in secret_values)
            shown = MASK if leaks else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    spec.name,
                    f"{spec.name} expected {spec.type}, got {shown}",
                )
            )
    for key in env:
        if key not in documented:
            diagnostics.append(
                Diagnostic("extra", key, f"{key} is set but not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and trailing comment."""
    if rest.lstrip()[:1] in ("'", '"'):
        rest = rest.lstrip()
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after closing quote")
        return value, tail[1:]
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.end() :]
    return rest.strip(), ""


def _read_quoted(rest: str, lineno: int) -> tuple[str, int]:
    """Return the decoded quoted value at the start of ``rest`` and its end index."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _make_spec(key: str, value: str, comment: str, lineno: int) -> EnvSpec:
    type_match = _TYPE_RE.search(comment)
    var_type = type_match.group(1).lower() if type_match else "str"
    if var_type not in SUPPORTED_TYPES:
        raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
    required = not _OPTIONAL_RE.search(comment)
    return EnvSpec(name=key, type=var_type, required=required, line=lineno, default=value)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        if not value or any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True
