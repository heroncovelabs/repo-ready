"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
documented keys from ``.env.example`` text; :func:`check_env_contract` compares
a candidate mapping (for example ``os.environ``) with them and returns a sorted
list of :class:`EnvDiagnostic`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare
(an inline comment starts at ``#`` preceded by whitespace), single-quoted
(literal) or double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes).  The inline
comment may carry annotations::

    PORT=8000            # type: int
    DEBUG=false          # type: bool optional
    API_URL="https://x"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url`` and ``secret``; the word
``optional`` marks a key that may be absent.  Malformed lines, invalid key
names, unknown types and duplicate keys raise :class:`ValueError` naming the
line number.

Masking
-------
Diagnostics never contain a raw value of a key annotated ``secret`` or whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...); such values are
rendered as :data:`MASK`.  ``extra`` diagnostics never include values at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*(\S+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """A key documented in ``.env.example``."""

    key: str
    default: str = field(repr=False)
    type: str | None = None
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True, order=True)
class EnvDiagnostic:
    """One contract violation; ``message`` is already masked."""

    key: str
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` names a value that must never be displayed."""
    tokens = [token for token in key.upper().split("_") if token]
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 0
    while index < len(rest):
        char = rest[index]
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] in _DOUBLE_QUOTE_ESCAPES:
            chars.append(_DOUBLE_QUOTE_ESCAPES[rest[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and its inline comment."""
    raw = raw.lstrip()
    if raw[:1] in {'"', "'"}:
        quote = raw[0]
        if quote == '"':
            value, tail = _parse_double_quoted(raw[1:], line_no)
        else:
            end = raw.find("'", 1)
            if end == -1:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, tail = raw[1:end], raw[end + 1 :]
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key name {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return entries


def load_env_example(path: str | Path) -> dict[str, EnvEntry]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return value != ""


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against a contract (example text or parsed entries).

    An empty value for an optional key counts as unset and is not type-checked.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        if key not in entries:
            diagnostics.append(
                EnvDiagnostic(key, "extra", f"{key} is set but not documented in .env.example")
            )
    for key, entry in entries.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(key, "missing", f"{key} is required but not set")
                )
            continue
        value = candidate[key]
        if entry.type is None or (not entry.required and value == ""):
            continue
        if not _matches_type(value, entry.type):
            shown = MASK if entry.sensitive else repr(value)
            diagnostics.append(
                EnvDiagnostic(
                    key, "type_mismatch", f"{key} expected {entry.type}, got {shown}"
                )
            )
    return sorted(diagnostics)


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
