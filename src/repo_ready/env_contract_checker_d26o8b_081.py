"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` declarations and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be single- or double-quoted; a double-quoted value understands
  backslash escapes for ``"`` and ``\\``.  Unquoted values end at the first
  ``#`` preceded by whitespace, and surrounding whitespace is stripped.
- A trailing comment may annotate the variable: ``# type: int`` (one of
  :data:`TYPES`, default ``str``) and/or the word ``optional``, for example
  ``PORT=8080  # type: int, optional``.  Every variable is required unless it
  is marked optional.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number (never the value).

Diagnostics
-----------
Each diagnostic has a ``kind`` (one of :data:`KINDS`), the variable ``key``, a
display ``value`` and a ``message``.  Diagnostics are sorted by kind in
:data:`KINDS` order and then by key.  Any value of a ``secret``-typed variable
or of a variable whose name looks sensitive (see :func:`is_sensitive_name`) is
replaced by :data:`MASK` everywhere in a diagnostic, so raw secrets never
appear in reports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_SUFFIXES = ("APIKEY", "PASSWORD", "SECRET", "TOKEN")


@dataclass(frozen=True)
class EnvVarSpec:
    """One declaration from a ``.env.example`` file.

    ``example`` is the documented example value; it is excluded from ``repr``
    so a placeholder secret never leaks through logging of the spec.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`.

    ``value`` is the display form of the offending value: :data:`MASK` for
    sensitive variables, the raw text otherwise, and ``None`` for missing keys.
    """

    kind: str
    key: str
    value: str | None
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY``...)."""
    upper = name.upper()
    if any(upper.endswith(suffix) for suffix in _SENSITIVE_SUFFIXES):
        return True
    return any(word in _SENSITIVE_WORDS for word in upper.split("_"))


def _split_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for text starting with a quote character."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest) and rest[index + 1] in '"\\':
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, remainder = _split_quoted(rest, line_no)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _parse_annotation(comment: str, line_no: int) -> tuple[str, bool]:
    match = _TYPE_ANNOTATION.search(comment)
    type_name = match.group(1).lower() if match else "str"
    if type_name not in TYPES:
        raise ValueError(f"line {line_no}: unknown type annotation {type_name!r}")
    return type_name, _OPTIONAL_ANNOTATION.search(comment) is None


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into declarations keyed by variable name.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.  Messages name the line, never its value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        type_name, required = _parse_annotation(comment, line_no)
        specs[key] = EnvVarSpec(key, type_name, required, line_no, value)
    return specs


def _type_error(type_name: str, value: str) -> str | None:
    """Return why ``value`` does not match ``type_name``, or ``None`` if it does."""
    if type_name == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if type_name == "bool" and value.strip().lower() not in _BOOL_WORDS:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if type_name == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected an absolute URL with scheme and host"
    if type_name == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``candidate`` with the ``.env.example`` contract ``example``.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime environment mapping of names to string values.

    Returns:
        Diagnostics for missing required keys, extra undocumented keys and type
        mismatches, sorted by kind and key, with sensitive values masked.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    specs = parse_env_example(example) if isinstance(example, str) else example
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = specs.get(key)
        if spec is None:
            shown = MASK if is_sensitive_name(key) else value
            message = f"{key} is set but not documented in .env.example"
            diagnostics.append(EnvDiagnostic(EXTRA, key, shown, message))
            continue
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = MASK if spec.sensitive else value
            message = f"{key} ({spec.type}): {reason}, got {shown!r}"
            diagnostics.append(EnvDiagnostic(TYPE_MISMATCH, key, shown, message))
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            message = f"{key} is required by .env.example line {spec.line} but not set"
            diagnostics.append(EnvDiagnostic(MISSING, key, None, message))
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as one ``kind: message`` line each."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
