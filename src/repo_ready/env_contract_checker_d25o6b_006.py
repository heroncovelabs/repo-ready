"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  An
  unquoted value ends at the first ``#`` preceded by whitespace, so
  ``COLOR=#fff`` keeps its value.
- A trailing comment may carry annotations: ``# type: int`` (one of
  :data:`TYPES`) and the word ``optional``, e.g. ``PORT=8000  # type: int,
  optional``.  Keys are required unless marked ``optional``; a key without a
  ``type`` annotation accepts any string.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number, never the line content.

Diagnostics
-----------
A diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key`` and a
``message``.  Values of keys annotated ``secret`` or whose name looks sensitive
(see :func:`is_sensitive_name`) are replaced by :data:`MASK` in every message,
as is any displayed value that contains such a raw value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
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

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Fixed-width replacement for sensitive values, so their length never leaks.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT_VALUE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file.

    ``type`` is one of :data:`TYPES` or ``None`` for an untyped key, and
    ``line`` is the 1-based line it was declared on.
    """

    name: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def is_secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`; ``message`` holds masked values only."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``*_TOKEN``, ``DB_PASSWORD``...)."""
    return _SENSITIVE_NAME.search(name) is not None


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Parse ``text`` after an opening ``"``; return ``(value, remainder)``."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[text[index + 1]])
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = raw.strip()
    if stripped.startswith('"'):
        value, rest = _parse_double_quoted(stripped[1:], line_no)
    elif stripped.startswith("'"):
        end = stripped.find("'", 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = stripped[1:end], stripped[end + 1 :]
    else:
        match = re.search(r"\s#", raw)
        if match is None:
            return stripped, ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line that is not ``KEY=value``, an invalid key, a
            duplicate key, an unterminated quote or an unknown ``type``.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r} (first on line {specs[key].line})")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=value_type,
            required=_OPTIONAL_ANNOTATION.search(comment) is None,
            line=line_no,
        )
    return specs


def _type_error(value_type: str | None, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT_VALUE.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (" + "/".join(sorted(_BOOL_VALUES)) + ")"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with a scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> list[EnvDiagnostic]:
    """Compare a candidate ``env`` mapping with ``specs`` from :func:`parse_env_example`.

    Reports required keys absent from ``env`` (:data:`MISSING`), keys in
    ``env`` that ``specs`` does not document (:data:`EXTRA`, skipped when
    ``allow_extra`` is true) and values that do not match their annotated type
    (:data:`TYPE_MISMATCH`).  Diagnostics are sorted by kind, then key.
    """
    secret_values = {
        value
        for key, value in env.items()
        if value and (is_sensitive_name(key) or (key in specs and specs[key].is_secret))
    }

    def shown(key: str, value: str) -> str:
        spec = specs.get(key)
        if (spec is not None and spec.is_secret) or is_sensitive_name(key):
            return MASK
        if any(secret in value for secret in secret_values):
            return MASK
        return repr(value)

    diagnostics: list[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(EnvDiagnostic(MISSING, key, f"required key {key} is not set"))
            continue
        reason = _type_error(spec.type, env[key])
        if reason is not None:
            message = f"key {key} has value {shown(key, env[key])}: {reason} ({spec.type})"
            diagnostics.append(EnvDiagnostic(TYPE_MISMATCH, key, message))
    if not allow_extra:
        for key in env:
            if key not in specs:
                message = f"key {key} is set but not documented in .env.example"
                diagnostics.append(EnvDiagnostic(EXTRA, key, message))
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; an empty list renders as ``"ok"``."""
    if not diagnostics:
        return "ok"
    return "\n".join(str(item) for item in diagnostics)
