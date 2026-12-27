"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered contract of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; a duplicate key is an error.
- Values may be single- or double-quoted (``\\"`` and ``\\\\`` escapes are
  honoured inside double quotes); unquoted values end at an inline comment,
  which starts at a ``#`` preceded by whitespace.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret`` (default ``str``) and the word ``optional``.  Every key is
  required unless marked ``optional``.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document (names
  passed in ``allowed_extra`` are exempt);
- ``type_mismatch``: a value does not parse as its annotated type.

Values of ``secret``-typed keys and of keys whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic, and
parse errors never echo values, so raw secrets never reach the output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "SALT",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)
_KIND_ORDER = {"missing": 0, "type_mismatch": 1, "extra": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``default`` is hidden from ``repr``."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return self.message


def is_sensitive_name(name: str) -> bool:
    """Return whether any ``_``-separated token of ``name`` looks secret."""
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                chars.append(raw[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` for malformed lines, unknown types and duplicate
    keys; messages cite the line number only, never the value.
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
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
            default=value,
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``var_type``, or ``None``."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected an integer"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if var_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _display(key: str, value: str, spec: EnvVarSpec | None) -> str:
    """Return ``value`` for output, masked when the key is sensitive."""
    if is_sensitive_name(key) or (spec is not None and spec.type == "secret"):
        return MASK
    return repr(value)


def check_env_contract(
    contract: Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
    allowed_extra: Iterable[str] = (),
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``contract``; ``[]`` means it conforms.

    Diagnostics are sorted by kind (missing, type_mismatch, extra) then key.
    """
    allowed = set(allowed_extra)
    diagnostics: list[EnvDiagnostic] = []
    for key, spec in contract.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", key, f"{key}: required key is missing")
                )
            continue
        value = candidate[key]
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _display(key, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch", key, f"{key}: {reason}, got {shown}", shown
                )
            )
    for key in candidate:
        if key not in contract and key not in allowed:
            shown = _display(key, candidate[key], None)
            diagnostics.append(
                EnvDiagnostic(
                    "extra", key, f"{key}: undocumented key (value {shown})", shown
                )
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return diagnostics


def format_diagnostics(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics one per line, prefixed with their kind."""
    return "\n".join(f"[{item.kind}] {item.message}" for item in diagnostics)
