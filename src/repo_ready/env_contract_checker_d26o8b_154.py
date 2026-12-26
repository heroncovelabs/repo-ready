"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract; :func:`check_env_contract` compares a candidate mapping with it and
returns a sorted list of :class:`EnvDiagnostic`; :func:`format_diagnostics`
renders them as text.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be single- or double-quoted; a ``#`` inside quotes is literal.
  An unquoted value ends at the first ``#`` preceded by whitespace.
- A trailing comment may annotate the type: ``# type: int``, ``bool``, ``url``,
  ``secret`` or ``str`` (the default when no annotation is given).  The word
  ``optional`` in the trailing comment marks the key as not required.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping has a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.

Values of ``secret``-annotated keys and of keys whose name contains a
sensitive word (see :data:`SENSITIVE_WORDS`) are replaced by :data:`MASK` in
every diagnostic, so raw secrets never reach the output.  Diagnostics are
sorted by kind in :data:`KINDS` order, then key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "SENSITIVE_WORDS",
    "TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: frozenset[str] = frozenset({"str", "int", "bool", "url", "secret"})
MASK = "****"
#: Name parts (split on ``_``) that mark a key as sensitive.
SENSITIVE_WORDS: frozenset[str] = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "KEY", "APIKEY", "PRIVATE", "CREDENTIAL", "CREDENTIALS", "AUTH"}
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its annotated ``type``, example value and whether it is required."""

    name: str
    type: str = "str"
    default: str = field(default="", repr=False)
    required: bool = True
    line: int = 0


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, trailing_comment)`` for the text after ``=``."""
    stripped = rest.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value, tail = stripped[1:end], stripped[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:].strip()
    # Search the unstripped text so ``KEY= # comment`` still counts as a comment.
    match = re.search(r"\s#", rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, or an
            unknown type annotation.  Messages cite line numbers, never values.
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
        annotation = _TYPE_ANNOTATION.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            default=value,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def is_sensitive(key: str, spec: EnvVarSpec | None = None) -> bool:
    """Whether values of ``key`` must be masked: secret-annotated or sensitive-named."""
    if spec is not None and spec.type == "secret":
        return True
    return any(part in SENSITIVE_WORDS for part in key.upper().split("_"))


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOLS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        # Surrounding whitespace in a secret is almost always a copy-paste mistake.
        return value != "" and value == value.strip()
    return True


def _shown(key: str, value: str, spec: EnvVarSpec | None) -> str:
    return MASK if is_sensitive(key, spec) else value


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``env`` with ``contract`` (``.env.example`` text or parsed specs).

    Returns diagnostics sorted by kind (missing, extra, type_mismatch) then key;
    an empty list means ``env`` satisfies the contract.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(EnvDiagnostic(MISSING, key, f"{key}: required key is missing"))
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            shown = _shown(key, value, spec)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key}: expected {spec.type}, got {shown!r}", shown)
            )
    for key in env:
        if key not in specs:
            shown = _shown(key, env[key], None)
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key}: undocumented key (value {shown!r})", shown)
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
