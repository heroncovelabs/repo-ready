"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract, :func:`check_env_contract` validates a candidate mapping against it
and :func:`format_report` renders the diagnostics as text.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes),
  single-quoted (literal) or unquoted (ends at the first `` #``).
- A trailing comment may annotate the key: ``# type: int``, ``bool``, ``url`` or
  ``secret``.  Keys without an annotation are plain strings.  The word
  ``optional`` in the comment marks the key as not required.

Diagnostics
-----------
:func:`check_env_contract` reports ``missing_key`` (a required key is absent),
``extra_key`` (a key the contract does not document) and ``type_mismatch`` (a
value that does not parse as its annotated type).  Values of keys annotated
``secret`` or with a sensitive name (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...)
are replaced with :data:`MASK` in every message, so raw secrets never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations; ``str`` is the implicit default.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Replacement for every sensitive value in diagnostic output.
MASK = "********"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH|SESSION|COOKIE|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One finding of :func:`check_env_contract`; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a credential."""
    return _SENSITIVE_NAME.search(key) is not None


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_no)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.  Messages cite the line number, never its content.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key = match.group(1)
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(match.group(2), line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            example=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return entries


def load_env_example(path: str | Path) -> dict[str, EnvEntry]:
    """Read and parse the ``.env.example`` file at ``path``."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], environment: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``environment`` against ``contract``.

    Returns diagnostics sorted by kind (:data:`KINDS` order) then key.  Values
    of secret-typed or sensitive-named keys are shown as :data:`MASK`.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in contract.items():
        if key not in environment:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, key, f"{key}: required key is missing")
                )
            continue
        value = environment[key]
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key}: expected {entry.type}, got {shown}")
            )
    for key, value in environment.items():
        if key not in contract:
            shown = _display(value, is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, key, f"{key}: undocumented key (value {shown})")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_report(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as one ``kind: message`` line each."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
