"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into :class:`EnvEntry`
records.  Each non-blank, non-comment line has the form::

    [export] KEY=value  # type: int, optional

Values may be bare, ``"double"`` or ``'single'`` quoted; a ``#`` inside quotes
is part of the value, while a ``#`` outside quotes starts the inline comment.
The comment may hold a type annotation, ``type: str|int|bool|url|secret``
(``str`` when absent), and the word ``optional``; every other key is required.

:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with those entries and returns a sorted list of
:class:`EnvDiagnostic`: ``missing`` required keys, ``extra`` undocumented keys
and ``type_mismatch`` values.  Values of ``secret`` entries and of keys whose
names look sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``...) are replaced by
:data:`MASK` in every message, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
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
    "EnvEntry",
    "check_env_contract",
    "format_report",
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

#: Replacement shown instead of a sensitive value.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|SESSION|COOKIE|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in ``.env.example``; ``line`` is 1-based."""

    key: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that looks like a credential."""
    return bool(_SENSITIVE_NAME.search(key))


def _split_value(raw: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``.

    An unquoted ``#`` only starts a comment after whitespace, so ``KEY=#fff``
    keeps ``#fff`` as its value.
    """
    quoted = raw.strip()
    if quoted[:1] in ("'", '"'):
        quote = quoted[0]
        close = quoted.find(quote, 1)
        if close < 0:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        rest = quoted[close + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return quoted[1:close], rest[1:].strip()
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> list[EnvEntry]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, a duplicate key, an unterminated quote
            or an unknown type annotation.  Messages cite the line number only,
            never the line content.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(raw_value, line_number)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {value_type!r} for {key!r}")
        entries.append(
            EnvEntry(
                key=key,
                default=value,
                type=value_type,
                required=not _OPTIONAL.search(comment),
                line=line_number,
            )
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Iterable[EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime environment mapping to check.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order), then key.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else list(contract)
    declared = {entry.key: entry for entry in entries}
    diagnostics: list[EnvDiagnostic] = []
    for entry in entries:
        if entry.key not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, entry.key, f"required key {entry.key!r} is not set")
                )
            continue
        value = candidate[entry.key]
        if not _matches_type(value, entry.type):
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    entry.key,
                    f"key {entry.key!r} expects {entry.type}, got "
                    f"{_shown(value, entry.sensitive)}",
                )
            )
    for key in candidate:
        if key not in declared:
            diagnostics.append(
                EnvDiagnostic(
                    EXTRA,
                    key,
                    f"key {key!r} is not documented in .env.example "
                    f"(value {_shown(candidate[key], is_sensitive_name(key))})",
                )
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_report(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
