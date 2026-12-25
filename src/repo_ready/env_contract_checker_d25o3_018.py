"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvEntry` records and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- A value may be double- or single-quoted; ``#`` inside quotes is literal and
  double-quoted values understand ``\\"``, ``\\\\`` and ``\\n`` escapes.
- An unquoted value ends at the first ``#`` preceded by whitespace, which
  starts an inline comment.
- The inline comment may hold an annotation ``type: <name>`` where ``<name>``
  is one of :data:`TYPES` (default ``str``), and the word ``optional`` to mark
  the key as not required: ``PORT=8080  # type: int optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number, never the value.

Findings
--------
:func:`check_env_contract` reports, sorted by kind in :data:`KINDS` order and
then by key:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not parse as its annotated type.  ``int`` is
  an optionally signed decimal, ``bool`` one of ``true/false/1/0/yes/no/on/off``
  (any case), ``url`` needs a scheme and a host, ``secret`` must be non-empty
  without surrounding whitespace, and ``str`` accepts anything.

Masking
-------
Values of keys annotated ``type: secret`` or whose name looks sensitive (see
:data:`SENSITIVE_NAME_PATTERN`) are rendered as :data:`MASK` in every message,
so raw secrets never reach diagnostic output.  Findings never store raw values.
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
    "SENSITIVE_NAME_PATTERN",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value; fixed so length never leaks.
MASK = "********"

#: Key names matching this pattern are treated as sensitive.
SENSITIVE_NAME_PATTERN = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|PRIVATE|(?:^|_)(?:API_?)?KEY(?:$|_)|(?:^|_)AUTH(?:ORIZATION)?(?:$|_)",
    re.IGNORECASE,
)

_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_PATTERN = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``expected`` is the annotated type, if any."""

    kind: str
    key: str
    expected: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding."""
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive(key: str) -> bool:
    """Whether ``key`` names a value that must be masked."""
    return SENSITIVE_NAME_PATTERN.search(key) is not None


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, trailing text)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest) and rest[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[index + 1]])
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
        value, trailing = _parse_quoted(rest, line_no)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, an invalid key, an unknown type
            annotation or a duplicate key.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY_PATTERN.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        required = _OPTIONAL_ANNOTATION.search(comment) is None
        seen.add(key)
        entries.append(EnvEntry(key, value, value_type, required, line_no))
    return tuple(entries)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_PATTERN.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        # Empty or whitespace-padded secrets are almost always copy-paste errors.
        return value != "" and value == value.strip()
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: str | Iterable[EnvEntry], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime mapping to check, such as ``os.environ``.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``example`` text is malformed.
    """
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {entry.key: entry for entry in entries}
    findings: list[EnvContractFinding] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        entry = documented.get(key)
        if entry is None:
            shown = _display(value, is_sensitive(key))
            findings.append(
                EnvContractFinding(EXTRA, key, "", f"{key} is not documented in .env.example (value {shown})")
            )
        elif not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, key, entry.type, f"{key} expected {entry.type}, got {shown}"
                )
            )
    for entry in entries:
        if entry.required and entry.key not in candidate:
            findings.append(
                EnvContractFinding(MISSING, entry.key, entry.type, f"{entry.key} is required but missing")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
