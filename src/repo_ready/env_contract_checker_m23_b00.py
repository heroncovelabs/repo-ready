"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always yield the same
report, with findings sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be bare, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).
- A ``#`` starts an inline comment after a quoted value, or after whitespace
  in a bare value.  The comment may carry a type annotation
  ``# type: int|bool|url|secret`` and the word ``optional``, for example
  ``PORT=8000  # type: int, optional``.  Unannotated entries are plain strings.
- Entries are required unless marked ``optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
whose message names the line number but never the value.

Diagnostics
-----------
:func:`check_env_contract` reports three kinds of finding (see :data:`KINDS`):
``missing_key`` (a required key is absent), ``extra_key`` (the candidate holds
an undocumented key) and ``type_mismatch`` (a value does not match the
annotated type).  Findings never carry raw values: a type mismatch shows the
offending value only through :func:`mask_value`, which replaces it with
:data:`MASK` when the entry is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleEntry",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the implicit type of unannotated entries.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; it does not reveal the length.
MASK = "<redacted>"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
#: Substrings and ``_``-separated name parts that mark a variable as sensitive.
_SENSITIVE_SUBSTRINGS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL", "APIKEY")
_SENSITIVE_PARTS = frozenset({"AUTH", "KEY", "PASS", "PRIVATE", "PWD", "SALT"})
_MAX_SHOWN = 60


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented key of a ``.env.example`` file.

    ``default`` is excluded from ``repr`` so an example secret never leaks
    through logging of the entry.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``line`` is the ``.env.example`` line documenting ``key`` (``0`` for an
    extra key).  ``value`` is the masked display form of the offending value
    for a type mismatch and ``""`` otherwise.
    """

    kind: str
    key: str
    message: str
    line: int = 0
    expected_type: str = ""
    value: str = ""


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_text(self) -> str:
        """Return one ``kind: message`` line per finding, or a success line."""
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY``...)."""
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_SUBSTRINGS) or any(
        part in _SENSITIVE_PARTS for part in upper.split("_")
    )


def mask_value(value: str, sensitive: bool) -> str:
    """Return the display form of ``value``: :data:`MASK` when sensitive, else a short repr."""
    if sensitive:
        return MASK
    if len(value) > _MAX_SHOWN:
        return repr(value[:_MAX_SHOWN]) + "..."
    return repr(value)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``text`` that starts after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            chars.append(_ESCAPES.get(text[index + 1], "\\" + text[index + 1]))
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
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


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, or an
            unknown type annotation.
    """
    entries: list[EnvExampleEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key, raw = match.groups()
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(raw, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {key!r}")
        entries.append(
            EnvExampleEntry(
                key=key,
                type=value_type,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
                default=value,
            )
        )
    return tuple(entries)


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme) and parts.netloc)


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` does not match ``value_type``, or ``None`` when it does."""
    if value_type == "int" and not _INT.match(value.strip()):
        return "is not an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "is not a boolean (true/false, 1/0, yes/no, on/off)"
    if value_type == "url" and not _is_url(value.strip()):
        return "is not an absolute URL"
    if value_type == "secret" and not value:
        return "is an empty secret"
    return None


def check_env_contract(
    example: str | Iterable[EnvExampleEntry],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` (for example ``os.environ``) against ``example``.

    Args:
        example: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: Runtime variable names mapped to string values.

    Returns:
        An :class:`EnvContractReport` whose findings are sorted by kind (in
        :data:`KINDS` order) and key.  No finding contains a raw sensitive value.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {entry.key: entry for entry in entries}
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be strings (key {key!r})")

    findings: list[EnvContractFinding] = []
    for entry in entries:
        if entry.key not in candidate:
            if entry.required:
                findings.append(
                    EnvContractFinding(
                        MISSING_KEY,
                        entry.key,
                        f"required key {entry.key!r} (.env.example line {entry.line}) is not set",
                        line=entry.line,
                        expected_type=entry.type,
                    )
                )
            continue
        value = candidate[entry.key]
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = mask_value(value, entry.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    entry.key,
                    f"key {entry.key!r} value {shown} {reason} (expected {entry.type})",
                    line=entry.line,
                    expected_type=entry.type,
                    value=shown,
                )
            )
    for key in candidate:
        if key not in documented:
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY, key, f"key {key!r} is set but not documented in .env.example"
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
