"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always yield the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``VALUE`` may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes are
  understood), single-quoted (taken literally) or unquoted.  An unquoted value
  ends at the first ``#`` preceded by whitespace.
- A trailing comment may carry an annotation: ``# type: int``.  Supported
  types are :data:`TYPES` (``str`` is the default).  The word ``optional`` in
  the comment marks the key as not required, e.g. ``# type: url, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
whose message names the line number but never echoes the line's content.

Validation
----------
:func:`check_env_contract` reports three kinds of :class:`Diagnostic`, in
:data:`KINDS` order and then by key:

- ``missing``: a required key absent from the candidate mapping;
- ``extra``: a candidate key the contract does not document (skipped with
  ``allow_extra=True``, e.g. when checking ``os.environ``);
- ``type_mismatch``: a value that does not parse as its declared type (a
  ``secret`` must be non-empty).

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Diagnostics never carry a
sensitive value: it is replaced with :data:`MASK`.  Credentials embedded in
the userinfo part of other URL values are masked as well.  ``extra`` and
``missing`` diagnostics never include a value at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default when no annotation is given.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Replacement shown for every sensitive value; it reveals nothing, not even length.
MASK = "****"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASS(?:WORD|WD)?|PWD|TOKEN|KEY|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|SIGNATURE|PRIVATE|DSN",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file.

    ``default`` is hidden from ``repr`` so an example secret never leaks
    through logging an entry.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    expected_type: str = ""
    value: str = ""


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``ok``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``API_KEY``, ``DB_PASSWORD``...)."""
    return _SENSITIVE_NAME.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` safe for display: :data:`MASK` if sensitive, URL credentials hidden."""
    if sensitive:
        return MASK
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.password is None and parts.username is None:
        return value
    host = parts.netloc.rpartition("@")[2]
    return parts._replace(netloc=f"{MASK}@{host}").geturl()


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Parse a value after its opening ``"``; return ``(value, rest_of_line)``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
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
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, a duplicate
            key or an unknown ``type:`` annotation.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name = match.group(1)
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(match.group(2), line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {name!r}")
        entries.append(
            EnvEntry(
                name=name,
                type=value_type,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
                default=value,
            )
        )
    return tuple(entries)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    example: str | Sequence[EnvEntry],
    candidate: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> ContractReport:
    """Validate ``candidate`` against the contract in ``example``.

    Args:
        example: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime mapping to check, e.g. ``os.environ``.
        allow_extra: Skip ``extra`` diagnostics for undocumented keys.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {entry.name: entry for entry in entries}
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be strings (key {key!r})")

    diagnostics: list[Diagnostic] = []
    for entry in entries:
        if entry.name not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING, entry.name, f"required key {entry.name!r} is missing", entry.type)
                )
            continue
        value = candidate[entry.name]
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    entry.name,
                    f"key {entry.name!r} expects {entry.type}, got {shown!r}",
                    entry.type,
                    shown,
                )
            )
    if not allow_extra:
        for key in candidate:
            if key not in documented:
                diagnostics.append(Diagnostic(EXTRA, key, f"key {key!r} is not documented in .env.example"))

    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return ContractReport(tuple(diagnostics))
