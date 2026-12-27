"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text and :func:`check_env_contract` compares a candidate mapping
(for example ``os.environ``) with it, returning sorted :class:`EnvFinding`
objects of three kinds:

- ``missing_key``: a required documented key is absent from the candidate;
- ``extra_key``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match its annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` per line, optionally prefixed with ``export``.  Blank lines
and lines starting with ``#`` are ignored.  Values may be wrapped in single or
double quotes (a ``#`` inside quotes is part of the value; double-quoted
values honour ``\\"`` and ``\\\\`` escapes).  An unquoted value ends at the
first ``#`` that starts the value or follows whitespace.  The inline comment
may carry annotations::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_TOKEN="change-me" # type: secret

``type:`` is one of :data:`TYPES` (default ``str``) and the word ``optional``
marks a key that may be absent.  Malformed lines, unknown types and duplicate
keys raise :class:`ValueError` naming the line number but never its value.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name contains
a sensitive word (see :data:`SENSITIVE_WORDS`).  Findings never store raw
values: sensitive ones are rendered as :data:`MASK`, so they cannot leak into
messages, ``to_dict`` output or :func:`format_findings`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_WORDS",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` accepts anything.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Name parts (split on ``_``) that mark a key as sensitive.
SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "***"

_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One result of :func:`check_env_contract`; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def is_sensitive(name: str) -> bool:
    """Whether ``name`` contains a word from :data:`SENSITIVE_WORDS`."""
    return any(part in SENSITIVE_WORDS for part in name.upper().split("_"))


def _split_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into the unquoted value and trailing text."""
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
            trailing = rest[index + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise ValueError(f"line {line_no}: unexpected text after quoted value")
            return "".join(chars), trailing
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_unquoted(rest: str) -> tuple[str, str]:
    """Split an unquoted value from its inline comment."""
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() - 1 :]


def _annotations(comment: str, line_no: int) -> tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    value_type = match.group(1).lower() if match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {line_no}: unknown type {value_type!r}; expected one of {', '.join(TYPES)}")
    return value_type, _OPTIONAL_RE.search(comment) is None


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid key, an unterminated
            quote, an unknown ``type:`` annotation or a duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {line_no}: invalid key name {name!r}")
        if name in entries:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        rest = rest.lstrip()
        if rest[:1] in ("'", '"'):
            default, comment = _split_quoted(rest, line_no)
        else:
            default, comment = _split_unquoted(rest)
        value_type, required = _annotations(comment, line_no)
        entries[name] = EnvEntry(name, default, value_type, required, line_no)
    return entries


def _valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if value_type == "bool" and value.strip().lower() not in _BOOL_WORDS:
        return f"expected bool ({'/'.join(sorted(_BOOL_WORDS))})"
    if value_type == "url" and not _valid_url(value.strip()):
        return "expected url with scheme and host"
    if value_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping of key to string value.

    Returns:
        Findings sorted by kind (:data:`KINDS` order) then key.  Sensitive
        values appear only as :data:`MASK`.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                findings.append(EnvFinding(MISSING_KEY, name, f"{name}: required key is missing"))
            continue
        value = candidate[name]
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = _display(value, entry.sensitive)
            findings.append(EnvFinding(TYPE_MISMATCH, name, f"{name}: {reason}, got {shown}"))
    for name in candidate:
        if name not in entries:
            shown = _display(candidate[name], is_sensitive(name))
            findings.append(EnvFinding(EXTRA_KEY, name, f"{name}: undocumented key (value {shown})"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return findings


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``""`` when there are none."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
