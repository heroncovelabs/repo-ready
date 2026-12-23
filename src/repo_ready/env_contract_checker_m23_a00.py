"""Deterministic ``.env.example`` versus runtime environment contract checker.

:func:`parse_env_example` turns dotenv-style template text into an
:class:`EnvContract`, and :func:`check_env_contract` validates a candidate
mapping of runtime variables against it.  Nothing is read from disk or from
``os.environ``; callers pass both inputs in.

Template syntax
---------------
- blank lines and lines starting with ``#`` are ignored;
- declarations are ``KEY=value``, optionally prefixed with ``export``;
- values may be single-quoted (literal) or double-quoted (``\\"``, ``\\\\``,
  ``\\n``, ``\\r`` and ``\\t`` escapes); a ``#`` inside quotes is part of the value;
- an inline comment starts at a ``#`` preceded by whitespace (or following the
  closing quote) and may annotate the type: ``# type: int|bool|url|secret``.
  An unannotated key has type ``str`` and accepts any string.

Every declared key is required.  A repeated key takes its last declaration, but
stays sensitive if any of its declarations was.

Types
-----
``int`` is an optionally signed run of ASCII digits; ``bool`` is one of
``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``, ``off`` (any case);
``url`` has a scheme and a host, a valid port if any, and no whitespace;
``secret`` accepts any string.

Masking
-------
A key is sensitive when annotated ``secret`` or when its name looks sensitive
(:func:`is_sensitive_name`).  Diagnostics show :data:`MASK` instead of a
sensitive value, of any value containing a sensitive one, and of URLs carrying
user information.  Parse and input errors never quote values or line content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContract",
    "EnvContractReport",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)

#: Types that may be annotated in the template.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")
_DECLARATION_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z0-9_|-]*)", re.IGNORECASE)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

#: Name fragments that mark a key sensitive wherever they occur.
_SENSITIVE_FRAGMENTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "TOKEN",
    "CREDENTIAL",
    "PRIVATE",
    "APIKEY",
    "ACCESSKEY",
)
#: Short words that mark a key sensitive only as a whole ``_``-separated part.
_SENSITIVE_WORDS = frozenset({"KEY", "KEYS", "PASS", "PWD", "AUTH", "DSN", "SALT", "COOKIE"})


@dataclass(frozen=True)
class EnvEntry:
    """One declared key.  ``value`` is the example value, or :data:`MASK` if sensitive."""

    name: str
    type: str
    value: str
    sensitive: bool
    line: int


@dataclass(frozen=True)
class EnvContract:
    """Declared entries, sorted by name."""

    entries: tuple[EnvEntry, ...]
    #: Raw sensitive example values, kept only so diagnostics can redact them.
    hidden: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation.

    ``expected`` is the declared type (``""`` for an extra key).  ``value`` is
    the displayable candidate value of a type mismatch, possibly :data:`MASK`,
    and ``""`` for other kinds.
    """

    kind: str
    key: str
    expected: str
    value: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then key."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [asdict(item) for item in self.findings]}

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or a success line."""
        if self.ok:
            return "environment contract satisfied"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests that its value is confidential."""
    upper = name.upper()
    if any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(re.split(r"[_.\-]", upper))


def _split_value(rest: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    body = rest.strip()
    if body[:1] in ("'", '"'):
        pattern = _DOUBLE_QUOTED_RE if body[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.match(body)
        if match is None:
            raise ValueError(f"line {line}: unterminated quoted value")
        tail = body[match.end() :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value")
        value = match.group(1)
        if body[0] == '"':
            value = re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), value)
        return value, tail
    comment = _INLINE_COMMENT_RE.search(rest)
    if comment is None:
        return body, ""
    return rest[: comment.start()].strip(), rest[comment.start() :].strip()


def _annotated_type(comment: str, line: int) -> str:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return "str"
    declared = match.group(1).lower()
    if declared not in TYPES:
        raise ValueError(f"line {line}: unsupported type annotation; expected one of {', '.join(TYPES)}")
    return declared


def _redact(value: str, sensitive: bool, hidden: set[str]) -> str:
    """Return the displayable form of ``value``."""
    if (
        sensitive
        or any(secret in value for secret in hidden)
        or ("://" in value and "@" in value)
    ):
        return MASK
    return value


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: For a line that is not a declaration, a badly quoted value
            or an unsupported type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"template text must be a string, got {type(text).__name__}")
    declared: dict[str, tuple[str, str, int]] = {}
    sensitive: set[str] = set()
    hidden: set[str] = set()
    values: dict[str, list[str]] = {}
    for number, raw in enumerate(_LINE_BREAK_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _DECLARATION_RE.match(raw.lstrip())
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        kind = _annotated_type(comment, number)
        declared[name] = (kind, value, number)
        values.setdefault(name, []).append(value)
        if kind == "secret" or is_sensitive_name(name):
            sensitive.add(name)
    for name in sensitive:
        hidden.update(value for value in values[name] if value)
    entries = tuple(
        EnvEntry(name, kind, _redact(value, name in sensitive, hidden), name in sensitive, number)
        for name, (kind, value, number) in sorted(declared.items())
    )
    return EnvContract(entries, tuple(sorted(hidden)))


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches(value: str, kind: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "url":
        return _is_url(value)
    return True


def check_env_contract(
    contract: EnvContract | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` variables against ``contract``.

    Args:
        contract: A parsed :class:`EnvContract` or ``.env.example`` text.
        candidate: Variable names mapped to their string values.

    Raises:
        TypeError: When ``contract`` has the wrong type, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        ValueError: When template text cannot be parsed.
    """
    if not isinstance(contract, EnvContract):
        contract = parse_env_example(contract)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {key!r} must be a string, got {type(value).__name__}")

    entries = {entry.name: entry for entry in contract.entries}
    sensitive = {name for name, entry in entries.items() if entry.sensitive}
    sensitive.update(name for name in candidate if is_sensitive_name(name))
    hidden = set(contract.hidden)
    hidden.update(value for name, value in candidate.items() if name in sensitive and value)

    findings: list[EnvFinding] = []
    for name in sorted(entries.keys() - candidate.keys()):
        expected = entries[name].type
        message = f"required key {name!r} ({expected}) is missing"
        findings.append(EnvFinding(MISSING, name, expected, "", message))
    for name in sorted(candidate.keys() - entries.keys()):
        message = f"key {name!r} is not documented in .env.example"
        findings.append(EnvFinding(EXTRA, name, "", "", message))
    for name in sorted(entries.keys() & candidate.keys()):
        expected = entries[name].type
        if _matches(candidate[name], expected):
            continue
        shown = _redact(candidate[name], name in sensitive, hidden)
        message = f"key {name!r} expects {expected}, got {shown!r}"
        findings.append(EnvFinding(TYPE_MISMATCH, name, expected, shown, message))
    return EnvContractReport(tuple(findings))
