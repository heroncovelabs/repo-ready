"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library and deterministic: the process environment is never read,
the caller passes the candidate mapping.  :func:`check_env_contract` returns an
:class:`EnvContractReport` of sorted :class:`EnvContractFinding` records.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Every documented key is
required.  Values may be unquoted, single quoted (literal) or double quoted
(``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and ``\\$`` are unescaped); quoted
values stay on one line.  An unquoted value ends at a ``#`` that starts it or
follows whitespace.  The trailing comment may annotate the type::

    PORT=8080            # type: int
    API_KEY="change me"  # type: secret - ask the platform team

Annotations are case-insensitive and must start a comment.  Malformed lines,
duplicate keys and unknown or repeated annotations raise
:class:`EnvExampleError`, whose message gives the line but never its content.

The types
---------
- ``int``: optional sign and ASCII digits;
- ``bool``: ``true``/``false``, ``1``/``0``, ``yes``/``no`` or ``on``/``off``,
  in any case;
- ``url``: ``scheme://host...`` without whitespace;
- ``secret``: any non-empty value.

Keys without an annotation accept any string.

Masking
-------
Only type mismatches display a value.  It is replaced by :data:`MASK` when the
key is annotated ``secret`` or has a sensitive name, when the value contains
``@`` and so may embed ``user:password@host`` credentials, or when it contains
the value of another sensitive key.  Values of undocumented keys are never displayed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Fixed-width replacement, so not even the length of a secret is revealed.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_QUOTED_RE = re.compile(r"""(?:"((?:[^"\\]|\\.)*)"|'([^']*)')\s*(?:#(.*))?""")
_COMMENT_RE = re.compile(r"(?:^|\s)#")
_ANNOTATION_RE = re.compile(r"\s*type\s*:\s*([^\s,;]*)", re.IGNORECASE)
_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "$": "$"}

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SENSITIVE_PARTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "PASSCODE",
    "TOKEN",
    "CREDENTIAL",
    "PRIVATE",
    "APIKEY",
    "ACCESSKEY",
    "AUTHORIZATION",
)
_SENSITIVE_ENDINGS = ("KEY", "KEYS", "PASS", "PWD", "AUTH")
_SENSITIVE_WORDS = frozenset({"BEARER", "COOKIE", "CREDS", "DSN", "JWT", "PAT", "PIN", "PW", "SALT", "SIGNATURE"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` cannot be read as a contract."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented key; ``type`` is ``None`` when it is not annotated.

    ``value`` is the raw example value and is left out of ``repr()``.
    """

    name: str
    value: str = field(repr=False)
    type: str | None
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.

    ``line`` is the 1-based template line, ``0`` for an undocumented key.
    ``expected`` and ``value`` are set for type mismatches only; ``value`` is
    already masked where needed.
    """

    kind: str
    variable: str
    line: int
    expected: str
    value: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}

    def render(self) -> str:
        """Return the report as text, one line per finding."""
        if self.ok:
            return "environment contract satisfied"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` conventionally holds a secret, such as ``DB_PASSWORD`` or ``apiKey``."""
    upper = _CAMEL_RE.sub("_", name).upper()
    if any(part in upper for part in _SENSITIVE_PARTS):
        return True
    words = re.split(r"[^A-Z]+", upper)
    return any(word in _SENSITIVE_WORDS or word.endswith(_SENSITIVE_ENDINGS) for word in words)


def _unescape(match: re.Match[str]) -> str:
    return _ESCAPES.get(match.group(1), match.group(0))


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)``, or ``None`` when quoting is malformed."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        match = _QUOTED_RE.fullmatch(raw)
        if match is None:
            return None
        double, single, comment = match.groups()
        value = single if double is None else _ESCAPE_RE.sub(_unescape, double)
        return value, comment or ""
    match = _COMMENT_RE.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def _annotated_type(comment: str, number: int) -> str | None:
    matches = [_ANNOTATION_RE.match(part) for part in comment.split("#")]
    names = [match.group(1).lower() for match in matches if match]
    if not names:
        return None
    if len(names) > 1:
        raise EnvExampleError(f"line {number} has more than one type annotation")
    if names[0] not in TYPES:
        raise EnvExampleError(f"line {number} has an unknown type annotation; expected one of {', '.join(TYPES)}")
    return names[0]


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed, repeats a key or carries an
            unknown or repeated type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    entries: dict[str, EnvExampleEntry] = {}
    lines = text.removeprefix(_BOM).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parsed = _split_value(match.group(2)) if match else None
        if match is None or parsed is None:
            raise EnvExampleError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        if name in entries:
            raise EnvExampleError(f"line {number} repeats {name}, first defined on line {entries[name].line}")
        value, comment = parsed
        entries[name] = EnvExampleEntry(name, value, _annotated_type(comment, number), number)
    return tuple(entries.values())


def _is_url(value: str) -> bool:
    if "://" not in value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError when the port is invalid.
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, expected: str | None) -> bool:
    if expected == "int":
        return _INT_RE.fullmatch(value) is not None
    if expected == "bool":
        return value.lower() in _BOOLEANS
    if expected == "url":
        return _is_url(value)
    if expected == "secret":
        return bool(value)
    return True


def _check_candidate(candidate: object) -> None:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {name!r} must be a string, got {type(value).__name__}")


def _display(entry: EnvExampleEntry, value: str, secrets: set[str]) -> str:
    """Return ``value`` as it may appear in diagnostics."""
    if entry.sensitive or "@" in value or any(secret in value for secret in secrets):
        return MASK
    return value


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Check ``candidate`` against the contract in ``example_text``.

    Findings are sorted by kind in :data:`KINDS` order, then variable name, so
    they never depend on input order.

    Raises:
        TypeError: When ``example_text`` is not a string, or ``candidate`` is
            not a mapping of strings to strings.
        EnvExampleError: When the template is malformed.
    """
    entries = {entry.name: entry for entry in parse_env_example(example_text)}
    _check_candidate(candidate)

    secrets = {entry.value for entry in entries.values() if entry.sensitive}
    for name, value in candidate.items():
        if entries[name].sensitive if name in entries else is_sensitive_name(name):
            secrets.add(value)
    secrets.discard("")

    findings: list[EnvContractFinding] = []
    for name, entry in entries.items():
        if name not in candidate:
            message = f"{name!r} is required by .env.example line {entry.line} but not set"
            findings.append(EnvContractFinding(MISSING_KEY, name, entry.line, "", "", message))
        elif entry.type is not None and not _matches_type(candidate[name], entry.type):
            shown = _display(entry, candidate[name], secrets)
            message = f"{name!r} must be of type {entry.type}, got {shown!r}"
            findings.append(EnvContractFinding(TYPE_MISMATCH, name, entry.line, entry.type, shown, message))
    for name in candidate:
        if name not in entries:
            message = f"{name!r} is set but not documented in .env.example"
            findings.append(EnvContractFinding(EXTRA_KEY, name, 0, "", "", message))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return EnvContractReport(tuple(findings))
