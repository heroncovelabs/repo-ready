"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library.  :func:`parse_env_example` reads the template and
:func:`check_env_contract` compares a candidate mapping with it.  Neither reads
the process environment; pass ``os.environ`` (or a subset) explicitly.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Double-quoted values
support the escapes ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and ``\\$``;
single-quoted values are literal.  An unquoted value ends at an inline comment,
which is a ``#`` preceded by whitespace.  An inline comment may carry:

- ``type: int|bool|url|secret`` to declare the type.  Without it any string is
  accepted;
- ``optional`` as a separate item (``# type: int, optional`` or ``# optional``)
  to allow the key to be absent.  Every other documented key is required.

Malformed lines, duplicate keys and unknown types raise
:class:`EnvExampleError`, which names the line but never quotes it.

The candidate
-------------
Values are normally strings.  Booleans become ``"true"``/``"false"``, numbers
their ``str()``, and ``None`` means unset.  Types are checked as follows:

- ``int``: ASCII digits with an optional sign;
- ``bool``: true/false, yes/no, on/off or 1/0 in any case;
- ``url``: a scheme and a host, a numeric port if any, and no whitespace;
- ``secret``: any non-empty string.

An empty value of an optional key counts as unset.

Diagnostics
-----------
Findings are sorted by kind in :data:`KINDS` order, then by variable name.  Only
type mismatches show a value, and it is replaced by :data:`MASK` when the key is
annotated ``secret`` or has a sensitive name, when it contains the value of such
a key, or when the text itself looks like it embeds credentials.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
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

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Type of an entry without an annotation.
STRING = "string"

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Fixed replacement for masked values; it does not reveal their length.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_QUOTED_RE = re.compile(r"""(?:"((?:[^"\\]|\\.)*)"|'([^']*)')\s*(?:#(.*))?""")
_COMMENT_RE = re.compile(r"\s#|^#(?=\s)")
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_TYPE_RE = re.compile(r"\btype\s*:\s*(int|bool|url|secret)(?![\w|-])", re.IGNORECASE)
_TYPE_PREFIX_RE = re.compile(r"(?:^|[#,;])\s*type\s*:", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"(?:^|[#,;]|\btype\s*:\s*\w+\s)\s*optional\s*(?=$|[#,;])", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_SENSITIVE_PARTS = ("PASSWORD", "PASSWD", "PASSPHRASE", "SECRET", "TOKEN", "CREDENTIAL")
_SENSITIVE_ENDINGS = ("KEY", "KEYS", "PASS", "PWD")
_SENSITIVE_WORDS = frozenset({"AUTH", "AUTHORIZATION", "BEARER", "COOKIE", "CREDS", "DSN", "JWT", "PAT", "PIN", "SALT"})


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be used; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable; the example value is left out of ``repr``."""

    name: str
    value: str = field(repr=False)
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests a secret, such as ``API_KEY`` or ``dbPassword``."""
    upper = name.upper()
    if any(part in upper for part in _SENSITIVE_PARTS):
        return True
    words = [word.upper() for word in _WORD_RE.findall(name)]
    return any(word in _SENSITIVE_WORDS or word.endswith(_SENSITIVE_ENDINGS) for word in words)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        match = _QUOTED_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(line, "malformed quoted value")
        double, single, comment = match.groups()
        if double is None:
            return single, comment or ""
        value = _ESCAPE_RE.sub(lambda item: _ESCAPES.get(item.group(1), item.group(1)), double)
        return value, comment or ""
    match = _COMMENT_RE.search(raw)
    if match is None:
        return stripped, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def _annotated_type(comment: str, line: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is not None:
        return match.group(1).lower()
    if _TYPE_PREFIX_RE.search(comment):
        raise EnvExampleError(line, f"unknown type annotation, expected one of {', '.join(TYPES)}")
    return STRING


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    entries: dict[str, EnvExampleEntry] = {}
    for number, raw_line in enumerate(_NEWLINE_RE.split(text.removeprefix(_BOM)), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        if name in entries:
            raise EnvExampleError(number, f"{name} is already defined on line {entries[name].line}")
        value, comment = _split_value(match.group(2), number)
        entries[name] = EnvExampleEntry(
            name=name,
            value=value,
            type=_annotated_type(comment, number),
            required=_OPTIONAL_RE.search(comment) is None,
            line=number,
        )
    return tuple(entries.values())


def _runtime_values(candidate: Mapping[str, object]) -> dict[str, str | None]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values: dict[str, str | None] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if value is None or isinstance(value, str):
            values[name] = value
        elif isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (int, float)):
            values[name] = str(value)
        else:
            raise TypeError(f"value of {name!r} must be a string, number or boolean, got {type(value).__name__}")
    return values


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        # Reading ``port`` raises ValueError when it is not a valid number.
        return bool(parts.scheme and parts.hostname) and (parts.port is None or parts.port >= 0)
    except ValueError:
        return False


def _matches_type(value: str, declared: str) -> bool:
    if declared == "int":
        return _INT_RE.fullmatch(value) is not None
    if declared == "bool":
        return value.lower() in _BOOLEANS
    if declared == "url":
        return _is_url(value)
    if declared == "secret":
        return bool(value)
    return True


def _secret_values(entries: Mapping[str, EnvExampleEntry], values: Mapping[str, str | None]) -> set[str]:
    """Return every non-empty value that belongs to a sensitive variable."""
    secrets = {entry.value for entry in entries.values() if entry.sensitive and entry.value}
    for name, value in values.items():
        sensitive = entries[name].sensitive if name in entries else is_sensitive_name(name)
        if sensitive and value:
            secrets.add(value)
    return secrets


def _display(entry: EnvExampleEntry, value: str, secrets: set[str]) -> str:
    # "@" covers URL user info, and the name check covers "?api_key=..." text.
    if entry.sensitive or "@" in value or is_sensitive_name(value) or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvContractReport:
    """Validate ``candidate`` against ``example_text``; see the module docstring."""
    entries = {entry.name: entry for entry in parse_env_example(example_text)}
    values = _runtime_values(candidate)
    secrets = _secret_values(entries, values)
    findings: list[EnvContractFinding] = []
    for name, entry in entries.items():
        value = values.get(name)
        if value is None or (not value and not entry.required):
            if entry.required:
                findings.append(EnvContractFinding(MISSING_KEY, name, f"{name!r} is required but not set"))
        elif not _matches_type(value, entry.type):
            shown = _display(entry, value, secrets)
            findings.append(
                EnvContractFinding(TYPE_MISMATCH, name, f"{name!r} must be of type {entry.type}, got {shown}")
            )
    for name in values:
        if name not in entries:
            findings.append(EnvContractFinding(EXTRA_KEY, name, f"{name!r} is not documented in .env.example"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return EnvContractReport(tuple(findings))
