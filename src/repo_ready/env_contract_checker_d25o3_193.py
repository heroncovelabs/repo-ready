"""Deterministic ``.env.example`` versus runtime environment contract checker.

:func:`parse_env_example` reads dotenv-style text into variable specs and
:func:`check_env_contract` compares them with a candidate mapping supplied by
the caller.  Nothing is read from the process environment or from disk.

Template syntax
---------------
Blank lines and ``#`` comment lines are ignored.  Every other line is
``KEY=value``, optionally prefixed with ``export``.  Values may be unquoted,
single-quoted (literal) or double-quoted (``\\n``, ``\\t``, ``\\r``, ``\\"``
and ``\\\\`` escapes); quoted values end on the same line.  In an unquoted
value ``#`` starts a comment only when preceded by whitespace.  An inline
comment may annotate the type: ``# type: int|bool|url|secret`` (one of them).
A repeated key takes its last definition, but stays secret if any definition
was annotated ``secret``.

Every documented key is required.

Masking
-------
Only type mismatches show a value.  It is replaced by :data:`MASK` when the
variable is annotated ``secret`` or has a sensitive name, when it contains the
value of such a variable, or when it looks like it embeds credentials.  Parse
errors report line numbers and never echo line content.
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
    "ContractFinding",
    "ContractReport",
    "VariableSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement for a hidden value; its length never depends on the value.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_COMMENT_RE = re.compile(r"(?<=\s)#")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_HOST_SCHEMES = frozenset({"http", "https", "ws", "wss", "ftp", "ftps"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|APIKEY|ACCESSKEY"
    r"|(?:^|_)(?:KEY|PASS|PWD|AUTH|DSN|SALT|COOKIE)(?:_|$)"
)
_CREDENTIAL_RE = re.compile(
    r"@|(?:token|key|secret|password|passwd|pwd|auth|sig|signature)=", re.IGNORECASE
)


@dataclass(frozen=True)
class VariableSpec:
    """One variable documented in ``.env.example``.

    ``type`` is one of :data:`TYPES` or ``None``; ``secret`` is true when any
    definition was annotated ``secret``.  ``default`` is the template value and
    is left out of ``repr`` so it cannot leak into logs.
    """

    name: str
    type: str | None
    line: int
    secret: bool = False
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.secret or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.

    ``expected`` is the annotated type and ``value`` the display form (possibly
    :data:`MASK`) of a mismatching value; both are ``None`` otherwise.
    """

    kind: str
    variable: str
    message: str
    expected: str | None = None
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable name."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    @property
    def missing(self) -> tuple[str, ...]:
        return self._names(MISSING)

    @property
    def extra(self) -> tuple[str, ...]:
        return self._names(EXTRA)

    @property
    def type_mismatches(self) -> tuple[str, ...]:
        return self._names(TYPE_MISMATCH)

    def _names(self, kind: str) -> tuple[str, ...]:
        return tuple(item.variable for item in self.findings if item.kind == kind)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [item.to_dict() for item in self.findings]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or an OK line."""
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` suggests that its value is confidential."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def _parse_quoted(text: str, number: int) -> tuple[str, str]:
    """Split ``text``, which starts with a quote, into ``(value, remainder)``."""
    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, char + following))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {number}: unterminated quoted value")


def _parse_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = rest.strip()
    if stripped.startswith(("'", '"')):
        value, remainder = _parse_quoted(stripped, number)
        comment = remainder.strip()
        if comment and not comment.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return value, comment
    match = _COMMENT_RE.search(rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.start() :]


def parse_env_example(text: str) -> dict[str, VariableSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in first-seen order.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: When a line is not ``KEY=value``, a quoted value is
            malformed or a type annotation is not one of :data:`TYPES`.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    specs: dict[str, VariableSpec] = {}
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _parse_value(match.group(2), number)
        annotation = _TYPE_RE.search(comment)
        kind = annotation.group(1) if annotation else None
        if kind is not None and kind not in TYPES:
            raise ValueError(f"line {number}: type annotation must be one of {', '.join(TYPES)}")
        previous = specs.get(name)
        secret = kind == "secret" or (previous is not None and previous.secret)
        specs[name] = VariableSpec(name, kind, number, secret, value)
    return specs


def _is_url(value: str) -> bool:
    if "://" not in value or any(char.isspace() or not char.isprintable() for char in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port  # Raises ValueError for a non-numeric or out-of-range port.
    except ValueError:
        return False
    if not parts.scheme:
        return False
    if parts.netloc or parts.scheme in _HOST_SCHEMES:
        return bool(parts.hostname)
    return bool(parts.path)


def _matches(kind: str | None, value: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOLS
    if kind == "url":
        return _is_url(value)
    return True


def _display(spec: VariableSpec, value: str, hidden: set[str]) -> str:
    if spec.sensitive or _CREDENTIAL_RE.search(value) or any(item in value for item in hidden):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, environment: Mapping[str, str]) -> ContractReport:
    """Validate ``environment`` against the contract in ``example_text``.

    Args:
        example_text: Contents of ``.env.example``.
        environment: Candidate runtime variables, e.g. a copy of ``os.environ``.

    Returns:
        A :class:`ContractReport` of missing keys, undocumented keys and type
        mismatches, with sensitive values masked.

    Raises:
        TypeError: When ``example_text`` is not a string, ``environment`` is
            not a mapping, or a key or value in it is not a string.
        ValueError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    if not isinstance(environment, Mapping):
        raise TypeError(f"environment must be a mapping, got {type(environment).__name__}")
    for name, value in environment.items():
        if not isinstance(name, str):
            raise TypeError(f"environment keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environment values must be strings, got {type(value).__name__}")

    hidden = {
        value
        for name, value in environment.items()
        if (specs[name].sensitive if name in specs else is_sensitive_name(name))
    }
    hidden.update(spec.default for spec in specs.values() if spec.sensitive)
    hidden.discard("")

    findings = [
        ContractFinding(MISSING, name, f"required variable {name!r} is not set")
        for name in sorted(set(specs) - set(environment))
    ]
    findings.extend(
        ContractFinding(EXTRA, name, f"variable {name!r} is not documented in .env.example")
        for name in sorted(set(environment) - set(specs))
    )
    for name in sorted(set(specs) & set(environment)):
        spec = specs[name]
        if _matches(spec.type, environment[name]):
            continue
        shown = _display(spec, environment[name], hidden)
        message = f"variable {name!r} expects type {spec.type}, got {shown}"
        findings.append(ContractFinding(TYPE_MISMATCH, name, message, spec.type, shown))
    return ContractReport(tuple(findings))
