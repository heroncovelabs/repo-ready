"""Check a runtime environment mapping against a ``.env.example`` contract.

The contract
------------
Every key declared in ``.env.example`` is required.  Lines are ``KEY=value``,
optionally prefixed with ``export``; blank lines and ``#`` comment lines are
ignored.  Values may be single quoted (literal) or double quoted (``\\"``,
``\\\\``, ``\\n``, ``\\r`` and ``\\t`` escapes).  In an unquoted value a ``#``
starts a comment only at the start of the value or after whitespace.

A comment on the same line as a declaration may annotate it with
``# type: int``, ``bool``, ``url`` or ``secret``.  Other comments, including
unknown type names, are ignored.  A repeated key takes its last declaration,
but stays secret if any declaration of it was annotated ``secret``.

Types
-----
- ``int``: ASCII digits with an optional sign;
- ``bool``: ``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on`` or
  ``off``, in any case;
- ``url``: a scheme and a host, a valid port if any, and no whitespace;
- ``secret`` and unannotated keys accept any string.

Masking
-------
A value is replaced by :data:`MASK` when its key is annotated ``secret`` or has
a sensitive name, when it is a URL carrying credentials, or when it contains
any such value.  Diagnostics never include the values of undocumented keys, and
parse errors never include line content.  Nothing is read from the process
environment or from disk: callers pass the text and the mapping.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "EnvEntry",
    "EnvExampleError",
    "EnvFinding",
    "EnvReport",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Replacement for every sensitive value; fixed so that length is not revealed.
MASK = "********"

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASS|PWD|KEY|CREDENTIAL|AUTH|PRIVATE|CERT|DSN|SALT|COOKIE|SESSION|SIGNATURE",
    re.IGNORECASE,
)
_DECLARATION = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=(.*)")
_QUOTED = re.compile(r""""((?:\\.|[^"\\])*)"|'([^']*)'""")
_COMMENT_START = re.compile(r"(?:^|\s)#")
_ANNOTATION = re.compile(r"#\s*type\s*:\s*(int|bool|url|secret)(?![\w-])", re.IGNORECASE)
_ESCAPE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
_INTEGER = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class EnvExampleError(ValueError):
    """A malformed ``.env.example`` line; the message never quotes the line."""


@dataclass(frozen=True)
class EnvEntry:
    """One declaration: ``type`` is ``int``, ``bool``, ``url``, ``secret`` or ``None``.

    ``value`` is the raw example value and is left out of ``repr``.
    """

    name: str
    type: str | None
    secret: bool
    line: int
    value: str = field(repr=False)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic.

    ``value`` is set only for :data:`TYPE_MISMATCH` and is :data:`MASK` when
    sensitive.  ``expected`` is the declared type of a mismatch.
    """

    kind: str
    name: str
    message: str
    expected: str | None = None
    value: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Return the finding as a plain, already masked dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class EnvReport:
    """Findings sorted by kind in :data:`KINDS` order, then by name."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        """Whether the candidate satisfies the contract."""
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or an ``ok`` line."""
        if self.ok:
            return "ok: environment matches the contract"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.findings)

    def to_dict(self) -> dict[str, object]:
        """Return the report as a plain, already masked dictionary."""
        return {"ok": self.ok, "findings": [item.to_dict() for item in self.findings]}


def is_sensitive_name(name: str) -> bool:
    """Whether a variable name suggests that its value is sensitive."""
    return _SENSITIVE_NAME.search(name) is not None


def _parse_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text.startswith(("'", '"')):
        match = _QUOTED.match(text)
        if match is None:
            raise EnvExampleError(f"line {number}: unterminated quoted value")
        rest = text[match.end() :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {number}: unexpected text after quoted value")
        double, single = match.groups()
        if double is None:
            return single, rest
        return _ESCAPE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(0)), double), rest
    # Search the unstripped text so that ``KEY= # note`` has an empty value.
    comment = _COMMENT_START.search(raw)
    if comment is None:
        return text, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is not a comment or ``KEY=value``, or its
            quoting is malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    entries: dict[str, EnvEntry] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _DECLARATION.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _parse_value(match.group(2), number)
        types = [item.lower() for item in _ANNOTATION.findall(comment)]
        previous = entries.get(name)
        secret = "secret" in types or (previous is not None and previous.secret)
        declared = next((item for item in types if item != "secret"), None)
        if declared is None and "secret" in types:
            declared = "secret"
        entries[name] = EnvEntry(name, declared, secret, number, value)
    return entries


def _is_url(value: str) -> bool:
    if any(char.isspace() or not char.isprintable() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an unusable port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, expected: str) -> bool:
    if expected == "int":
        return _INTEGER.fullmatch(value) is not None
    if expected == "bool":
        return value.lower() in _BOOLEANS
    if expected == "url":
        return _is_url(value)
    return True


def _has_credentials(value: str) -> bool:
    """Whether a URL-like value has user information or a sensitive parameter."""
    _, separator, rest = value.partition("://")
    if not separator:
        return False
    # Deliberately broad: a malformed URL with an unescaped password is masked too.
    if "@" in rest:
        return True
    parameters = re.split(r"[?&#;]", rest)[1:]
    return any(is_sensitive_name(item.partition("=")[0]) for item in parameters)


def _is_sensitive(name: str, value: str, entries: Mapping[str, EnvEntry]) -> bool:
    entry = entries.get(name)
    return (
        (entry is not None and entry.secret)
        or is_sensitive_name(name)
        or _has_credentials(value)
    )


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvReport:
    """Validate ``candidate`` against the contract in ``example_text``.

    Args:
        example_text: The content of a ``.env.example`` file.
        candidate: Runtime variable names mapped to their string values.

    Returns:
        An :class:`EnvReport` of missing, undocumented and mistyped keys.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not
            a mapping, or any of its names or values is not a string.
        EnvExampleError: When the example text is malformed.
    """
    entries = parse_env_example(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate names must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate values must be strings, got {type(value).__name__}")

    pairs = [(entry.name, entry.value) for entry in entries.values()]
    pairs.extend(candidate.items())
    secrets = {value for name, value in pairs if value and _is_sensitive(name, value, entries)}

    findings = [
        EnvFinding(MISSING_KEY, name, f"required key {name!r} is missing")
        for name in sorted(entries.keys() - candidate.keys())
    ]
    findings.extend(
        EnvFinding(EXTRA_KEY, name, f"key {name!r} is not documented in .env.example")
        for name in sorted(candidate.keys() - entries.keys())
    )
    for name in sorted(entries.keys() & candidate.keys()):
        expected = entries[name].type
        value = candidate[name]
        if expected is None or _matches_type(value, expected):
            continue
        hidden = _is_sensitive(name, value, entries) or any(item in value for item in secrets)
        shown = MASK if hidden else value
        message = f"key {name!r} expects type {expected}, got {shown!r}"
        findings.append(EnvFinding(TYPE_MISMATCH, name, message, expected, shown))
    return EnvReport(tuple(findings))
