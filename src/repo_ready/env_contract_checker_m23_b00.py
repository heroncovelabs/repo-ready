"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads dotenv-style text and :func:`check_env_contract`
compares a candidate mapping with it.  Everything is pure and deterministic:
nothing is read from disk or from the process environment.

Template syntax
---------------
- blank lines and ``#`` comment lines are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- values may be unquoted (a ``#`` preceded by whitespace starts a comment),
  single-quoted (literal) or double-quoted (``\\"`` and ``\\\\`` are unescaped);
- an inline comment may annotate the type: ``# type: int|bool|url|secret``.

Every declared key is required.  A repeated key takes its last declaration,
but stays secret if any declaration annotated it so.

Masking
-------
Values of secret-annotated or sensitive-named keys are replaced by
:data:`MASK` while parsing and reporting.  Other values are masked too when they
contain a sensitive value or may carry URL credentials (contain ``@``).  Error
messages name line numbers, keys and types, never values.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractReport",
    "EnvSpec",
    "TypeMismatch",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=(.*)")
_QUOTED_RE = re.compile(r"""(?:"((?:\\.|[^"\\])*)"|'([^']*)')(.*)""")
_COMMENT_RE = re.compile(r"\s#")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|PWD|CREDENTIAL|PRIVATE|API_?KEY"
    r"|ACCESS_?KEY|AUTH|SALT|COOKIE|SIGNATURE|DSN|CONNECTION_?STRING"
    r"|(?:^|[_.-])(?:KEY|PASS)(?:$|[_.-])"
)


@dataclass(frozen=True)
class EnvSpec:
    """One key declared in the template.

    ``type`` is one of :data:`TYPES` or ``None``.  ``value`` is the example
    value, already masked when it is sensitive.
    """

    name: str
    type: str | None
    value: str

    @property
    def sensitive(self) -> bool:
        """Whether this key's values must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not match its declared type.

    ``value`` is safe to display: it is :data:`MASK` when sensitive.
    """

    name: str
    expected: str
    value: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`; every tuple is sorted by key name."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    mismatches: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not (self.missing or self.extra or self.mismatches)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {
            "ok": self.ok,
            "missing": list(self.missing),
            "extra": list(self.extra),
            "mismatches": [asdict(item) for item in self.mismatches],
        }

    def format(self) -> str:
        """Return one line per problem: missing, then extra, then mismatches."""
        lines = [f"missing required key: {name}" for name in self.missing]
        lines += [f"extra undocumented key: {name}" for name in self.extra]
        lines += [
            f"type mismatch: {item.name} expected {item.expected}, got {item.value!r}"
            for item in self.mismatches
        ]
        return "\n".join(lines) if lines else "environment contract satisfied"


def is_sensitive_name(name: str) -> bool:
    """Return whether a key name suggests that its value is confidential."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs sorted by key name.

    Raises:
        TypeError: When ``text`` is not a string.
        ValueError: On a line that is not ``KEY=value``, a badly quoted value,
            or an unknown or conflicting type annotation.
    """
    entries = _parse_entries(text)
    secrets = _secrets(entries, {})
    specs = []
    for name, (kind, value) in sorted(entries.items()):
        sensitive = kind == "secret" or is_sensitive_name(name)
        specs.append(EnvSpec(name, kind, _display(value, sensitive, secrets)))
    return tuple(specs)


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the ``.env.example`` text.

    Args:
        example_text: Contents of the template.
        candidate: Environment names mapped to their string values.

    Returns:
        An :class:`EnvContractReport` with missing, extra and mistyped keys.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        ValueError: When the template cannot be parsed.
    """
    entries = _parse_entries(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {name!r} must be a string, got {type(value).__name__}")

    secrets = _secrets(entries, candidate)
    mismatches = []
    for name, (kind, _) in sorted(entries.items()):
        if kind is None or name not in candidate or _matches(kind, candidate[name]):
            continue
        sensitive = kind == "secret" or is_sensitive_name(name)
        mismatches.append(TypeMismatch(name, kind, _display(candidate[name], sensitive, secrets)))
    return EnvContractReport(
        missing=tuple(sorted(set(entries) - set(candidate))),
        extra=tuple(sorted(set(candidate) - set(entries))),
        mismatches=tuple(mismatches),
    )


def _parse_entries(text: str) -> dict[str, tuple[str | None, str]]:
    """Return ``{name: (type, raw_value)}``; raw values must not leave this module."""
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, tuple[str | None, str]] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        kind = _annotation(comment, number)
        if name in entries and entries[name][0] == "secret":
            kind = "secret"
        entries[name] = (kind, value)
    return entries


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    body = raw.lstrip()
    if body.startswith(('"', "'")):
        match = _QUOTED_RE.fullmatch(body)
        if match is None:
            raise ValueError(f"line {number}: unterminated quoted value")
        double, single, rest = match.groups()
        if rest.strip() and not rest.lstrip().startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        value = single if double is None else re.sub(r'\\(["\\])', r"\1", double)
        return value, rest.strip()
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return raw.strip(), ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def _annotation(comment: str, number: int) -> str | None:
    kinds = {kind.lower() for kind in _TYPE_RE.findall(comment)}
    if not kinds:
        return None
    if not kinds <= set(TYPES):
        raise ValueError(f"line {number}: unknown type annotation, expected one of {', '.join(TYPES)}")
    if len(kinds) > 1:
        raise ValueError(f"line {number}: conflicting type annotations")
    return kinds.pop()


def _secrets(
    entries: Mapping[str, tuple[str | None, str]], candidate: Mapping[str, str]
) -> frozenset[str]:
    """Collect every non-empty raw value belonging to a sensitive key."""

    def pairs() -> Iterable[tuple[str, str]]:
        yield from ((name, value) for name, (_, value) in entries.items())
        yield from candidate.items()

    return frozenset(
        value
        for name, value in pairs()
        if value and (is_sensitive_name(name) or entries.get(name, (None, ""))[0] == "secret")
    )


def _display(value: str, sensitive: bool, secrets: frozenset[str]) -> str:
    if sensitive or "@" in value or any(secret in value for secret in secrets):
        return MASK
    return value


def _matches(kind: str, value: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOLEANS
    if kind == "url":
        return _is_url(value)
    return True


def _is_url(value: str) -> bool:
    """Whether ``value`` is an absolute URL with a host (or a ``file:`` path)."""
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    if parts.scheme == "file":
        return bool(parts.path)
    return bool(parts.scheme and parts.hostname)
