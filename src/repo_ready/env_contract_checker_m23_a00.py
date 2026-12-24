"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from the
process environment.  :func:`parse_env_example` turns template text into
:class:`EnvVarSpec` records and :func:`check_env_contract` compares a candidate
mapping with them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal), double quoted (``\\"`` and ``\\\\`` are unescaped) or unquoted, in
which case a ``#`` preceded by whitespace starts an inline comment.  An inline
comment may annotate the type: ``# type: int|bool|url|secret``.  Unannotated
variables are ``str``.  When a key is defined twice the last definition wins,
except that a key once annotated ``secret`` stays ``secret``.  Every documented
key is required.

Masking
-------
A value is shown as :data:`MASK` when its key is annotated ``secret`` or has a
sensitive name, when it contains any such value (from the template or the
candidate), or when it looks like a URL carrying credentials or a query.
Parse errors report line numbers only and never quote template text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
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
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Types that may be annotated; unannotated variables are ``"str"``.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Fixed replacement for hidden values; it does not reveal their length.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_ESCAPE_RE = re.compile(r'\\(["\\])')
_INLINE_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

# Word boundaries in ``apiKey`` (lower to upper) and ``SSHKey`` (acronym to word).
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SENSITIVE_FRAGMENTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "PGPASS",
    "TOKEN",
    "CREDENTIAL",
    "APIKEY",
    "ACCESSKEY",
    "PRIVATEKEY",
    "CONNECTION_STRING",
)
# Matched at the end of a word, so that joined forms such as ``DBPWD`` count.
_SENSITIVE_SUFFIXES = ("KEY", "KEYS", "PASS", "PWD", "AUTH", "SALT", "COOKIE", "DSN")
# Ordinary words that merely happen to end in one of the suffixes.
_HARMLESS_WORDS = frozenset(
    {"MONKEY", "MONKEYS", "DONKEY", "TURKEY", "HOCKEY", "JOCKEY", "WHISKEY", "COMPASS", "BYPASS"}
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``value`` is left out of ``repr`` to avoid leaks."""

    name: str
    type: str
    line: int
    value: str = field(default="", repr=False)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation.

    ``expected`` is the documented type (``""`` for an extra key).  ``value`` is
    the offending value, already masked where needed, for a type mismatch and
    ``None`` otherwise.
    """

    kind: str
    name: str
    expected: str
    value: str | None
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable name."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if not self.findings:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "findings": [asdict(item) for item in self.findings]}


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests that its value is confidential."""
    upper = _CAMEL_RE.sub("_", name).upper()
    if any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS):
        return True
    # Digits separate words too, so ``KEY2`` and ``PASS1`` still match.
    return any(
        word.endswith(_SENSITIVE_SUFFIXES) and word not in _HARMLESS_WORDS
        for word in re.split(r"[^A-Z]+", upper)
    )


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if text[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if text[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.match(text)
        if match is None:
            raise EnvExampleError(line, "unterminated quoted value")
        rest = text[match.end() :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        value = match.group(1)
        if text[0] == '"':
            value = _ESCAPE_RE.sub(r"\1", value)
        return value, rest
    # Search the unstripped text so that ``KEY= # note`` is an empty value.
    comment = _INLINE_COMMENT_RE.search(raw)
    if comment is None:
        return text, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def _annotated_type(comment: str, line: int) -> str:
    found = [item.lower() for item in _ANNOTATION_RE.findall(comment)]
    if any(item not in TYPES for item in found):
        raise EnvExampleError(line, f"unknown type annotation; expected one of {', '.join(TYPES)}")
    if "secret" in found:
        return "secret"
    return found[0] if found else "str"


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: For a line that is not ``KEY=VALUE``, a badly quoted
            value or an unknown type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f".env.example content must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "expected KEY=VALUE")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        var_type = _annotated_type(comment, number)
        if name in specs and specs[name].type == "secret":
            var_type = "secret"
        specs[name] = EnvVarSpec(name, var_type, number, value)
    return specs


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError for a non-numeric or out-of-range port.
    except ValueError:
        return False
    if parts.scheme == "file":
        return bool(parts.path)
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    return True


def _secret_values(specs: Mapping[str, EnvVarSpec], environ: Mapping[str, str]) -> set[str]:
    """Return every non-empty confidential value in the template and candidate."""
    secret_names = {name for name, spec in specs.items() if spec.type == "secret"}
    secret_names.update(name for name in (*specs, *environ) if is_sensitive_name(name))
    values = {environ[name] for name in secret_names if name in environ}
    values.update(specs[name].value for name in secret_names if name in specs)
    values.discard("")
    return values


def _display_value(name: str, value: str, secrets: set[str]) -> str:
    hidden = (
        is_sensitive_name(name)
        or any(secret in value for secret in secrets)
        or "@" in value
        or ("://" in value and "?" in value)
    )
    return MASK if hidden else value


def check_env_contract(example: str, environ: Mapping[str, str]) -> EnvContractReport:
    """Compare the candidate ``environ`` with ``.env.example`` text.

    A documented key absent from ``environ`` is missing (an empty value is
    present and is type checked), a key in ``environ`` that the template does
    not document is extra, and a value that does not satisfy its ``int``,
    ``bool`` or ``url`` annotation is a type mismatch.

    Raises:
        TypeError: When ``example`` is not a string, ``environ`` is not a
            mapping, or it holds a non-string key or value.
        EnvExampleError: When the template cannot be parsed.
    """
    specs = parse_env_example(example)
    if not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping, got {type(environ).__name__}")
    for name, value in environ.items():
        if not isinstance(name, str):
            raise TypeError(f"environ keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environ value of {name!r} must be a string, got {type(value).__name__}")

    secrets = _secret_values(specs, environ)
    findings: list[EnvContractFinding] = []
    for name in sorted(specs.keys() - environ.keys()):
        message = f"required variable {name!r} is missing"
        findings.append(EnvContractFinding(MISSING_KEY, name, specs[name].type, None, message))
    for name in sorted(environ.keys() - specs.keys()):
        message = f"variable {name!r} is not documented in .env.example"
        findings.append(EnvContractFinding(EXTRA_KEY, name, "", None, message))
    for name in sorted(specs.keys() & environ.keys()):
        var_type = specs[name].type
        if _matches_type(environ[name], var_type):
            continue
        shown = _display_value(name, environ[name], secrets)
        message = f"variable {name!r} expects type {var_type}, got {shown!r}"
        findings.append(EnvContractFinding(TYPE_MISMATCH, name, var_type, shown, message))
    return EnvContractReport(tuple(findings))
