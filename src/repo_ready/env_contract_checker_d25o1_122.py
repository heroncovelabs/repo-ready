"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``.
:func:`parse_env_example` turns template text into an :class:`EnvContract` and
:func:`check_env_contract` compares a candidate mapping with it.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single
quoted (literal) or double quoted (``\\"``, ``\\\\``, ``\\n``, ``\\r`` and
``\\t`` are unescaped).  An unquoted value ends at a ``#`` that follows
whitespace.  An inline comment may annotate the type as ``# type: NAME`` with a
name from :data:`TYPES`.  When a key is defined more than once the last
definition wins, but a key once annotated ``secret`` stays sensitive.

The check
---------
Every documented key is required.  Diagnostics are ordered by kind in
:data:`KINDS` order, then by key.  ``int`` is an optionally signed run of ASCII
digits, ``bool`` is one of ``true/false/1/0/yes/no/on/off`` (any case), ``url``
needs a scheme and a host, and ``secret`` or unannotated keys accept any string.

Masking
-------
A value is shown as :data:`MASK` when its key is annotated ``secret`` or has a
sensitive name, when it contains the value of such a key, or when it is a URL
that may carry credentials.  Parse errors name the line number only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractDiagnostic",
    "ContractReport",
    "EnvContract",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Placeholder shown instead of a sensitive value.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([^\s#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "r": "\r", "t": "\t"}
_SENSITIVE_RE = re.compile(
    r"secret|passw|passphrase|token|credential|private|api_?key|access_?key|auth|cookie|salt|signature|dsn"
    r"|(?:^|_)(?:key|pass|pwd)(?:_|$)",
    re.IGNORECASE,
)


class EnvExampleError(ValueError):
    """A ``.env.example`` template cannot be parsed; never quotes its content."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key.

    ``type`` is a member of :data:`TYPES` or ``None`` when unannotated.
    ``example`` is the template value and is left out of ``repr``.
    """

    name: str
    type: str | None = None
    sensitive: bool = False
    line: int = 0
    example: str = field(default="", repr=False)


@dataclass(frozen=True)
class EnvContract:
    """The documented keys of a template, sorted by name."""

    variables: tuple[EnvVarSpec, ...]


@dataclass(frozen=True)
class ContractDiagnostic:
    """One contract violation.

    ``value`` is the candidate value of a type mismatch, already masked when
    sensitive, and ``None`` for missing and extra keys.
    """

    kind: str
    key: str
    message: str
    expected_type: str | None = None
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[ContractDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there is no diagnostic."""
        return not self.diagnostics

    def format(self) -> str:
        """Return one line per diagnostic, or a single success line."""
        if self.ok:
            return "ok: environment matches the contract"
        return "\n".join(diagnostic.message for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a key name suggests that its value is confidential."""
    return _SENSITIVE_RE.search(name) is not None


def _error(number: int, problem: str) -> EnvExampleError:
    return EnvExampleError(f"line {number}: {problem}")


def _parse_quoted(text: str, number: int) -> tuple[str, str]:
    """Split ``text``, which starts with a quote, into ``(value, rest)``."""
    quote = text[0]
    value: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(value), text[index + 1 :]
        if quote == '"' and char == "\\" and text[index + 1 : index + 2] in _ESCAPES:
            value.append(_ESCAPES[text[index + 1]])
            index += 2
            continue
        value.append(char)
        index += 1
    raise _error(number, "unterminated quoted value")


def _parse_assignment(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        value, rest = _parse_quoted(stripped, number)
        comment = rest.strip()
        if comment and not comment.startswith("#"):
            raise _error(number, "unexpected text after quoted value")
        return value, comment
    match = _COMMENT_RE.search(raw)
    if match is None:
        return stripped, ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotation(comment: str, number: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    declared = match.group(1).lower()
    if declared not in TYPES:
        raise _error(number, f"unsupported type annotation; expected one of {', '.join(TYPES)}")
    return declared


def parse_env_example(text: str) -> EnvContract:
    """Parse the text of a ``.env.example`` template.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: On a malformed line, a bad quoted value or an
            unsupported type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise _error(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _parse_assignment(match.group(2), number)
        declared = _annotation(comment, number)
        previous = specs.get(name)
        sensitive = (
            declared == "secret" or is_sensitive_name(name) or (previous is not None and previous.sensitive)
        )
        specs[name] = EnvVarSpec(name, declared, sensitive, number, value)
    return EnvContract(tuple(specs[name] for name in sorted(specs)))


def load_env_example(path: str | os.PathLike[str]) -> EnvContract:
    """Read and parse a UTF-8 ``.env.example`` file.

    Raises:
        OSError: When the file cannot be read.
        EnvExampleError: When it is not UTF-8 or cannot be parsed.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise EnvExampleError("template is not valid UTF-8") from None
    return parse_env_example(text)


def _matches_type(value: str, declared: str | None) -> bool:
    if declared == "int":
        return _INT_RE.fullmatch(value) is not None
    if declared == "bool":
        return value.lower() in _BOOLEANS
    if declared == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            # Accessing ``port`` validates it.
            parts.port
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def _masked(value: str, sensitive: bool, secrets: frozenset[str]) -> str:
    if sensitive or ("://" in value and "@" in value) or any(secret in value for secret in secrets):
        return MASK
    return value


def check_env_contract(contract: EnvContract | str, environ: Mapping[str, str]) -> ContractReport:
    """Compare the candidate ``environ`` with ``contract``.

    Args:
        contract: A parsed :class:`EnvContract` or ``.env.example`` text.
        environ: Candidate variable names mapped to string values.

    Raises:
        TypeError: When an argument, a key or a value has the wrong type.
        EnvExampleError: When template text cannot be parsed.
    """
    if isinstance(contract, str):
        contract = parse_env_example(contract)
    elif not isinstance(contract, EnvContract):
        raise TypeError(f"contract must be an EnvContract or a string, got {type(contract).__name__}")
    if not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping, got {type(environ).__name__}")
    for key, value in environ.items():
        if not isinstance(key, str):
            raise TypeError(f"environ keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environ value of {key!r} must be a string, got {type(value).__name__}")

    specs = {spec.name: spec for spec in contract.variables}
    sensitive_keys = {name for name, spec in specs.items() if spec.sensitive}
    sensitive_keys.update(key for key in environ if is_sensitive_name(key))
    secrets = {environ[key] for key in sensitive_keys if key in environ}
    secrets.update(specs[key].example for key in sensitive_keys if key in specs)
    secrets.discard("")

    diagnostics = [
        ContractDiagnostic(MISSING_KEY, name, f"missing required key: {name}", specs[name].type)
        for name in sorted(specs.keys() - set(environ))
    ]
    diagnostics.extend(
        ContractDiagnostic(EXTRA_KEY, key, f"extra undocumented key: {key}")
        for key in sorted(set(environ) - specs.keys())
    )
    for name in sorted(specs.keys() & set(environ)):
        declared = specs[name].type
        value = environ[name]
        if _matches_type(value, declared):
            continue
        shown = _masked(value, name in sensitive_keys, frozenset(secrets))
        quoted = MASK if shown == MASK else repr(shown)
        message = f"type mismatch for {name}: expected {declared}, got {quoted}"
        diagnostics.append(ContractDiagnostic(TYPE_MISMATCH, name, message, declared, shown))
    return ContractReport(tuple(diagnostics))
