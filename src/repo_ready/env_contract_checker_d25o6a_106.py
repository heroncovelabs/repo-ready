"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads the text of a
``.env.example`` file into an :class:`EnvExample`; :func:`check_env_contract`
compares a candidate environment mapping against it and returns an
:class:`EnvContractReport`; :func:`render_report` turns a report into text.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- Other lines read ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must be a shell identifier.
- Values may be single or double quoted.  An unquoted value ends at a
  whitespace-preceded ``#``; a quoted value ends at its closing quote.
- An inline comment may carry an annotation: ``# type: int|bool|url|secret``
  sets the expected type (default ``string``, unchecked), and ``# optional``
  marks the key as not required.  Any other comment text is ignored.
- A key defined twice, an unknown annotation or a malformed line raises
  :class:`EnvExampleError` with the 1-based line number.

Contract rules
--------------
- Every documented key is required unless annotated ``# optional``.
- A candidate key that is not documented is an ``extra`` finding (warning).
- A value that does not satisfy the documented type is a ``type`` finding
  (error).  ``int``: optional sign plus digits.  ``bool``: one of ``true``,
  ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``, ``off`` (any case).
  ``url``: a scheme and a host.  ``secret``: any non-empty value.  An empty
  value fails every type except ``string``.

Masking
-------
A key is *sensitive* when it is annotated ``# type: secret`` or its name
contains a secret-like fragment (``password``, ``token``, ``api_key``, ...).
Values of sensitive keys, from either the template or the candidate, never
appear in any finding or rendered output; they are shown as :data:`MASK`.
Findings never contain template values at all.  Findings are sorted by kind
in :data:`KINDS` order, then variable name.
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
    "EnvExample",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "****"
TYPES = frozenset({"string", "int", "bool", "url", "secret"})
KINDS = ("missing", "extra", "type")
_SEVERITY = {"missing": "error", "extra": "warning", "type": "error"}

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_EXPORT = re.compile(r"^export\s+", re.IGNORECASE)
_ANNOTATION = re.compile(r"^\s*type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_OPTIONAL = re.compile(r"^\s*optional\s*$", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*$")
# Lower-cased alphanumeric-only key fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "authorization", "credential", "passwd", "password", "privatekey", "secret", "token")


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable.  ``value`` is the template value (never printed)."""

    name: str
    value: str
    type: str
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvExample:
    """Parsed template: entries keyed by name, in file order."""

    entries: Mapping[str, EnvExampleEntry]


@dataclass(frozen=True)
class EnvContractFinding:
    """One problem.  ``kind`` is in :data:`KINDS`; ``severity`` is error or warning."""

    kind: str
    severity: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings.  ``ok`` is true when there are no error findings."""

    findings: tuple[EnvContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return all(f.severity != "error" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return ``value`` for display, or :data:`MASK` when the key is sensitive.

    ``secret`` is true for keys annotated ``# type: secret``; keys whose name
    looks sensitive are always masked.
    """
    return MASK if secret or is_sensitive_name(name) else repr(value)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-or-empty)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise EnvExampleError(line, "unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if not rest:
            return value, ""
        if not rest.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> EnvExample:
    """Parse ``.env.example`` text.  Raises :class:`EnvExampleError` when malformed."""
    entries: dict[str, EnvExampleEntry] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = _EXPORT.sub("", stripped, count=1)
        if "=" not in body:
            raise EnvExampleError(number, "expected KEY=VALUE")
        name, _, raw = body.partition("=")
        name = name.strip()
        if not _IDENT.match(name):
            raise EnvExampleError(number, f"invalid variable name {name!r}")
        if name in entries:
            raise EnvExampleError(number, f"duplicate variable {name!r}")
        value, comment = _split_value(raw, number)
        declared = "string"
        required = True
        for part in comment.split(";") if comment else ():
            annotation = _ANNOTATION.match(part)
            if annotation:
                declared = annotation.group(1).lower()
                if declared not in TYPES:
                    raise EnvExampleError(number, f"unknown type annotation {annotation.group(1)!r}")
            elif _OPTIONAL.match(part):
                required = False
        secret = declared == "secret" or is_sensitive_name(name)
        entries[name] = EnvExampleEntry(name, value, declared, required, secret, number)
    return EnvExample(entries=entries)


def _type_error(declared: str, value: str) -> bool:
    """Return True when ``value`` does not satisfy the ``declared`` type."""
    if declared == "string":
        return False
    if declared == "secret":
        return value == ""
    if value == "":
        return True
    if declared == "int":
        return _INT.match(value) is None
    if declared == "bool":
        return value.strip().lower() not in _BOOL_WORDS
    if declared == "url":
        if re.search(r"\s", value):
            return True
        try:
            parts = urlsplit(value)
        except ValueError:
            return True
        return not (parts.scheme and _SCHEME.match(parts.scheme) and parts.netloc)
    return True


def check_env_contract(example: EnvExample | str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` (name to value) with ``example``.

    ``example`` may be an :class:`EnvExample` or the template text.  Findings
    never contain template values, and candidate values of sensitive keys are
    masked.
    """
    if isinstance(example, str):
        example = parse_env_example(example)
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping of names to string values")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate names and values must be strings")

    findings: list[EnvContractFinding] = []

    def add(kind: str, name: str, message: str) -> None:
        findings.append(EnvContractFinding(kind, _SEVERITY[kind], name, message))

    for name in sorted(example.entries):
        entry = example.entries[name]
        if name not in candidate:
            if entry.required:
                add("missing", name, f"required variable {name} is not set")
            continue
        value = candidate[name]
        if _type_error(entry.type, value):
            add(
                "type",
                name,
                f"variable {name} is not a valid {entry.type}: {mask_value(name, value, entry.secret)}",
            )

    for name in sorted(candidate):
        if name not in example.entries:
            add("extra", name, f"variable {name} is not documented in .env.example")

    findings.sort(key=lambda f: (KINDS.index(f.kind), f.variable))
    return EnvContractReport(findings=tuple(findings))


def render_report(report: EnvContractReport) -> str:
    """Render a report as text, one finding per line, ending with a summary."""
    lines = [f"[{f.severity}] {f.kind}: {f.message}" for f in report.findings]
    errors = sum(1 for f in report.findings if f.severity == "error")
    warnings = len(report.findings) - errors
    lines.append(f"{'ok' if report.ok else 'failed'}: {errors} error(s), {warnings} warning(s)")
    return "\n".join(lines) + "\n"
