"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` template into an :class:`EnvExample`;
:func:`check_runtime_env` compares a candidate mapping with it and returns a
:class:`ContractReport`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (quoted content is kept verbatim, ``#`` included); an unquoted
value ends at a `` #`` inline comment.  An inline comment of the form
``# type: T`` annotates the variable, where ``T`` is one of
:data:`ANNOTATIONS`:

- ``int``: an optionally signed decimal integer;
- ``bool``: one of ``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``, ``off``
  (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any text, always masked in diagnostics.

Variables without an annotation are of type ``str``.  Every documented
variable is required.  A key defined twice, a malformed line and an unknown
annotation raise :class:`ValueError` with the 1-based line number; the value
is never echoed.

Masking
-------
A variable is *sensitive* when it is annotated ``secret`` or when one of its
underscore-separated name parts is in :data:`SENSITIVE_PARTS` (for example
``DB_PASSWORD`` or ``API_TOKEN``).  Sensitive values are replaced by
:data:`MASK` in every finding; raw values never appear in diagnostics.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATIONS",
    "MASK",
    "MISSING",
    "EXTRA",
    "TYPE_MISMATCH",
    "KINDS",
    "EnvEntry",
    "EnvExample",
    "Finding",
    "ContractReport",
    "parse_env_example",
    "parse_env_example_file",
    "check_runtime_env",
    "is_sensitive",
    "mask_value",
    "format_report",
]

#: Inline ``# type:`` annotations accepted in a template.
ANNOTATIONS: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Type used for variables without an annotation.
DEFAULT_TYPE = "str"

#: Name parts (split on ``_``, case-insensitive) that mark a variable as sensitive.
SENSITIVE_PARTS: frozenset[str] = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "KEY", "APIKEY", "PRIVATE", "CREDENTIAL", "CREDENTIALS", "AUTH"}
)

#: Replacement shown instead of any sensitive value.
MASK = "***"

#: Finding kinds.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, TYPE_MISMATCH, EXTRA)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented variable; ``value`` is unquoted, ``annotation`` is the declared type."""

    name: str
    value: str
    annotation: str
    line: int

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.name, self.annotation)


@dataclass(frozen=True)
class EnvExample:
    """Parsed ``.env.example`` template; ``entries`` follow template order."""

    entries: tuple[EnvEntry, ...]

    def get(self, name: str) -> EnvEntry | None:
        for entry in self.entries:
            if entry.name == name:
                return entry
        return None


@dataclass(frozen=True)
class Finding:
    """One contract violation.

    ``observed`` is the candidate value already masked when sensitive, or
    ``None`` when there is no candidate value (missing variables).  ``line``
    is the template line of the documented variable, ``0`` for extra keys.
    """

    kind: str
    variable: str
    line: int
    message: str
    observed: str | None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_runtime_env`; ``ok`` means no findings."""

    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive(name: str, annotation: str = DEFAULT_TYPE) -> bool:
    """Return ``True`` for ``secret``-annotated or sensitive-named variables."""
    if annotation == "secret":
        return True
    return any(part.upper() in SENSITIVE_PARTS for part in name.split("_"))


def mask_value(name: str, value: str, annotation: str = DEFAULT_TYPE) -> str:
    """Return ``value`` unless the variable is sensitive, in which case :data:`MASK`."""
    return MASK if is_sensitive(name, annotation) else value


def _parse_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment); raise ``ValueError`` if malformed."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {number} has an unterminated quoted value")
        tail = raw[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number} has text after a quoted value")
        return raw[1:end], tail
    parts = re.split(r"(?:^|\s)#", raw, maxsplit=1)
    comment = "#" + parts[1] if len(parts) == 2 else ""
    return parts[0].strip(), comment.strip()


def parse_env_example(text: str) -> EnvExample:
    """Parse ``.env.example`` text; see the module docstring for the format."""
    if not isinstance(text, str):
        raise TypeError(f"envExampleText must be a string, got {type(text).__name__}")
    entries: list[EnvEntry] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _parse_value(match.group(2).strip(), number)
        annotation = DEFAULT_TYPE
        annotated = _ANNOTATION_RE.fullmatch(comment)
        if annotated is not None:
            annotation = annotated.group(1)
            if annotation not in ANNOTATIONS:
                raise ValueError(f"line {number} has unknown type annotation {annotation!r}")
        if name in seen:
            raise ValueError(f"line {number} defines {name} again; first defined on line {seen[name]}")
        seen[name] = number
        entries.append(EnvEntry(name, value, annotation, number))
    return EnvExample(tuple(entries))


def parse_env_example_file(path: str | os.PathLike[str]) -> EnvExample:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it with :func:`parse_env_example`."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches_type(value: str, annotation: str) -> bool:
    if annotation == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_runtime_env(example: EnvExample, candidate: Mapping[str, str]) -> ContractReport:
    """Compare the candidate environment mapping with the parsed template.

    Reports documented variables absent from ``candidate`` (``missing``),
    values that fail their annotated type (``type_mismatch``) and candidate
    keys the template does not document (``extra``).  Findings are sorted by
    kind, then variable name.
    """
    if not isinstance(example, EnvExample):
        raise TypeError(f"example must be an EnvExample, got {type(example).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    findings: list[Finding] = []
    documented = {entry.name for entry in example.entries}
    for entry in example.entries:
        if entry.name not in candidate:
            findings.append(
                Finding(MISSING, entry.name, entry.line, f"{entry.name} is required but not set", None)
            )
            continue
        value = candidate[entry.name]
        if not _matches_type(value, entry.annotation):
            findings.append(
                Finding(
                    TYPE_MISMATCH,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.annotation}",
                    mask_value(entry.name, value, entry.annotation),
                )
            )
    for name in sorted(candidate):
        if name not in documented:
            findings.append(
                Finding(
                    EXTRA,
                    name,
                    0,
                    f"{name} is set but not documented in .env.example",
                    mask_value(name, candidate[name]),
                )
            )
    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.variable, f.line))
    return ContractReport(tuple(findings))


def format_report(report: ContractReport) -> str:
    """Render a report as one line per finding; ``OK`` when there are none."""
    if report.ok:
        return "OK"
    lines = []
    for finding in report.findings:
        suffix = "" if finding.observed is None else f" (value: {finding.observed})"
        lines.append(f"[{finding.kind}] {finding.variable}: {finding.message}{suffix}")
    return "\n".join(lines)
