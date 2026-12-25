"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same template and candidate always
give the same :class:`ContractReport`.

The template
------------
:func:`parse_env_example` reads ``KEY=VALUE`` lines (optionally prefixed with
``export``).  Blank lines and ``#`` comments are skipped.  Values may be single
or double quoted (a ``#`` inside quotes is literal); an unquoted value ends at a
whitespace-preceded ``#`` inline comment.

An inline comment may carry:

- ``# type: int|bool|url|secret`` -- the declared type of the variable.  Without
  an annotation the type is ``string``, which accepts any text.
- ``# optional`` -- the variable may be absent.  Every other documented variable
  is required.

Malformed templates (bad lines, unterminated quotes, text after a closing quote,
unknown type annotations, duplicate keys) raise :class:`EnvExampleError`.  Its
message names the line number only, never the value, so template secrets are
not echoed.

The check
---------
:func:`check_env_candidate` compares a candidate mapping with the template and
returns a :class:`ContractReport` listing:

- ``missing``: required variables absent from the candidate;
- ``extra``: candidate keys the template does not document;
- ``type_errors``: :class:`TypeIssue` records for values that do not match
  their declared type.

Masking
-------
A variable is *sensitive* when its type is ``secret`` or its name contains
``PASSWORD``, ``PASSWD``, ``SECRET``, ``TOKEN``, ``APIKEY``/``API_KEY``,
``PRIVATE`` or ``CREDENTIAL`` (case-insensitive).  The value of a sensitive
variable is replaced by :data:`MASK` in every :class:`TypeIssue` and in
:func:`render_report`; raw sensitive values never appear in diagnostics.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_NAMES",
    "ContractReport",
    "EnvEntry",
    "EnvExampleError",
    "TypeIssue",
    "check_env_candidate",
    "is_sensitive",
    "parse_env_example",
    "parse_env_example_file",
    "render_report",
]

#: Replacement shown in place of sensitive values.
MASK = "********"

#: Declared types accepted in ``# type:`` annotations (``string`` is the default).
TYPE_NAMES: tuple[str, ...] = ("int", "bool", "url", "secret")

_DEFAULT_TYPE = "string"
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_INLINE_COMMENT_RE = re.compile(r"(^|\s)#")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"#\s*optional\b", re.IGNORECASE)
_SENSITIVE_NAME_RE = re.compile(r"PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE|CREDENTIAL", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example``; messages never include values."""


@dataclass(frozen=True)
class EnvEntry:
    """One documented variable of the template."""

    name: str
    value: str
    line: int
    type: str
    required: bool


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that does not match its declared type.

    ``shown`` is the value safe for diagnostics: :data:`MASK` for sensitive
    variables, the raw value otherwise.
    """

    name: str
    expected: str
    shown: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_candidate`; all tuples are sorted."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeIssue, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no missing, extra or mistyped variables."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive(name: str, var_type: str = _DEFAULT_TYPE) -> bool:
    """Return ``True`` when values of ``name`` must be masked in diagnostics."""
    return var_type == "secret" or _SENSITIVE_NAME_RE.search(name) is not None


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {number}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {number}: unexpected text after quoted value")
        return raw[1:end], rest
    match = _INLINE_COMMENT_RE.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse the text of a ``.env.example`` into entries keyed by variable name."""
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, EnvEntry] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        if name in entries:
            raise EnvExampleError(f"line {number}: {name} is already defined")
        value, comment = _split_value(match.group(2), number)
        var_type = _DEFAULT_TYPE
        annotation = _ANNOTATION_RE.search(comment)
        if annotation is not None:
            declared = annotation.group(1).lower()
            if declared not in TYPE_NAMES:
                raise EnvExampleError(f"line {number}: unknown type annotation {declared!r}")
            var_type = declared
        required = _OPTIONAL_RE.search(comment) is None
        entries[name] = EnvEntry(name, value, number, var_type, required)
    return entries


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, EnvEntry]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _is_valid(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_candidate(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` (runtime variables) with the template ``example_text``."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    entries = parse_env_example(example_text)
    missing = tuple(sorted(name for name, entry in entries.items() if entry.required and name not in candidate))
    extra = tuple(sorted(str(key) for key in candidate if key not in entries))
    issues: list[TypeIssue] = []
    for name in sorted(entries):
        if name not in candidate:
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string, got {type(value).__name__}")
        entry = entries[name]
        if not _is_valid(value, entry.type):
            sensitive = is_sensitive(name, entry.type)
            issues.append(TypeIssue(name, entry.type, MASK if sensitive else value))
    return ContractReport(missing, extra, tuple(issues))


def render_report(report: ContractReport) -> str:
    """Return human-readable diagnostics; sensitive values are already masked."""
    if not isinstance(report, ContractReport):
        raise TypeError(f"report must be a ContractReport, got {type(report).__name__}")
    lines: list[str] = []
    if report.missing:
        lines.append("missing required: " + ", ".join(report.missing))
    if report.extra:
        lines.append("extra undocumented: " + ", ".join(report.extra))
    for issue in report.type_errors:
        lines.append(f"type error: {issue.name} expected {issue.expected}, got {issue.shown}")
    if not lines:
        lines.append("ok")
    return "\n".join(lines)
