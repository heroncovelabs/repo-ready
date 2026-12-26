"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same template and candidate
always produce the same :class:`ContractReport`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``
(optionally prefixed by ``export``).  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  An inline comment may carry
a type annotation ``# type: int|bool|url|secret``; an annotation of any other
name is reported as an ``unknown_type`` issue.  A key whose annotation comment
contains the word ``optional`` is optional; every other documented key is
required.  The first definition of a key wins; later ones are reported as
``duplicate_key``.

Checks
------
- ``missing_required``: a required key is absent or empty in the candidate.
- ``extra_undocumented``: the candidate sets a key the template never documents.
- ``type_mismatch``: a non-empty candidate value does not satisfy the annotated
  type.  ``int`` needs an integer literal, ``bool`` one of
  true/false/1/0/yes/no/on/off, ``url`` a value with scheme and host, and
  ``secret`` any non-blank text.  Unannotated keys are not type checked.

Masking
-------
A key is sensitive when it is annotated ``secret`` or its name contains one of
:data:`SENSITIVE_MARKERS`.  Its value is replaced by :data:`MASK` everywhere a
value is shown: in :attr:`ContractIssue.observed` and in :func:`render_report`.
Messages never contain candidate values.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "ISSUE_KINDS",
    "MASK",
    "SENSITIVE_MARKERS",
    "ContractIssue",
    "ContractReport",
    "TemplateEntry",
    "check_env_contract",
    "check_env_contract_file",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
    "render_report",
]

#: Types accepted in ``# type:`` annotations.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Issue kinds, in report order.
MALFORMED_LINE = "malformed_line"
UNKNOWN_TYPE = "unknown_type"
DUPLICATE_KEY = "duplicate_key"
MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
ISSUE_KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    UNKNOWN_TYPE,
    DUPLICATE_KEY,
    MISSING_REQUIRED,
    EXTRA_UNDOCUMENTED,
    TYPE_MISMATCH,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}

#: Text shown in place of any sensitive value.
MASK = "***"
#: Name fragments that mark a variable as sensitive.
SENSITIVE_MARKERS: tuple[str, ...] = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "PRIVATE", "CREDENTIAL", "API_KEY")

_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*(\S*)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class TemplateEntry:
    """One documented key of a ``.env.example`` file.

    ``annotation`` is the declared type or ``None``; ``required`` is ``False``
    only when the comment says ``optional``.
    """

    name: str
    example: str
    annotation: str | None
    required: bool
    line: int


@dataclass(frozen=True)
class ContractIssue:
    """One problem found; ``observed`` is the masked candidate value or ``None``."""

    kind: str
    variable: str
    line: int
    message: str
    observed: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    issues: tuple[ContractIssue, ...]
    documented: int
    required: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when no issue was found."""
        return not self.issues


def is_sensitive(name: str, annotation: str | None = None) -> bool:
    """Return ``True`` when a variable's value must be masked."""
    if annotation == "secret":
        return True
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def mask_value(name: str, value: str, annotation: str | None = None) -> str:
    """Return :data:`MASK` for a sensitive variable, otherwise ``value``."""
    return MASK if is_sensitive(name, annotation) else value


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the raw right-hand side into ``(value, comment)``; ``None`` when unparsable."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest[1:] if rest else ""
    parts = re.split(r"(?:^|\s+)#", raw, maxsplit=1)
    value = parts[0].strip()
    comment = parts[1] if len(parts) > 1 else ""
    return value, comment


def parse_env_example(text: str) -> tuple[dict[str, TemplateEntry], list[ContractIssue]]:
    """Parse ``.env.example`` text into documented entries and template issues.

    The first definition of a key wins.  Malformed lines, unknown annotations
    and duplicate keys are returned as issues rather than raising.  Raises
    :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    issues: list[ContractIssue] = []
    for number, line in enumerate(text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        split = _split_value(match.group(2)) if match else None
        if match is None or split is None:
            issues.append(
                ContractIssue(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        example, comment = split
        if name in entries:
            issues.append(
                ContractIssue(
                    DUPLICATE_KEY,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {entries[name].line} wins",
                )
            )
            continue
        annotation = None
        note = _ANNOTATION_RE.search(comment)
        if note is not None:
            annotation = note.group(1)
            if annotation not in ANNOTATION_TYPES:
                issues.append(
                    ContractIssue(
                        UNKNOWN_TYPE,
                        name,
                        number,
                        f"{name} has unknown type annotation on line {number}; "
                        f"expected one of {', '.join(ANNOTATION_TYPES)}",
                    )
                )
                annotation = None
        required = not re.search(r"\boptional\b", comment, re.IGNORECASE)
        entries[name] = TemplateEntry(name, example, annotation, required, number)
    return entries, issues


def _type_ok(value: str, annotation: str) -> bool:
    if annotation == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if annotation == "secret":
        return bool(value.strip())
    return True


def _validate_candidate(candidate: object) -> Mapping[str, str]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate key must be a string, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {key} must be a string, got {type(value).__name__}")
    return candidate


def check_env_contract(env_example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a candidate runtime mapping with the ``.env.example`` contract.

    Raises :class:`TypeError` for a non-string template or a candidate that is
    not a mapping of string keys to string values.  Issues never contain raw
    values of sensitive variables; see :func:`mask_value`.
    """
    entries, issues = parse_env_example(env_example_text)
    values = _validate_candidate(candidate)
    for entry in entries.values():
        raw = values.get(entry.name, "")
        if entry.required and not raw.strip():
            issues.append(
                ContractIssue(
                    MISSING_REQUIRED,
                    entry.name,
                    entry.line,
                    f"{entry.name} is required by .env.example but is missing or empty",
                )
            )
            continue
        if raw and entry.annotation is not None and not _type_ok(raw, entry.annotation):
            issues.append(
                ContractIssue(
                    TYPE_MISMATCH,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.annotation}",
                    observed=mask_value(entry.name, raw, entry.annotation),
                )
            )
    for name in sorted(values):
        if name not in entries:
            issues.append(
                ContractIssue(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"{name} is set but not documented in .env.example",
                    observed=mask_value(name, values[name]),
                )
            )
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.variable, issue.line))
    return ContractReport(tuple(issues), len(entries), sum(1 for e in entries.values() if e.required))


def _read_example(path: object) -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"env example path must be a path, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[dict[str, TemplateEntry], list[ContractIssue]]:
    """Read the ``.env.example`` file at ``path`` and parse it with :func:`parse_env_example`.

    Raises :class:`TypeError` for a non-path argument and :class:`OSError` when
    the file cannot be read.
    """
    return parse_env_example(_read_example(path))


def check_env_contract_file(path: str | os.PathLike[str], candidate: Mapping[str, str]) -> ContractReport:
    """Check ``candidate`` against the ``.env.example`` file at ``path``."""
    return check_env_contract(_read_example(path), candidate)


def render_report(report: ContractReport) -> str:
    """Render ``report`` as text; sensitive values are already masked in issues."""
    lines = [
        f"documented={report.documented} required={report.required} issues={len(report.issues)}",
    ]
    for issue in report.issues:
        where = f"line {issue.line}" if issue.line else "candidate"
        shown = f" observed={issue.observed}" if issue.observed is not None else ""
        lines.append(f"[{issue.kind}] {issue.variable or '<malformed>'} ({where}): {issue.message}{shown}")
    return "\n".join(lines) + "\n"
