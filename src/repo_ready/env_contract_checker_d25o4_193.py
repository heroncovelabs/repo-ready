"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, reads inline type annotations of the form
``# type: int|bool|url|secret`` and validates a candidate mapping (the
runtime environment) against the template.  It reports:

- missing required keys (documented keys absent from the candidate mapping);
- extra undocumented keys (candidate keys the template does not document);
- type mismatches (a candidate value that does not fit the annotated type).

Parsing rules
-------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE`` optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at an inline `` #`` comment.  The
first definition of a key wins; later duplicates are reported.

A key is *required* unless its annotation is followed by ``optional``
(``# type: int optional``).  An annotation is only read from the trailing
comment of a line.  Without an annotation the type is ``str``.

Masking
-------
A value is sensitive when its type is ``secret`` or its key name contains
one of the words in :data:`SENSITIVE_WORDS`.  Sensitive values are never
written into any finding, message or report field: they are replaced with
:data:`MASK`.  Type mismatch messages name the expected type but never the
offending value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "KINDS",
    "MASK",
    "CheckFinding",
    "CheckReport",
    "TemplateEntry",
    "check_env_contract",
    "check_env_contract_file",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Mask written in place of every sensitive value.
MASK = "********"

#: Annotation type names accepted after ``# type:``.
ANNOTATION_TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
DUPLICATE_KEY = "duplicate_key"
BAD_ANNOTATION = "bad_annotation"
KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    BAD_ANNOTATION,
    DUPLICATE_KEY,
    MISSING_REQUIRED,
    EXTRA_UNDOCUMENTED,
    TYPE_MISMATCH,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Lower-case words that mark a key name as sensitive.
SENSITIVE_WORDS: frozenset[str] = frozenset(
    {"secret", "secrets", "password", "passwd", "token", "key", "credential", "credentials", "private"}
)

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)(?:\s+(optional))?\s*$")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TemplateEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    value: str = field(repr=False)  # raw value; kept out of reprs so it is never echoed
    line: int
    type: str = "str"
    optional: bool = False

    @property
    def required(self) -> bool:
        """Return ``True`` unless the annotation marks the key optional."""
        return not self.optional

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True)
class CheckFinding:
    """One contract violation.  ``value`` is already masked when sensitive."""

    kind: str
    variable: str
    line: int
    message: str


@dataclass(frozen=True)
class CheckReport:
    """Result of :func:`check_env_contract`.  ``findings`` are sorted."""

    findings: tuple[CheckFinding, ...]
    documented: int
    checked: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings at all."""
        return not self.findings

    def by_kind(self, kind: str) -> tuple[CheckFinding, ...]:
        """Return the findings of one kind, in report order."""
        return tuple(finding for finding in self.findings if finding.kind == kind)


def is_sensitive(name: str, var_type: str = "str") -> bool:
    """Return ``True`` when a key of this name and annotated type is secret."""
    if var_type == "secret":
        return True
    words = re.split(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])", name)
    return any(word.lower() in SENSITIVE_WORDS for word in words if word)


def mask_value(name: str, value: str, var_type: str = "str") -> str:
    """Return ``value`` unchanged unless it is sensitive, then :data:`MASK`."""
    return MASK if is_sensitive(name, var_type) else value


def _parse_value(raw: str) -> str | None:
    """Return the unquoted value, or ``None`` when a quote is malformed."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end]
    return re.split(r"\s#", raw, maxsplit=1)[0].strip()


def _parse_annotation(comment: str) -> tuple[str, bool] | None:
    """Return ``(type, optional)`` for a ``# type:`` comment, else ``None``."""
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    return match.group(1), match.group(2) is not None


def parse_env_example(text: str) -> tuple[dict[str, TemplateEntry], list[CheckFinding]]:
    """Parse ``.env.example`` text into entries plus template-level findings.

    The first definition of a key wins.  Malformed lines, unknown annotation
    types and duplicate keys produce findings; malformed values are never
    echoed.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    findings: list[CheckFinding] = []
    for number, raw_line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(_strip_annotation(stripped))
        value = _parse_value(match.group(2)) if match else None
        if match is None or value is None:
            findings.append(
                CheckFinding(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        annotation = _parse_annotation(stripped)
        var_type, optional = ("str", False) if annotation is None else annotation
        if annotation is not None and var_type not in ANNOTATION_TYPES:
            findings.append(
                CheckFinding(
                    BAD_ANNOTATION,
                    name,
                    number,
                    f"{name} annotation on line {number} is not one of {', '.join(ANNOTATION_TYPES)}",
                )
            )
            var_type, optional = "str", False
        if name in entries:
            findings.append(
                CheckFinding(
                    DUPLICATE_KEY,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {entries[name].line} wins",
                )
            )
            continue
        entries[name] = TemplateEntry(name, value, number, var_type, optional)
    return entries, findings


def _strip_annotation(stripped: str) -> str:
    """Remove a trailing ``# type:`` comment so the assignment can be matched."""
    match = _ANNOTATION_RE.search(stripped)
    if match is None:
        return stripped
    return stripped[: match.start()].rstrip()


def _matches_type(value: str, var_type: str) -> bool:
    """Return ``True`` when a non-empty ``value`` fits the annotated type."""
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOL_WORDS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _candidate_value(value: object, name: str) -> str:
    """Return a candidate value as text; booleans become ``true``/``false``."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"value of {name} must be a string, number or boolean, got {type(value).__name__}")


def check_env_contract(envExampleText: str, candidate: Mapping[str, object]) -> CheckReport:
    """Check the runtime ``candidate`` mapping against ``.env.example`` text.

    Missing required keys, extra undocumented keys and type mismatches are
    reported.  Sensitive values are masked in every finding message.  An empty
    candidate value counts as set for presence but is not type checked.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    entries, findings = parse_env_example(envExampleText)
    for key in candidate:
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
    checked = 0
    for entry in entries.values():
        if entry.name not in candidate:
            if entry.required:
                findings.append(
                    CheckFinding(
                        MISSING_REQUIRED,
                        entry.name,
                        entry.line,
                        f"{entry.name} is required by .env.example but missing from the environment",
                    )
                )
            continue
        checked += 1
        text = _candidate_value(candidate[entry.name], entry.name)
        if text and not _matches_type(text, entry.type):
            # Never echo the offending value; name only the expected type.
            findings.append(
                CheckFinding(
                    TYPE_MISMATCH,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.type}",
                )
            )
    for name in candidate:
        if name not in entries:
            findings.append(
                CheckFinding(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"{name} is set in the environment but not documented in .env.example",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable, finding.line))
    return CheckReport(tuple(findings), documented=len(entries), checked=checked)


def _read_example(path: str | PathLike[str]) -> str:
    """Read a ``.env.example`` file as UTF-8 text.

    A non-path argument raises :class:`TypeError`; a missing or unreadable
    file raises the :class:`OSError` from the filesystem.
    """
    if not isinstance(path, (str, PathLike)):
        raise TypeError(f"path must be a str or path-like, got {type(path).__name__}")
    return Path(path).read_text(encoding="utf-8")


def parse_env_example_file(path: str | PathLike[str]) -> tuple[dict[str, TemplateEntry], list[CheckFinding]]:
    """Parse the ``.env.example`` file at ``path``; see :func:`parse_env_example`."""
    return parse_env_example(_read_example(path))


def check_env_contract_file(path: str | PathLike[str], candidate: Mapping[str, object]) -> CheckReport:
    """Check ``candidate`` against the ``.env.example`` file at ``path``."""
    return check_env_contract(_read_example(path), candidate)
