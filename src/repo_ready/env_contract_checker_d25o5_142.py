"""Check a runtime environment against the contract declared in ``.env.example``.

Pure standard library and deterministic: the same template and mapping always
produce the same :class:`ContractReport`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted; an
unquoted value ends at a `` #`` inline comment.  An inline annotation of the form
``# type: int|bool|url|secret`` declares the type of the variable; without one the
type is ``str``.  Every documented key is required.  The first definition of a key
wins; later ones produce a ``duplicate_key`` finding.

Checks
------
- ``malformed_line``: a non-comment line that is not a valid assignment, or a
  quoted value that is not terminated.
- ``invalid_annotation``: an unknown ``type:`` annotation.
- ``duplicate_key``: a key defined more than once.
- ``missing_required``: a documented key that is unset or empty at runtime.
- ``type_mismatch``: a runtime value that does not satisfy the declared type.
- ``extra_undocumented``: a runtime key that the template does not document.

Masking
-------
A variable is *sensitive* when its type is ``secret`` or its name contains one
of the words in :data:`SENSITIVE_WORDS`.  Values of sensitive variables are never
included in any diagnostic; they are shown as :data:`MASK`.  Other values are
shown with ``repr``.  Malformed lines are reported by line number only.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "MASK",
    "SENSITIVE_WORDS",
    "ContractFinding",
    "ContractReport",
    "TemplateEntry",
    "check_env_contract",
    "check_env_example_file",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "render_report",
]

#: Types accepted in ``# type:`` annotations.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Type used when a key has no annotation.
DEFAULT_TYPE = "str"
#: Text shown in place of a sensitive value.
MASK = "********"
#: Words that mark a variable name as sensitive (matched case-insensitively).
SENSITIVE_WORDS: tuple[str, ...] = ("PASSWORD", "PASSWD", "SECRET", "TOKEN", "KEY", "CREDENTIAL", "AUTH")

MALFORMED_LINE = "malformed_line"
INVALID_ANNOTATION = "invalid_annotation"
DUPLICATE_KEY = "duplicate_key"
MISSING_REQUIRED = "missing_required"
TYPE_MISMATCH = "type_mismatch"
EXTRA_UNDOCUMENTED = "extra_undocumented"
KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    INVALID_ANNOTATION,
    DUPLICATE_KEY,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EXTRA_UNDOCUMENTED,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

ERROR = "error"
WARNING = "warning"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"type:\s*(\S*)\s*")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class TemplateEntry:
    """One documented variable from ``.env.example``."""

    name: str
    value: str
    line: int
    var_type: str

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive(self.name, self.var_type)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; ``message`` never contains a masked raw value."""

    kind: str
    severity: str
    name: str
    line: int
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]
    documented: int

    @property
    def errors(self) -> int:
        """Number of error-severity findings."""
        return sum(1 for finding in self.findings if finding.severity == ERROR)

    @property
    def warnings(self) -> int:
        """Number of warning-severity findings."""
        return len(self.findings) - self.errors

    @property
    def ok(self) -> bool:
        """Return ``True`` when there is no error-severity finding."""
        return self.errors == 0


def is_sensitive(name: str, var_type: str = DEFAULT_TYPE) -> bool:
    """Return ``True`` for ``secret`` typed variables or names containing a sensitive word."""
    if var_type == "secret":
        return True
    upper = name.upper()
    return any(word in upper for word in SENSITIVE_WORDS)


def mask_value(name: str, value: str, var_type: str = DEFAULT_TYPE) -> str:
    """Return a display form of ``value``: :data:`MASK` if sensitive, else its ``repr``."""
    if is_sensitive(name, var_type):
        return MASK
    return repr(value)


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the right-hand side into ``(value, comment)``; ``None`` if a quote is unterminated."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest[1:]
    parts = re.split(r"\s#", raw, maxsplit=1)
    value = parts[0].strip()
    comment = parts[1] if len(parts) == 2 else ""
    return value, comment


def _annotation_type(comment: str) -> str | None:
    """Return the annotated type, ``DEFAULT_TYPE`` when there is none, or ``""`` when invalid."""
    match = _ANNOTATION_RE.fullmatch(comment.strip())
    if match is None:
        return DEFAULT_TYPE
    word = match.group(1)
    if word in ANNOTATION_TYPES:
        return word
    return ""


def parse_env_example(text: str) -> tuple[tuple[TemplateEntry, ...], tuple[ContractFinding, ...]]:
    """Parse ``.env.example`` text into documented entries and template findings."""
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    findings: list[ContractFinding] = []
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parsed = _split_value(match.group(2)) if match else None
        if match is None or parsed is None:
            findings.append(
                ContractFinding(MALFORMED_LINE, ERROR, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        value, comment = parsed
        var_type = _annotation_type(comment)
        if name in entries:
            findings.append(
                ContractFinding(
                    DUPLICATE_KEY,
                    WARNING,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {entries[name].line} wins",
                )
            )
            continue
        if var_type == "":
            findings.append(
                ContractFinding(
                    INVALID_ANNOTATION,
                    ERROR,
                    name,
                    number,
                    f"{name} has an unknown type annotation; expected one of {', '.join(ANNOTATION_TYPES)}",
                )
            )
            var_type = DEFAULT_TYPE
        entries[name] = TemplateEntry(name, value, number, var_type)
    return tuple(entries.values()), tuple(findings)


def _type_ok(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_runtime(
    entries: tuple[TemplateEntry, ...],
    environ: Mapping[str, str],
) -> list[ContractFinding]:
    findings: list[ContractFinding] = []
    for entry in entries:
        value = environ.get(entry.name)
        if not value:
            findings.append(
                ContractFinding(
                    MISSING_REQUIRED,
                    ERROR,
                    entry.name,
                    entry.line,
                    f"{entry.name} is documented in .env.example but unset or empty",
                )
            )
            continue
        if not _type_ok(value, entry.var_type):
            shown = mask_value(entry.name, value, entry.var_type)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    ERROR,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.var_type} (value {shown})",
                )
            )
    return findings


def check_env_contract(envExampleText: str, environ: Mapping[str, str]) -> ContractReport:
    """Check the runtime ``environ`` mapping against the ``.env.example`` text.

    Every documented key is required.  Missing or empty keys and values that do
    not satisfy the annotated type are errors; runtime keys that the template
    does not document are warnings.  Sensitive values never appear in messages.
    """
    if not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping, got {type(environ).__name__}")
    for key, value in environ.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environ keys and values must be strings")
    entries, template_findings = parse_env_example(envExampleText)
    documented = {entry.name for entry in entries}
    findings = list(template_findings)
    findings.extend(_check_runtime(entries, environ))
    for key in environ:
        if key not in documented:
            findings.append(
                ContractFinding(
                    EXTRA_UNDOCUMENTED,
                    WARNING,
                    key,
                    0,
                    f"{key} is set at runtime but not documented in .env.example",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.name, finding.line))
    return ContractReport(tuple(findings), len(entries))


def check_env_example_file(path: str | os.PathLike[str], environ: Mapping[str, str]) -> ContractReport:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and check ``environ`` against it.

    A missing or unreadable file raises :class:`OSError`; a path of the wrong type
    raises :class:`TypeError`.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    return check_env_contract(text, environ)


def render_report(report: ContractReport) -> str:
    """Render ``report`` as deterministic text; sensitive values are never printed."""
    lines = [
        f"{finding.severity}: {finding.kind}: {finding.name or '-'} (line {finding.line}): {finding.message}"
        for finding in report.findings
    ]
    lines.append(
        f"{report.documented} documented, {report.errors} error(s), {report.warnings} warning(s)"
    )
    return "\n".join(lines) + "\n"
