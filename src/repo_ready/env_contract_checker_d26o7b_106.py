"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads a ``.env.example``
template into :class:`EnvExampleEntry` records; :func:`check_env_contract`
compares a candidate mapping (for example ``os.environ``) against those
entries and returns a :class:`ContractReport`.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- ``KEY=VALUE`` lines may be prefixed with ``export``.
- Values may be single or double quoted (double quotes honour backslash
  escapes).  An unquoted value ends at a `` #`` inline comment.
- An inline comment of the form ``# type: int|bool|url|secret`` (also
  ``string``) annotates the variable's type.  Without an annotation the type
  is ``string``.
- The first definition of a key wins.
- A malformed line raises :class:`EnvExampleError` naming only the line number,
  never the line content, so pasted secrets are not echoed.

Contract rules
--------------
- Every template key is required unless its template value is empty, in which
  case it is optional.
- A candidate key that is not declared in the template is an extra,
  undocumented key (warning).
- A present value must satisfy its type: ``int`` (optionally signed decimal),
  ``bool`` (true/false/yes/no/on/off/1/0, case-insensitive), ``url``
  (``scheme://host...`` with an http, https, ftp, ws or wss scheme), ``secret``
  and ``string`` (any value).  An empty value fails ``int``, ``bool``, ``url``
  and ``secret``.

Masking
-------
A variable is *sensitive* when its type is ``secret`` or its name contains a
sensitive token (``SECRET``, ``PASSWORD``, ``PASSWD``, ``TOKEN``, ``API_KEY``,
``PRIVATE_KEY``, ``CREDENTIAL``, ``ACCESS_KEY``, ``AUTH``...).  Values of
sensitive variables are replaced by :data:`MASK` in every finding and in the
rendered report; their length is not revealed.  Template values are never
quoted in findings.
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
    "ContractFinding",
    "ContractReport",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

#: Declared types accepted in ``# type:`` annotations.
TYPES = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in the order they are sorted.
KINDS = ("missing_required", "type_mismatch", "extra_undocumented")

#: Replacement text for sensitive values.
MASK = "********"

_ASSIGN_RE = re.compile(r"(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=(.*)")
_TYPE_ANNOTATION_RE = re.compile(r"\btype:[ \t]*([A-Za-z]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0"})
_URL_SCHEMES = frozenset({"http", "https", "ftp", "ws", "wss"})
_SENSITIVE_TOKENS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "ACCESS_KEY",
    "AUTH",
)


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line or unknown annotation."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One variable declared by a ``.env.example`` template."""

    name: str
    value: str
    type: str
    required: bool
    sensitive: bool
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """A single contract violation.  ``value`` is already masked when needed."""

    kind: str
    severity: str
    variable: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when there are no error-severity findings."""
        return all(f.severity != "error" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when ``name`` looks like it holds a secret."""
    upper = name.upper()
    return any(token in upper for token in _SENSITIVE_TOKENS)


def mask_value(value: str | None) -> str:
    """Return the display form of a sensitive value: never its content or length."""
    if value is None:
        return "<unset>"
    return MASK if value else "<empty>"


def _parse_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, inline comment)."""
    stripped = rest.lstrip(" \t")
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        chars: list[str] = []
        i = 1
        while i < len(stripped):
            ch = stripped[i]
            if quote == '"' and ch == "\\" and i + 1 < len(stripped):
                nxt = stripped[i + 1]
                chars.append({"n": "\n", "t": "\t"}.get(nxt, nxt))
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        tail = stripped[i + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:] if tail else ""
    if stripped.startswith("#"):
        return "", stripped[1:]
    match = re.search(r"[ \t]#", stripped)
    if match:
        return stripped[: match.start()].strip(), stripped[match.end() :]
    return stripped.strip(), ""


def parse_env_example(text: str) -> dict[str, EnvExampleEntry]:
    """Parse ``.env.example`` text into a mapping of name to entry.

    Raises :class:`EnvExampleError` for malformed lines, unterminated quotes,
    or an unknown ``# type:`` annotation.
    """
    entries: dict[str, EnvExampleEntry] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(line)
        if match is None:
            raise EnvExampleError(f"line {lineno}: malformed assignment")
        name, rest = match.group(1), match.group(2)
        value, comment = _parse_value(rest, lineno)
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        var_type = "string"
        if annotation:
            declared = annotation.group(1).lower()
            if declared not in TYPES:
                raise EnvExampleError(
                    f"line {lineno}: unknown type annotation {declared!r}"
                )
            var_type = declared
        if name in entries:
            continue
        entries[name] = EnvExampleEntry(
            name=name,
            value=value,
            type=var_type,
            required=value != "",
            sensitive=var_type == "secret" or is_sensitive_name(name),
            line=lineno,
        )
    return entries


def _type_ok(var_type: str, value: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return parts.scheme.lower() in _URL_SCHEMES and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    template: Mapping[str, EnvExampleEntry] | str,
    candidate: Mapping[str, str],
) -> ContractReport:
    """Compare ``candidate`` against a template.

    ``template`` is either the text of a ``.env.example`` or the mapping
    returned by :func:`parse_env_example`.  Findings are sorted by
    :data:`KINDS` order, then variable name.
    """
    entries = parse_env_example(template) if isinstance(template, str) else dict(template)
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    findings: list[ContractFinding] = []
    for name in sorted(entries):
        entry = entries[name]
        if name not in candidate:
            if entry.required:
                findings.append(
                    ContractFinding(
                        "missing_required",
                        "error",
                        name,
                        f"{name}: required variable is not set",
                    )
                )
            continue
        value = candidate[name]
        if entry.sensitive:
            shown = mask_value(value)
        else:
            shown = repr(value)
        if not _type_ok(entry.type, value):
            findings.append(
                ContractFinding(
                    "type_mismatch",
                    "error",
                    name,
                    f"{name}: expected {entry.type}, got {shown}",
                )
            )
    for name in sorted(candidate):
        if name not in entries:
            findings.append(
                ContractFinding(
                    "extra_undocumented",
                    "warning",
                    name,
                    f"{name}: not documented in the template",
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.variable))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text, one finding per line, with a summary line."""
    lines = [f"[{f.severity}] {f.kind}: {f.message}" for f in report.findings]
    errors = sum(1 for f in report.findings if f.severity == "error")
    warnings = len(report.findings) - errors
    lines.append(f"{errors} error(s), {warnings} warning(s)")
    return "\n".join(lines)
