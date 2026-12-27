"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads the text of a
``.env.example`` file into :class:`EnvEntry` records.  :func:`check_contract`
compares those entries with a candidate mapping (the runtime environment) and
returns a :class:`ContractReport`.  :func:`format_report` renders the report as
text.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- ``KEY=VALUE`` lines may be prefixed with ``export``.
- Values may be single or double quoted.  An unquoted value ends at an inline
  `` #`` comment.
- An inline comment of the form ``# type: int|bool|url|secret`` declares the
  type of the variable.  Variables without an annotation are untyped strings.
- Keys must be shell identifiers.  A key may be declared only once.

Sensitivity
-----------
A variable is sensitive when it is annotated ``# type: secret`` or when its
name has a sensitive segment (``TOKEN``, ``SECRET``, ``PASSWORD``, ``KEY`` and
similar, split on ``_``).  The annotation and the name are independent: a
sensitive name can carry any type, so ``TOKEN_TTL=60 # type: int`` is checked as
an int and only its value is masked.

Diagnostics
-----------
Every finding is built from the variable name and a masked value.  Values of
sensitive variables are replaced by :data:`MASK`, and no finding contains the
template default.  Findings are sorted by kind in :data:`KINDS` order, then by
variable name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlsplit

__all__ = [
    "EnvEntry",
    "EnvExampleError",
    "ContractFinding",
    "ContractReport",
    "MASK",
    "TYPES",
    "KINDS",
    "SENSITIVE_SEGMENTS",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "check_contract",
    "format_report",
]

MASK = "********"
TYPES = ("int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type_mismatch")
SENSITIVE_SEGMENTS = frozenset(
    {
        "SECRET",
        "SECRETS",
        "PASSWORD",
        "PASSWORDS",
        "PASSWD",
        "PASS",
        "PWD",
        "TOKEN",
        "TOKENS",
        "KEY",
        "KEYS",
        "PRIVATE",
        "CREDENTIAL",
        "CREDENTIALS",
        "AUTH",
        "APIKEY",
    }
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_COMMENT_RE = re.compile(r"^type:\s*(\S+)\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template.

    The message names the line number and the problem but never the line text,
    so secrets pasted into a template are not echoed.
    """


@dataclass(frozen=True)
class EnvEntry:
    """One declared variable from a ``.env.example`` template."""

    name: str
    value: str
    type: Optional[str]
    line: int
    sensitive: bool


@dataclass(frozen=True)
class ContractFinding:
    """One mismatch between the template and the candidate environment."""

    kind: str
    variable: str
    message: str
    shown: str = ""


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_contract`."""

    findings: tuple = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when any ``_``-separated segment of ``name`` is sensitive."""
    return any(part in SENSITIVE_SEGMENTS for part in name.upper().split("_"))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` unchanged, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else value


def _parse_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, inline comment text)."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end < 0:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        value = rest[1:end]
        tail = rest[end + 1 :].strip()
        if not tail:
            return value, ""
        if not tail.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> list[EnvEntry]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises :class:`EnvExampleError` for malformed lines, unknown type
    annotations and duplicate keys.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        body = stripped[len("export ") :].lstrip() if stripped.startswith("export ") else stripped
        if "=" not in body:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        key, rest = body.split("=", 1)
        key = key.strip()
        if not _IDENT_RE.match(key):
            raise EnvExampleError(f"line {lineno}: invalid variable name")
        if key in seen:
            raise EnvExampleError(f"line {lineno}: duplicate variable {key}")
        seen.add(key)
        value, comment = _parse_value(rest, lineno)
        var_type: Optional[str] = None
        comment_match = _TYPE_COMMENT_RE.match(comment.strip())
        if comment_match:
            var_type = comment_match.group(1).lower()
            if var_type not in TYPES:
                raise EnvExampleError(f"line {lineno}: unknown type annotation")
        sensitive = var_type == "secret" or is_sensitive_name(key)
        entries.append(EnvEntry(key, value, var_type, lineno, sensitive))
    return entries


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return an error description when ``value`` does not match ``var_type``."""
    if var_type == "int":
        return None if _INT_RE.match(value) else "expected an integer"
    if var_type == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected a boolean"
    if var_type == "url":
        parts = urlsplit(value)
        return None if parts.scheme and parts.netloc else "expected a URL"
    if var_type == "secret":
        return None if value else "expected a non-empty secret"
    return None


def check_contract(entries, candidate: Mapping) -> ContractReport:
    """Compare template ``entries`` with the ``candidate`` environment mapping.

    Every template variable is required.  Candidate keys missing from the
    template are reported as undocumented.  Candidate values must be strings
    and must match the declared type.  Returned findings never contain a raw
    value of a sensitive variable.
    """
    findings: list[ContractFinding] = []
    declared = {entry.name: entry for entry in entries}

    for name in declared:
        if name not in candidate:
            findings.append(
                ContractFinding("missing", name, f"{name}: required variable is not set")
            )

    for name in candidate:
        if name not in declared:
            findings.append(
                ContractFinding("extra", name, f"{name}: variable is not documented in .env.example")
            )

    for name, entry in declared.items():
        if name not in candidate:
            continue
        raw = candidate[name]
        shown = mask_value(str(raw), entry.sensitive)
        if not isinstance(raw, str):
            problem = "expected a string value"
        elif entry.type is None:
            continue
        else:
            problem = _type_error(entry.type, raw)
        if problem is not None:
            findings.append(
                ContractFinding(
                    "type_mismatch",
                    name,
                    f"{name}: {problem} (type {entry.type}), got {shown!r}",
                    shown,
                )
            )

    findings.sort(key=lambda f: (KINDS.index(f.kind), f.variable))
    return ContractReport(tuple(findings))


def format_report(report: ContractReport) -> str:
    """Render ``report`` as text, one finding per line, or ``OK``."""
    if report.ok:
        return "OK: environment matches .env.example"
    lines = [f"{len(report.findings)} problem(s) found:"]
    lines.extend(f"[{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
