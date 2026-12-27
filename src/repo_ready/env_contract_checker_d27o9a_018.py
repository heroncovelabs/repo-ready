"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text into
:class:`EnvEntry` records; :func:`check_env_contract` compares a candidate
mapping with those entries and returns an :class:`EnvContractResult`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at an inline `` #`` comment.  An inline comment of the
form ``# type: int|bool|url|secret`` annotates the variable.  Every variable in
the template is required.  A duplicate key or malformed line raises
:class:`ValueError` naming the line number only (never its contents).

Masking
-------
A value is secret when its variable is annotated ``secret`` or its name looks
sensitive (contains ``SECRET``, ``TOKEN``, ``PASSWORD``, ``PASSWD``, ``API_KEY``,
``APIKEY``, ``PRIVATE``, ``CREDENTIAL`` or ``AUTH``).  Secret values are shown
only as :data:`MASK` in diagnostics, and mismatch messages never include the
value of a secret variable.  :meth:`EnvContractResult.render` is the only text
output and uses the same rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional
from urllib.parse import urlsplit

TYPES = ("int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type")
MASK = "****"

_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|PRIVATE|CREDENTIAL|AUTH", re.IGNORECASE
)
_ANNOTATION = re.compile(r"#\s*type:\s*(int|bool|url|secret)\b")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=VALUE`` line of a ``.env.example`` template."""

    name: str
    value: str
    line: int
    annotation: Optional[str] = None

    @property
    def secret(self) -> bool:
        return self.annotation == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A single contract violation.  ``message`` never contains a raw secret."""

    kind: str
    variable: str
    message: str


@dataclass
class EnvContractResult:
    """Outcome of :func:`check_env_contract`."""

    findings: list = field(default_factory=list)
    secrets: frozenset = frozenset()
    values: Mapping[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.findings

    def masked(self, name: str) -> str:
        """Return the candidate value for ``name``, masked when secret."""
        value = self.values.get(name, "")
        if name in self.secrets or is_sensitive_name(name):
            return MASK
        return value

    def render(self) -> str:
        """Human-readable report; raw secret values never appear."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        for finding in self.findings:
            lines.append(f"[{finding.kind}] {finding.message}")
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    return _SENSITIVE_NAME.search(name) is not None


def _parse_value(raw: str, lineno: int) -> tuple:
    """Split the text after ``=`` into (value, annotation)."""
    rest = raw.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = rest[1:end]
        tail = rest[end + 1 :]
        if tail.strip() and not tail.lstrip().startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        comment = tail
    else:
        idx = rest.find(" #")
        if idx == -1 and rest.startswith("#"):
            idx = 0
        if idx == -1:
            value, comment = rest.strip(), ""
        else:
            value, comment = rest[:idx].strip(), rest[idx:]
    match = _ANNOTATION.search(comment)
    return value, (match.group(1) if match else None)


def parse_env_example(text: str) -> list:
    """Parse ``.env.example`` text into a list of :class:`EnvEntry`.

    Raises :class:`ValueError` for a malformed line, an unterminated quote or
    a duplicate key.  Error messages cite line numbers, not line contents.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    entries = []
    seen = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        name, sep, rest = stripped.partition("=")
        name = name.strip()
        if not sep or not _NAME.fullmatch(name):
            raise ValueError(f"line {lineno}: malformed entry")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key")
        seen.add(name)
        value, annotation = _parse_value(rest, lineno)
        entries.append(EnvEntry(name, value, lineno, annotation))
    return entries


def _type_error(value: str, annotation: str) -> Optional[str]:
    """Return a reason the value fails ``annotation``, or None if it passes."""
    if annotation == "int":
        return None if _INT.fullmatch(value) else "expected int"
    if annotation == "bool":
        return None if value.lower() in _BOOL_WORDS else "expected bool"
    if annotation == "url":
        parts = urlsplit(value)
        return None if parts.scheme and parts.netloc else "expected url"
    if annotation == "secret":
        return None if value.strip() else "expected a non-empty secret"
    return None


def check_env_contract(
    entries: list, candidate: Mapping[str, str]
) -> EnvContractResult:
    """Compare ``candidate`` with the template ``entries``.

    Reports missing required keys, extra undocumented keys and values that
    fail their ``# type:`` annotation.  Findings are ordered by :data:`KINDS`,
    then variable name.  Messages mask secret values.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")

    declared = {entry.name: entry for entry in entries}
    secrets = frozenset(name for name, e in declared.items() if e.secret)
    findings = []

    for name in sorted(declared):
        entry = declared[name]
        if name not in candidate:
            findings.append(
                EnvContractFinding("missing", name, f"{name}: required variable is not set")
            )
            continue
        if entry.annotation is None:
            continue
        value = candidate[name]
        reason = _type_error(value, entry.annotation)
        if reason is not None:
            shown = MASK if entry.secret else repr(value)
            findings.append(
                EnvContractFinding(
                    "type", name, f"{name}: {reason} (value {shown})"
                )
            )

    for name in sorted(candidate):
        if name not in declared:
            findings.append(
                EnvContractFinding(
                    "extra", name, f"{name}: variable is not documented in .env.example"
                )
            )

    order = {kind: i for i, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable))
    return EnvContractResult(
        findings=findings,
        secrets=secrets,
        values=dict(candidate),
    )
