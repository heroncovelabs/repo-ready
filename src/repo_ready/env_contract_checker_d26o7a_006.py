"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, reads the inline type annotations written as
``# type: int|bool|url|secret`` and validates a candidate mapping (the runtime
environment) against the template:

- a required key that is missing from the candidate is an error;
- a key in the candidate that the template does not document is an error
  ("extra undocumented key");
- a value that does not match the declared type is an error.

Secret safety
-------------
A key annotated ``# type: secret`` or whose name looks sensitive (contains
``SECRET``, ``PASSWORD``, ``PASSWD``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY``
or ``CREDENTIAL``) is secret.  Its value is never copied into any diagnostic:
findings, messages and :meth:`EnvContractReport.to_dict` show ``"***"`` instead.
Messages never quote candidate values for any key.

Determinism
-----------
Findings are sorted by kind in :data:`KINDS` order, then variable and line,
so the same inputs always produce the same report.
"""

from __future__ import annotations

import re
import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPE_ANNOTATIONS",
    "ContractFinding",
    "ContractReport",
    "TemplateEntry",
    "check_env_contract",
    "check_env_contract_file",
    "is_sensitive_name",
    "read_env_example",
    "mask_value",
    "parse_env_example",
]

#: Text shown in place of any secret or sensitive value.
MASK = "***"

#: Accepted inline annotations, mapped to the internal type names.
TYPE_ANNOTATIONS: dict[str, str] = {
    "int": "int",
    "bool": "bool",
    "url": "url",
    "secret": "secret",
}

MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
KINDS: tuple[str, ...] = (MISSING_REQUIRED, EXTRA_UNDOCUMENTED, TYPE_MISMATCH, MALFORMED_LINE)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_SENSITIVE_WORDS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "PRIVATE_KEY", "CREDENTIAL")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)\s*$")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like it holds a credential."""
    upper = name.upper()
    return any(word in upper for word in _SENSITIVE_WORDS)


def mask_value(value: str | None) -> str:
    """Return the mask for a value that must never be shown raw."""
    return MASK if value is not None else ""


@dataclass(frozen=True)
class TemplateEntry:
    """One documented ``KEY=VALUE`` line of an ``.env.example``.

    ``annotation`` is the normalised inline type (``int``, ``bool``, ``url``,
    ``secret``) or ``None``.  ``secret`` is ``True`` for secret annotations and
    sensitive names.
    """

    name: str
    value: str
    line: int
    annotation: str | None
    secret: bool


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.  ``value`` is masked for secret keys."""

    kind: str
    variable: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]
    documented: int
    checked: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def to_dict(self) -> dict[str, object]:
        """Return a plain-data view; secret values are already masked."""
        return {
            "ok": self.ok,
            "documented": self.documented,
            "checked": self.checked,
            "findings": [
                {
                    "kind": finding.kind,
                    "variable": finding.variable,
                    "line": finding.line,
                    "message": finding.message,
                    "value": finding.value,
                }
                for finding in self.findings
            ],
        }


def _parse_value(raw: str) -> str | None:
    """Return the unquoted value, or ``None`` when a quote is unterminated."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end]
    return re.split(r"\s#", raw, maxsplit=1)[0].strip()


def _annotation(raw: str) -> str | None:
    """Return the normalised inline annotation of a value line, if any.

    An unknown annotation word is returned as-is so the caller can reject it.
    """
    match = _ANNOTATION_RE.search(raw)
    if match is None:
        return None
    word = match.group(1).lower()
    return TYPE_ANNOTATIONS.get(word, word)


def _is_secret(name: str, annotation: str | None) -> bool:
    # Secret-annotated keys are masked even when their name looks harmless;
    # sensitive names are masked even when unannotated.
    return annotation == "secret" or is_sensitive_name(name)


def parse_env_example(text: str) -> tuple[dict[str, TemplateEntry], tuple[ContractFinding, ...]]:
    """Parse ``.env.example`` text.

    Returns the documented entries keyed by name (first definition wins) and
    the malformed-line findings.  Blank lines and ``#`` comments are skipped.
    An inline ``# type: ...`` annotation must be one of :data:`TYPE_ANNOTATIONS`;
    any other annotation makes the line malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    findings: list[ContractFinding] = []
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        raw = match.group(2) if match else None
        value = _parse_value(raw) if raw is not None else None
        annotation = _annotation(raw) if raw is not None else None
        if match is None or value is None or (annotation is not None and annotation not in TYPE_ANNOTATIONS.values()):
            # A malformed line may hold a pasted secret, so its text is not echoed.
            findings.append(
                ContractFinding(MALFORMED_LINE, "", number, f"line {number} is not a valid KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        if name in entries:
            continue
        entries[name] = TemplateEntry(name, value, number, annotation, _is_secret(name, annotation))
    return entries, tuple(findings)


def _matches(value: str, annotation: str | None) -> bool:
    if annotation == "int":
        return bool(_INT_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOL_VALUES
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(env_example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Validate a runtime ``candidate`` mapping against ``.env.example`` text.

    Every documented key is required.  Reported problems:

    - ``missing_required``: a documented key is absent from ``candidate``;
    - ``extra_undocumented``: a candidate key is not documented;
    - ``type_mismatch``: a non-empty candidate value fails its ``# type:``
      annotation (``int``, ``bool``, ``url``); ``secret`` has no value check;
    - ``malformed_line``: a template line that is not a valid assignment.

    Secret and sensitive-named values are masked everywhere.  Empty candidate
    values are not type-checked.  Raises :class:`TypeError` for a non-string
    template or a candidate that is not a mapping of string to string.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries, findings = parse_env_example(env_example_text)
    found: list[ContractFinding] = list(findings)
    checked = 0
    for name, entry in entries.items():
        if name not in candidate:
            found.append(
                ContractFinding(MISSING_REQUIRED, name, entry.line, f"{name} is required but not set")
            )
            continue
        checked += 1
        value = candidate[name]
        if not value or entry.annotation in (None, "secret"):
            continue
        if not _matches(value, entry.annotation):
            shown = mask_value(value) if entry.secret else value
            found.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    name,
                    entry.line,
                    f"{name} is not a valid {entry.annotation}",
                    shown,
                )
            )
    for name in candidate:
        if name not in entries:
            # Undocumented values are never shown, since they may be secrets.
            found.append(
                ContractFinding(EXTRA_UNDOCUMENTED, name, 0, f"{name} is set but not documented in .env.example")
            )
    found.sort(key=lambda item: (_KIND_ORDER[item.kind], item.variable, item.line))
    return ContractReport(tuple(found), len(entries), checked)


def read_env_example(path: str | os.PathLike[str]) -> str:
    """Return the UTF-8 text of the ``.env.example`` file at ``path``.

    Raises :class:`TypeError` when ``path`` is not a string or path-like,
    :class:`ValueError` when it is empty, and :class:`FileNotFoundError` or
    :class:`IsADirectoryError` (from the OS) when it cannot be read as a file.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    if os.fspath(path) == "":
        raise ValueError("path must not be empty")
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def check_env_contract_file(path: str | os.PathLike[str], candidate: Mapping[str, str]) -> ContractReport:
    """Read the ``.env.example`` file at ``path`` and validate ``candidate``.

    Same result and errors as :func:`check_env_contract`, with the template
    read from disk by :func:`read_env_example`.
    """
    return check_env_contract(read_env_example(path), candidate)
