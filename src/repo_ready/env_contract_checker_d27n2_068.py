"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` template, then compares a candidate environment mapping (the
runtime values) against it and returns an :class:`EnvContractResult`.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- Assignments read ``KEY=VALUE`` (an optional ``export`` prefix is allowed).
- Values may be single or double quoted.  An unquoted value ends at an inline
  `` #`` comment.
- A key is *required* unless its value is empty.  An empty value documents an
  optional variable.
- An inline type annotation ``# type: T`` after the value declares the type of
  the variable, where ``T`` is one of :data:`TYPES`.  Without an annotation the
  type is ``str``.  A ``secret`` annotation marks the value as secret.  Unknown
  annotations raise :class:`EnvExampleError`.
- The first definition of a key wins; later duplicates are ignored.

Checks
------
For every template key the candidate is validated:

- a required key missing from the candidate yields a ``missing`` finding
  (severity ``error``);
- a candidate value that does not match the declared type yields a
  ``type_mismatch`` finding (severity ``error``);
- a candidate key not documented in the template yields an ``extra`` finding
  (severity ``warning``).

Masking
-------
A variable is *sensitive* when its template annotation is ``secret`` or its
name contains one of :data:`SENSITIVE_MARKERS` (case-insensitive).  Raw values
of sensitive variables are never placed in any finding, message or
:meth:`EnvContractResult.to_dict` output; they are replaced by
:data:`MASK`.  Non-sensitive values are never quoted in messages either: only
the expected type is named.

Results are deterministic: findings are sorted by kind (in :data:`KINDS`
order), then variable name, then line.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "SENSITIVE_MARKERS",
    "TYPES",
    "EnvContractError",
    "EnvContractFinding",
    "EnvContractResult",
    "EnvExampleEntry",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Declared value types accepted in ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
TYPE_MISMATCH = "type_mismatch"
EXTRA = "extra"
KINDS: tuple[str, ...] = (MISSING, TYPE_MISMATCH, EXTRA)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

ERROR = "error"
WARNING = "warning"

#: Replacement text for any sensitive value.
MASK = "********"

#: Substrings (lower case) that make a variable name sensitive.
SENSITIVE_MARKERS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "private",
    "credential",
    "api_key",
    "apikey",
)

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z_]+)\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


class EnvContractError(ValueError):
    """Raised for malformed templates, annotations or candidate mappings."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable from a ``.env.example`` template."""

    name: str
    type: str
    required: bool
    value: str
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive_name(self.name) or self.type == "secret"


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.  Never contains a raw sensitive value."""

    kind: str
    severity: str
    variable: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractResult:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]
    documented: int
    checked: int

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
        """``True`` when there are no error findings."""
        return self.errors == 0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable summary with masked values only."""
        return {
            "ok": self.ok,
            "documented": self.documented,
            "errors": self.errors,
            "warnings": self.warnings,
            "findings": [
                {
                    "kind": finding.kind,
                    "severity": finding.severity,
                    "variable": finding.variable,
                    "line": finding.line,
                    "message": finding.message,
                    "value": finding.value,
                }
                for finding in self.findings
            ],
        }


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` contains a sensitive marker."""
    lowered = name.lower()
    return any(marker in lowered for marker in SENSITIVE_MARKERS)


def mask_value(name: str, value: str, sensitive: bool) -> str:
    """Return ``value`` unchanged, or :data:`MASK` when it must be hidden."""
    if sensitive or is_sensitive_name(name):
        return MASK
    return value


def _split_annotation(raw: str) -> tuple[str, str | None]:
    """Split a raw value into (value_text, annotation_or_None)."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        end = stripped.find(stripped[0], 1)
        if end == -1:
            raise EnvContractError("unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError("unexpected text after quoted value")
        comment = rest
    else:
        parts = re.split(r"\s#", stripped, maxsplit=1)
        value = parts[0].strip()
        comment = ("# " + parts[1]) if len(parts) == 2 else ""
    annotation = _ANNOTATION_RE.search(comment) if comment else None
    if annotation is None:
        return value, None
    return value, annotation.group(1).lower()


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in template order.

    Raises :class:`EnvContractError` for malformed assignments, unterminated
    quotes, unknown type annotations and invalid input types.
    """
    if not isinstance(text, str):
        raise EnvContractError(
            f"template must be a string, got {type(text).__name__}"
        )
    entries: list[EnvExampleEntry] = []
    seen: set[str] = set()
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvContractError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        try:
            value, annotation = _split_annotation(match.group(2))
        except EnvContractError as exc:
            raise EnvContractError(f"line {number}: {exc}") from None
        if annotation is not None and annotation not in TYPES:
            raise EnvContractError(
                f"line {number}: unknown type annotation {annotation!r}"
            )
        if name in seen:
            continue
        seen.add(name)
        var_type = annotation or "str"
        entries.append(
            EnvExampleEntry(
                name=name,
                type=var_type,
                required=value != "",
                value=value,
                line=number,
            )
        )
    return tuple(entries)


def load_env_example(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` and parse it.

    Raises :class:`EnvContractError` when the file cannot be read as UTF-8 text
    or its contents are malformed.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise EnvContractError(f"cannot read template file: {path}") from exc
    return parse_env_example(text)


def _valid_for_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOL_WORDS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_mapping_names(candidate: Mapping[str, str]) -> None:
    for name, value in candidate.items():
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise EnvContractError(f"invalid candidate variable name: {name!r}")
        if not isinstance(value, str):
            raise EnvContractError(
                f"candidate value of {name} must be a string, got {type(value).__name__}"
            )


def check_env_contract(
    env_example_text: str, candidate: Mapping[str, str]
) -> EnvContractResult:
    """Validate ``candidate`` against the ``.env.example`` template text.

    ``candidate`` maps variable names to string values.  Raises
    :class:`EnvContractError` when the template or the candidate is malformed.
    """
    if not isinstance(candidate, Mapping):
        raise EnvContractError(
            f"candidate must be a mapping, got {type(candidate).__name__}"
        )
    _check_mapping_names(candidate)
    entries = parse_env_example(env_example_text)
    documented = {entry.name for entry in entries}
    findings: list[EnvContractFinding] = []

    for entry in entries:
        if entry.name not in candidate:
            if entry.required:
                findings.append(
                    EnvContractFinding(
                        MISSING,
                        ERROR,
                        entry.name,
                        entry.line,
                        f"{entry.name} is required by .env.example but not set",
                    )
                )
            continue
        raw = candidate[entry.name]
        if raw == "" and not entry.required:
            continue
        if not _valid_for_type(raw, entry.type):
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    ERROR,
                    entry.name,
                    entry.line,
                    f"{entry.name} is not a valid {entry.type}",
                    value=mask_value(entry.name, raw, entry.sensitive),
                )
            )

    for name in sorted(candidate):
        if name not in documented:
            findings.append(
                EnvContractFinding(
                    EXTRA,
                    WARNING,
                    name,
                    0,
                    f"{name} is set but not documented in .env.example",
                    value=mask_value(name, candidate[name], False),
                )
            )

    findings.sort(
        key=lambda f: (_KIND_ORDER[f.kind], f.variable, f.line)
    )
    return EnvContractResult(
        findings=tuple(findings),
        documented=len(entries),
        checked=len(candidate),
    )
