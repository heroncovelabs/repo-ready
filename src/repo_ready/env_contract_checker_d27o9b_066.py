"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` template into :class:`EnvVarSpec` records.  A
template line may carry an inline type annotation, written as a trailing
comment ``# type: int|bool|url|secret``; an undeclared type raises
:class:`ValueError`.  :func:`check_env_contract` compares a candidate mapping
(the runtime environment) against those specs and returns a
:class:`ContractReport` with sorted :class:`ContractFinding` records.

Template syntax
---------------
Blank lines and lines starting with ``#`` are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at whitespace followed by ``#``.  Every
documented key is required.  A key listed twice raises :class:`ValueError`.

Checks
------
- ``missing_required``: a documented key is absent or empty in the candidate.
- ``type_mismatch``: a present value does not satisfy its annotated type.
  ``int`` takes an optionally signed integer, ``bool`` one of
  ``true/false/1/0/yes/no/on/off`` (case-insensitive), ``url`` a value with a
  scheme and a network location, ``secret`` any non-empty text.  Undannotated
  keys accept any text.
- ``extra_undocumented``: a candidate key the template does not document.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name contains
``PASS``, ``SECRET``, ``TOKEN``, ``KEY``, ``CREDENTIAL`` or ``PRIVATE``
(case-insensitive).  Sensitive values never appear in any diagnostic: they are
replaced by :data:`MASK` in messages, and :func:`render_report` only ever prints
messages.  Parse errors name the line number, never its content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
    "render_report",
]

#: Types accepted in ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown wherever a sensitive value would otherwise appear.
MASK = "********"

MISSING_REQUIRED = "missing_required"
TYPE_MISMATCH = "type_mismatch"
EXTRA_UNDOCUMENTED = "extra_undocumented"

#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_UNDOCUMENTED)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]*)\s*$")
_INT_RE = re.compile(r"[+-]?\d+")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(r"PASS|SECRET|TOKEN|KEY|CREDENTIAL|PRIVATE")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``type`` is ``None`` when unannotated."""

    name: str
    type: str | None
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings


def is_sensitive(name: str, var_type: str | None = None) -> bool:
    """Return ``True`` when a value of ``name`` (annotated ``var_type``) must be masked."""
    return var_type == "secret" or _SENSITIVE_RE.search(name.upper()) is not None


def _split_value(raw: str) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``.

    Raises :class:`ValueError` for an unterminated quote or text after a
    closing quote that is not a comment.
    """
    raw = raw.strip()
    if raw.startswith("#"):
        return "", raw
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError("unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError("unexpected text after quoted value")
        return raw[1:end], rest
    match = _INLINE_COMMENT_RE.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Return the documented variables of ``text`` in order of appearance.

    Raises :class:`TypeError` for non-text input and :class:`ValueError` for a
    malformed line, an unknown ``# type:`` annotation or a duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        try:
            _, comment = _split_value(match.group(2))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from None
        var_type: str | None = None
        annotation = _ANNOTATION_RE.search(comment)
        if annotation is not None:
            var_type = annotation.group(1)
            if var_type not in TYPES:
                raise ValueError(f"line {number} has unknown type annotation {var_type!r}")
        if name in seen:
            raise ValueError(f"line {number} defines {name} again")
        seen.add(name)
        specs.append(EnvVarSpec(name, var_type, number))
    return tuple(specs)


def masked_value(name: str, value: str, var_type: str | None = None) -> str:
    """Return ``value``, or :data:`MASK` when the variable is sensitive."""
    return MASK if is_sensitive(name, var_type) else value


def _type_ok(value: str, var_type: str | None) -> bool:
    if var_type is None or var_type == "secret":
        return True
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` (runtime environment) with the ``.env.example`` text.

    Findings are sorted by kind (see :data:`KINDS`), then key.  Raises
    :class:`TypeError` when ``candidate`` is not a mapping of text to text.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    specs = parse_env_example(example_text)
    documented = {spec.name for spec in specs}
    findings: list[ContractFinding] = []
    for spec in specs:
        value = candidate.get(spec.name, "")
        if value == "":
            findings.append(
                ContractFinding(
                    MISSING_REQUIRED, spec.name, f"{spec.name} is required but missing or empty"
                )
            )
        elif not _type_ok(value, spec.type):
            shown = masked_value(spec.name, value, spec.type)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    spec.name,
                    f"{spec.name}={shown} is not a valid {spec.type}",
                )
            )
    for key in sorted(candidate):
        if key not in documented:
            shown = masked_value(key, candidate[key])
            findings.append(
                ContractFinding(
                    EXTRA_UNDOCUMENTED,
                    key,
                    f"{key}={shown} is set but not documented in .env.example",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Return one line per finding, or ``"ok"`` when there are none."""
    if report.ok:
        return "ok"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in report.findings)
