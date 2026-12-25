"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same :class:`ContractReport`.

Template format
---------------
Blank lines and ``#`` comment lines are skipped.  Every other line must read
``KEY=VALUE`` (optionally prefixed with ``export``).  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment may carry a type annotation ``# type: int|bool|url|secret``:

- ``int``: the value must be an integer;
- ``bool``: the value must be one of ``true/false/1/0/yes/no/on/off``;
- ``url``: the value must have a scheme and a host;
- ``secret``: any non-empty value; the value is masked in diagnostics;
- no annotation: any non-empty value (string).

Every documented key is required: the runtime mapping must provide it with a
non-empty value.  Keys whose name looks sensitive (``PASS``, ``SECRET``,
``TOKEN``, ``KEY``, ``CREDENTIAL``, ``PRIVATE``) are masked as well.

Diagnostics
-----------
Diagnostics never contain a raw value of a secret or sensitive variable: such
values are shown as :data:`MASK`.  Other type mismatches show the value so the
operator can fix it.

Malformed templates raise :class:`ValueError` (with the line number, never the
line content); a non-string template or a non-mapping candidate raises
:class:`TypeError`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "MASK",
    "MISSING_REQUIRED",
    "EXTRA_UNDOCUMENTED",
    "TYPE_MISMATCH",
    "ContractFinding",
    "ContractReport",
    "TemplateVariable",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Text shown in place of a secret or sensitive value.
MASK = "****"

#: Allowed inline type annotations.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"

_KEY_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_SENSITIVE_RE = re.compile(r"PASS|SECRET|TOKEN|KEY|CREDENTIAL|PRIVATE")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class TemplateVariable:
    """One documented variable from ``.env.example``."""

    name: str
    value: str
    annotation: str | None
    secret: bool
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.

    ``shown`` is the value as it may appear in output: :data:`MASK` for secret
    or sensitive variables, ``""`` when there is no value to show.
    """

    kind: str
    variable: str
    message: str
    shown: str = ""


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`; findings are sorted by kind, name."""

    missing_required: tuple[str, ...]
    extra_undocumented: tuple[str, ...]
    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings at all."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name suggests a secret value."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return ``value`` for display, or :data:`MASK` when it must stay hidden."""
    if secret or is_sensitive_name(name):
        return MASK
    return value


def _parse_comment(comment: str, name: str, line: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    annotation = match.group(1)
    if annotation not in ANNOTATION_TYPES:
        raise ValueError(f"line {line}: unknown type annotation for {name}")
    return annotation


def _split_value(raw: str, name: str, line: int) -> tuple[str, str]:
    """Return ``(value, trailing comment)`` for the text after ``=``."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {line}: unterminated quote in value of {name}")
        tail = raw[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value of {name}")
        return raw[1:end], tail
    match = _INLINE_COMMENT_RE.search(raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, TemplateVariable]:
    """Parse ``.env.example`` text into variables keyed by name.

    Raises :class:`ValueError` for malformed lines, unknown annotations and
    duplicate keys, and :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    variables: dict[str, TemplateVariable] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name, raw = match.group(1), match.group(2)
        if name in variables:
            raise ValueError(f"line {number}: duplicate key {name}")
        value, comment = _split_value(raw.lstrip(), name, number)
        annotation = _parse_comment(comment, name, number)
        secret = annotation == "secret" or is_sensitive_name(name)
        variables[name] = TemplateVariable(name, value, annotation, secret, number)
    return variables


def _type_ok(value: str, annotation: str | None) -> bool:
    if annotation == "int":
        return _INT_RE.fullmatch(value) is not None
    if annotation == "bool":
        return value.lower() in _BOOL_VALUES
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_candidate(candidate: Mapping[str, str]) -> None:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")


def check_env_contract(env_example: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a runtime ``candidate`` mapping with the ``.env.example`` text.

    - A documented variable whose candidate value is absent or empty is a
      ``missing_required`` finding.
    - A candidate key that is not documented is an ``extra_undocumented``
      finding (its value is never shown).
    - A non-empty candidate value that fails its annotated type is a
      ``type_mismatch`` finding; the value is shown unless masked.

    Raises :class:`ValueError` for a malformed template and :class:`TypeError`
    for a non-string template or a candidate that is not a string mapping.
    """
    template = parse_env_example(env_example)
    _check_candidate(candidate)
    findings: list[ContractFinding] = []
    missing: list[str] = []
    for name in sorted(template):
        variable = template[name]
        value = candidate.get(name, "")
        if value == "":
            missing.append(name)
            findings.append(
                ContractFinding(MISSING_REQUIRED, name, f"{name} is documented but missing from the environment")
            )
        elif not _type_ok(value, variable.annotation):
            shown = mask_value(name, value, variable.secret)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name} must be a valid {variable.annotation}; got {shown}",
                    shown,
                )
            )
    extra = sorted(name for name in candidate if name not in template)
    for name in extra:
        findings.append(
            ContractFinding(EXTRA_UNDOCUMENTED, name, f"{name} is set but not documented in .env.example")
        )
    kind_order = {MISSING_REQUIRED: 0, EXTRA_UNDOCUMENTED: 1, TYPE_MISMATCH: 2}
    findings.sort(key=lambda finding: (kind_order[finding.kind], finding.variable))
    return ContractReport(tuple(missing), tuple(extra), tuple(findings))


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, TemplateVariable]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`OSError` when the file cannot be read, plus the errors of
    :func:`parse_env_example`.
    """
    return parse_env_example(Path(path).read_text(encoding="utf-8"))
