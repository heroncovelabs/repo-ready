"""Check a runtime environment against the contract in a ``.env.example`` file.

Pure standard library.  :func:`parse_env_example` reads the template and returns
a mapping of :class:`EnvVar` records.  :func:`check_env_contract` compares a
candidate mapping (for example ``os.environ``) with that template and returns a
:class:`ContractReport`.

Template syntax
---------------
Blank lines and lines starting with ``#`` are skipped.  Other lines read
``KEY=VALUE`` (optionally prefixed with ``export``).  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment may carry a type annotation ``# type: int|bool|url|secret``; without one
the type is ``str``.

A variable whose template value is empty is *required*; a non-empty template
value is the documented default and the variable is optional.

Secrets
-------
A variable is secret when it is annotated ``# type: secret`` or its name
contains a sensitive word (PASSWORD, PASSWD, SECRET, TOKEN, API_KEY, APIKEY,
PRIVATE_KEY, CREDENTIAL).  Secret values are never shown: the ``shown`` field
of a finding holds :data:`MASK` for them, and messages never contain values.

Findings
--------
- ``missing_required`` (error): a required variable is absent or empty.
- ``type_mismatch`` (error): a set value does not match its declared type.
- ``extra_key`` (warning): a candidate key is not documented in the template.

Findings are sorted by kind in :data:`KINDS` order, then by variable name.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "ERROR",
    "KINDS",
    "MASK",
    "WARNING",
    "ContractFinding",
    "ContractReport",
    "EnvVar",
    "check_env_contract",
    "parse_env_example",
    "parse_env_example_file",
]

#: Text shown instead of any secret value.
MASK = "********"

MISSING_REQUIRED = "missing_required"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_KEY)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

ERROR = "error"
WARNING = "warning"

#: Annotated types accepted in ``# type:`` comments.
ANNOTATED_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_TRUE_FALSE = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ASSIGN_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*(int|bool|url|secret)\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SENSITIVE_RE = re.compile(r"PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_KEY|CREDENTIAL", re.IGNORECASE)


@dataclass(frozen=True)
class EnvVar:
    """One documented variable from the ``.env.example`` template."""

    name: str
    type: str
    required: bool
    secret: bool
    example: str
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.  ``shown`` is masked for secret variables."""

    kind: str
    severity: str
    name: str
    shown: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no finding is an error."""
        return all(finding.severity != ERROR for finding in self.findings)


def _split_value(raw: str) -> tuple[str, str]:
    """Return ``(value, comment)``; raise ``ValueError`` for a broken quote."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError("unterminated quote")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError("text after closing quote")
        return raw[1:end], rest[1:]
    match = _COMMENT_START_RE.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def _is_sensitive(name: str) -> bool:
    return _SENSITIVE_RE.search(name) is not None


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse a ``.env.example`` text into variables keyed by name.

    Raises ``TypeError`` for non-text input and ``ValueError`` (naming only the
    line number, never its content) for malformed lines or repeated keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    variables: dict[str, EnvVar] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        try:
            value, comment = _split_value(match.group(2))
        except ValueError as error:
            raise ValueError(f"line {number} has a malformed value: {error}") from None
        if name in variables:
            raise ValueError(f"line {number} defines {name} again")
        annotation = _ANNOTATION_RE.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        variables[name] = EnvVar(
            name=name,
            type=var_type,
            required=value == "",
            secret=var_type == "secret" or _is_sensitive(name),
            example=value,
            line=number,
        )
    return variables


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, EnvVar]:
    """Read the ``.env.example`` file at ``path`` and parse it.

    Raises ``TypeError`` for a path of the wrong type, ``OSError`` when the file
    cannot be read, and the errors of :func:`parse_env_example` for its content.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _TRUE_FALSE
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_candidate(candidate: object) -> Mapping[str, str]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate key must be a string, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {key} must be a string, got {type(value).__name__}")
    return candidate


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract in ``example_text``.

    Raises ``TypeError`` for a non-text template or a non-string candidate and
    ``ValueError`` for a malformed template (see :func:`parse_env_example`).
    """
    variables = parse_env_example(example_text)
    values = _check_candidate(candidate)
    findings: list[ContractFinding] = []
    for name, var in variables.items():
        value = values.get(name, "")
        if value == "":
            if var.required:
                findings.append(
                    ContractFinding(
                        MISSING_REQUIRED,
                        ERROR,
                        name,
                        "",
                        f"{name} is required but missing or empty (example line {var.line})",
                    )
                )
            continue
        if not _matches_type(value, var.type):
            shown = MASK if var.secret else value
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    ERROR,
                    name,
                    shown,
                    f"{name} must be a valid {var.type} (example line {var.line})",
                )
            )
    for name in values:
        if name not in variables:
            findings.append(
                ContractFinding(
                    EXTRA_KEY,
                    WARNING,
                    name,
                    "",
                    f"{name} is set but not documented in .env.example",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.name))
    return ContractReport(tuple(findings))
