"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text and
returns a mapping of variable names to :class:`EnvContractVar` records.
:func:`check_env_contract` compares a candidate environment mapping against
that contract and returns a :class:`CheckReport`.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE`` (optionally prefixed with ``export``).  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment of the form ``# type: TYPE`` declares the type of the variable, where
``TYPE`` is one of :data:`TYPES`:

- ``string`` (default when no annotation is given): any value;
- ``int``: an optionally signed decimal integer;
- ``bool``: one of ``true``/``false``/``yes``/``no``/``on``/``off``/``1``/``0``
  (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any non-empty value; the value is always masked in diagnostics.

Every documented variable is required.  A key is missing when it is absent from
the candidate mapping or its candidate value is empty.  The first definition of
a key in the template wins; a later duplicate is a :class:`ValueError`.

Masking
-------
A variable is *sensitive* when it is annotated ``secret`` or its name contains
one of :data:`SENSITIVE_WORDS` as a word-like token (for example ``DB_PASSWORD``
or ``API_KEY``).  The value of a sensitive variable is replaced by
:data:`MASK` in every finding message; raw values of sensitive variables never
appear in :func:`render_report` output.

Findings
--------
Each :class:`EnvContractFinding` has a ``kind`` (one of :data:`KINDS`), the
``variable`` concerned, and a ``message``.  Findings are sorted by kind in
:data:`KINDS` order, then by variable name.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "SENSITIVE_WORDS",
    "TYPES",
    "CheckReport",
    "EnvContractFinding",
    "EnvContractVar",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "load_env_example",
    "parse_env_example",
    "render_report",
]

#: Declared variable types accepted in ``# type:`` annotations.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
TYPE_MISMATCH = "type_mismatch"
EXTRA = "extra"
KINDS: tuple[str, ...] = (MISSING, TYPE_MISMATCH, EXTRA)

#: Replacement text for sensitive values in diagnostics.
MASK = "********"

#: Name words that mark a variable as sensitive.
SENSITIVE_WORDS: tuple[str, ...] = ("PASSWORD", "PASSWD", "SECRET", "TOKEN", "PRIVATE", "CREDENTIAL", "KEY")

_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0"})
_SENSITIVE_SPLIT_RE = re.compile(r"[^A-Z0-9]+")


@dataclass(frozen=True)
class EnvContractVar:
    """One documented variable from the ``.env.example`` template."""

    name: str
    type: str
    example: str
    line: int


@dataclass(frozen=True)
class EnvContractFinding:
    """One difference between the candidate mapping and the contract.

    ``message`` never contains the raw value of a sensitive variable.
    """

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class CheckReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]
    documented: int
    provided: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings


def is_sensitive(name: str, var_type: str) -> bool:
    """Return ``True`` when a variable must have its value masked.

    A variable is sensitive when ``var_type`` is ``"secret"`` or when one of the
    underscore-separated words of ``name`` is in :data:`SENSITIVE_WORDS`.
    """
    if var_type == "secret":
        return True
    words = [word for word in _SENSITIVE_SPLIT_RE.split(name.upper()) if word]
    return any(word in SENSITIVE_WORDS for word in words)


def mask_value(name: str, var_type: str, value: str) -> str:
    """Return ``value`` unchanged unless the variable is sensitive, then :data:`MASK`."""
    return MASK if is_sensitive(name, var_type) else value


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text right of ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {line}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value")
        return raw[1:end], rest
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotated_type(comment: str, line: int) -> str:
    """Return the type named by a ``# type:`` comment, ``"string"`` otherwise."""
    match = re.match(r"#\s*type:\s*(.*)$", comment)
    if match is None:
        return "string"
    declared = match.group(1).strip()
    if declared not in TYPES:
        raise ValueError(f"line {line}: unknown type annotation {declared!r}")
    return declared


def parse_env_example(text: str) -> dict[str, EnvContractVar]:
    """Parse ``.env.example`` text into variables keyed by name, in document order.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` for a malformed line, an unknown type annotation or a
    duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"envExample must be a string, got {type(text).__name__}")
    variables: dict[str, EnvContractVar] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        if name in variables:
            raise ValueError(f"line {number}: duplicate key {name}")
        var_type = _annotated_type(comment, number)
        variables[name] = EnvContractVar(name, var_type, value, number)
    return variables


def load_env_example(path: str | os.PathLike[str]) -> dict[str, EnvContractVar]:
    """Read the ``.env.example`` file at ``path`` and parse it with :func:`parse_env_example`.

    Raises :class:`TypeError` when ``path`` is not a path-like value,
    :class:`FileNotFoundError` when the file is missing and :class:`ValueError`
    for the same template errors :func:`parse_env_example` reports.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches(value: str, var_type: str) -> bool:
    """Return ``True`` when a non-empty candidate ``value`` fits ``var_type``."""
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_mapping(environ: object) -> dict[str, str]:
    if not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping, got {type(environ).__name__}")
    values: dict[str, str] = {}
    for name, value in environ.items():
        if not isinstance(name, str):
            raise TypeError(f"variable name must be a string, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string, got {type(value).__name__}")
        values[name] = value
    return values


def check_env_contract(envExample: str, environ: Mapping[str, str]) -> CheckReport:
    """Compare the runtime ``environ`` mapping with the ``.env.example`` text.

    Reports :data:`MISSING` for documented variables that are absent or empty,
    :data:`TYPE_MISMATCH` for non-empty values that do not fit their declared
    type, and :data:`EXTRA` for environment names not documented in the
    template.  Sensitive values are masked in every message.
    """
    documented = parse_env_example(envExample)
    values = _check_mapping(environ)
    findings: list[EnvContractFinding] = []
    for name, var in documented.items():
        value = values.get(name, "")
        if value == "":
            findings.append(
                EnvContractFinding(MISSING, name, f"{name} is documented in .env.example but not set")
            )
            continue
        if not _matches(value, var.type):
            shown = mask_value(name, var.type, value)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name} value {shown!r} is not a valid {var.type}",
                )
            )
    for name in sorted(values):
        if name not in documented:
            shown = mask_value(name, "string", values[name])
            findings.append(
                EnvContractFinding(EXTRA, name, f"{name} is set but not documented in .env.example ({shown!r})")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return CheckReport(tuple(findings), len(documented), len(values))


def render_report(report: CheckReport) -> str:
    """Return a human-readable, line-per-finding summary of ``report``."""
    lines = [f"{finding.kind}: {finding.message}" for finding in report.findings]
    status = "ok" if report.ok else f"{len(report.findings)} finding(s)"
    lines.append(f"documented={report.documented} provided={report.provided} status={status}")
    return "\n".join(lines) + "\n"
