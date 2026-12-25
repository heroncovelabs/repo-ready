"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvExampleEntry` records and
:func:`check_env_contract` compares a candidate mapping (the runtime
environment) with those entries.

Template syntax
---------------
Blank lines and lines starting with ``#`` are skipped.  Other lines read
``KEY=VALUE`` with an optional leading ``export``.  Values may be single or
double quoted (``#`` inside quotes is literal); an unquoted value ends at a
`` #`` inline comment.  An inline comment may carry a type annotation
``# type: int|bool|url|secret``.  Unknown annotations, malformed lines and
duplicate keys raise :class:`EnvExampleError` naming the line number only.

Contract rules
--------------
Every key documented in the template is required.  The checker reports:

- ``missing``: a documented key absent from the candidate mapping;
- ``extra``: a candidate key not documented in the template;
- ``type_mismatch``: a candidate value that does not fit its annotation
  (``int``: optional sign and digits; ``bool``: true/false/1/0/yes/no/on/off,
  case-insensitive; ``url``: scheme and host present; ``secret`` and
  unannotated keys accept any value).

Masking
-------
A key is sensitive when it is annotated ``secret`` or its name contains a
credential word (PASSWORD, SECRET, TOKEN, API_KEY, PRIVATE_KEY, CREDENTIAL,
AUTH).  Diagnostic messages never contain candidate values, and
:attr:`ContractResult.preview` shows :data:`MASK` instead of the value for
sensitive keys.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_NAMES",
    "ContractDiagnostic",
    "ContractResult",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Replacement shown in place of any sensitive value.
MASK = "********"

#: Annotation names accepted after ``# type:``.
TYPE_NAMES: tuple[str, ...] = ("int", "bool", "url", "secret")

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S*)\s*$")
_SENSITIVE_RE = re.compile(r"PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_KEY|CREDENTIAL|AUTH", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable; ``type`` is an annotation name or ``None``."""

    name: str
    value: str
    type: str | None
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractDiagnostic:
    """One contract violation; ``message`` never contains a candidate value."""

    kind: str
    name: str
    message: str


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`check_env_contract`.

    ``diagnostics`` are sorted by kind (missing, extra, type_mismatch) then
    name.  ``preview`` maps each candidate key to its display form, masked
    when sensitive.  ``ok`` is ``True`` when there are no diagnostics.
    """

    diagnostics: tuple[ContractDiagnostic, ...]
    preview: dict[str, str]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.diagnostics


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like a credential variable."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, annotation: str | None = None) -> str:
    """Return ``value`` unchanged, or :data:`MASK` when the key is sensitive."""
    if annotation == "secret" or is_sensitive_name(name):
        return MASK
    return value


def _split_value(name: str, raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise EnvExampleError(f"line {line}: unterminated quote")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after closing quote")
        return raw[1:end], rest
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    if not comment:
        return None
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    annotation = match.group(1)
    if annotation not in TYPE_NAMES:
        raise EnvExampleError(f"line {line}: unknown type annotation")
    return annotation


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in template order.

    Raises :class:`TypeError` for non-text input and :class:`EnvExampleError`
    for malformed lines, unknown annotations or duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(name, match.group(2), number)
        if name in seen:
            raise EnvExampleError(f"line {number}: duplicate key (first defined on line {seen[name]})")
        seen[name] = number
        entries.append(EnvExampleEntry(name, value, _annotation(comment, number), number))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` and parse it with :func:`parse_env_example`.

    Raises :class:`TypeError` when ``path`` is not a string or path-like, and
    :class:`OSError` when the file cannot be read.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _value_fits(value: str, annotation: str | None) -> bool:
    if annotation == "int":
        return bool(_INT_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    entries: tuple[EnvExampleEntry, ...] | list[EnvExampleEntry],
    candidate: Mapping[str, str],
) -> ContractResult:
    """Compare ``candidate`` (runtime environment) with the documented ``entries``.

    Every documented key is required.  Diagnostics name keys only; sensitive
    values never appear in messages or in ``preview``.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {entry.name: entry for entry in entries}
    diagnostics: list[ContractDiagnostic] = []
    for name in sorted(documented):
        if name not in candidate:
            diagnostics.append(
                ContractDiagnostic(MISSING, name, f"{name} is documented in .env.example but missing at runtime")
            )
    for name in sorted(candidate):
        if name not in documented:
            diagnostics.append(
                ContractDiagnostic(EXTRA, name, f"{name} is set at runtime but not documented in .env.example")
            )
    for name in sorted(candidate):
        entry = documented.get(name)
        if entry is None:
            continue
        if not _value_fits(candidate[name], entry.type):
            diagnostics.append(
                ContractDiagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"{name} does not match its declared type {entry.type}",
                )
            )
    preview = {
        name: mask_value(name, candidate[name], documented[name].type if name in documented else None)
        for name in sorted(candidate)
    }
    return ContractResult(tuple(diagnostics), preview)
