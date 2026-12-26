"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text and
returns an ordered mapping of :class:`TemplateEntry` records.
:func:`check_candidate` compares a candidate mapping (e.g. ``os.environ``)
with the template and returns a :class:`ContractResult`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(a ``#`` inside quotes is part of the value); an unquoted value ends at a
`` #`` inline comment.  A trailing comment of the form ``# type: T`` annotates
the key with type ``T``, one of :data:`TYPES`:

- ``str`` (default when no annotation): any text;
- ``int``: an optionally signed decimal integer;
- ``bool``: one of ``true false 1 0 yes no on off`` (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any text, and the value is always masked in diagnostics.

Every key documented in the template is required.  A duplicate key, an
unknown annotation, or a malformed line raises :class:`EnvExampleError`.

Masking
-------
A value is masked (replaced by :data:`MASK`) whenever its key is annotated
``secret`` or its name matches :data:`SENSITIVE_NAME_RE`.  Diagnostics carry
the masked display value and their messages never contain raw values.

Diagnostics
-----------
Codes, in report order: ``missing_key`` (documented but absent from the
candidate), ``type_mismatch`` (candidate value fails the annotated type) and
``extra_key`` (candidate key not documented).  Diagnostics are sorted by code
order, then key.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "CODES",
    "MASK",
    "SENSITIVE_NAME_RE",
    "TYPES",
    "ContractDiagnostic",
    "ContractResult",
    "EnvExampleError",
    "TemplateEntry",
    "check_candidate",
    "format_diagnostics",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Declared value types accepted in ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic codes, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
CODES: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)
_CODE_ORDER = {code: index for index, code in enumerate(CODES)}

#: Replacement shown in place of any masked value.
MASK = "********"

#: Key names that mark a value as sensitive regardless of annotation.
SENSITIVE_NAME_RE = re.compile(
    r"PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)

_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""


@dataclass(frozen=True)
class TemplateEntry:
    """One documented key: its example value, annotated type and 1-based line."""

    name: str
    value: str
    type: str
    line: int


@dataclass(frozen=True)
class ContractDiagnostic:
    """One contract violation.

    ``shown`` is the masked display of the candidate value concerned, or
    ``None`` when the diagnostic has no value (a missing key).
    """

    code: str
    key: str
    message: str
    shown: str | None


@dataclass(frozen=True)
class ContractResult:
    """Result of :func:`check_candidate`."""

    diagnostics: tuple[ContractDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no diagnostics."""
        return not self.diagnostics


def is_sensitive(name: str, var_type: str) -> bool:
    """Return ``True`` when a value of ``name`` declared as ``var_type`` must be masked."""
    return var_type == "secret" or SENSITIVE_NAME_RE.search(name) is not None


def mask_value(name: str, var_type: str, value: str) -> str:
    """Return :data:`MASK` for sensitive keys, otherwise ``value`` unchanged."""
    return MASK if is_sensitive(name, var_type) else value


def _split_value(name: str, rest: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        end = rest.find(rest[0], 1)
        if end == -1:
            raise EnvExampleError(f"line {line}: unterminated quote in {name}")
        after = rest[end + 1 :].strip()
        if after and not after.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after quoted value of {name}")
        return rest[1:end], after
    found = re.search(r"\s#", rest)
    if found is None:
        return rest.strip(), ""
    return rest[: found.start()].strip(), rest[found.start() :].strip()


def _annotated_type(name: str, comment: str, line: int) -> str:
    found = _ANNOTATION_RE.fullmatch(comment)
    if found is None:
        return "str"
    declared = found.group(1)
    if declared not in TYPES:
        raise EnvExampleError(f"line {line}: unknown type {declared!r} for {name}")
    return declared


def parse_env_example(text: str) -> dict[str, TemplateEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`EnvExampleError` for malformed lines, unknown annotations and
    duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, TemplateEntry] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(name, match.group(2), number)
        if name in entries:
            raise EnvExampleError(f"line {number}: {name} is already defined on line {entries[name].line}")
        var_type = _annotated_type(name, comment, number)
        entries[name] = TemplateEntry(name, value, var_type, number)
    return entries


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, TemplateEntry]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` when ``path`` is not a string or path-like,
    :class:`OSError` when the file cannot be read, and
    :class:`EnvExampleError` for malformed content.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _value_is_valid(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INTEGER_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_candidate(template: str, candidate: Mapping[str, str]) -> ContractResult:
    """Compare ``candidate`` with the ``.env.example`` text ``template``.

    Raises :class:`TypeError` when ``candidate`` is not a mapping of strings to
    strings, and propagates :class:`EnvExampleError` from the template.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries = parse_env_example(template)
    diagnostics: list[ContractDiagnostic] = []
    for name, entry in entries.items():
        if name not in candidate:
            diagnostics.append(
                ContractDiagnostic(MISSING_KEY, name, f"{name} is documented but missing from the environment", None)
            )
            continue
        value = candidate[name]
        if not _value_is_valid(value, entry.type):
            diagnostics.append(
                ContractDiagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"{name} is not a valid {entry.type}",
                    mask_value(name, entry.type, value),
                )
            )
    for name in sorted(candidate):
        if name not in entries:
            diagnostics.append(
                ContractDiagnostic(
                    EXTRA_KEY,
                    name,
                    f"{name} is set but not documented in .env.example",
                    mask_value(name, "str", candidate[name]),
                )
            )
    diagnostics.sort(key=lambda item: (_CODE_ORDER[item.code], item.key))
    return ContractResult(tuple(diagnostics))


def format_diagnostics(result: ContractResult) -> list[str]:
    """Render diagnostics as masked, one-line strings."""
    lines: list[str] = []
    for item in result.diagnostics:
        line = f"{item.code}: {item.key}: {item.message}"
        if item.shown is not None:
            line += f" (value: {item.shown})"
        lines.append(line)
    return lines
