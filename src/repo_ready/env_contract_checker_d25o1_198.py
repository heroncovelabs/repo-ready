"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvExampleEntry` records; :func:`check_env_contract`
compares a candidate mapping (for example ``os.environ``) with those entries
and returns an :class:`EnvContractCheck`.

Template rules
--------------
- Blank lines and lines starting with ``#`` are skipped.
- Other lines read ``KEY=VALUE`` with an optional ``export`` prefix.  Values may
  be single or double quoted; an unquoted value ends at a `` #`` comment.
- An inline comment ``# type: int|bool|url|secret`` annotates the type.  An
  unannotated key is a plain string.
- A key whose example value is empty is **required**; a key with a non-empty
  example value is optional.
- Duplicate keys, malformed lines and unknown type annotations raise
  :class:`ValueError`.  Messages name the line number only, never its content.

Masking
-------
Secret-typed keys and keys whose names look sensitive (containing ``SECRET``,
``TOKEN``, ``PASS``, ``KEY``, ``PRIVATE``, ``CREDENTIAL``, ``AUTH`` or
``COOKIE``, case-insensitively) are never shown: every diagnostic renders their
value as :data:`MASK`.  Other values are shown with ``repr``.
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
    "EnvContractCheck",
    "EnvExampleEntry",
    "TypeIssue",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Accepted ``# type:`` annotations.
TYPE_NAMES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown for every sensitive value.
MASK = "********"

_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(r"SECRET|TOKEN|PASS|KEY|PRIVATE|CREDENTIAL|AUTH|COOKIE", re.IGNORECASE)


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable from ``.env.example``."""

    name: str
    value: str
    type: str | None
    line: int
    required: bool


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that does not satisfy its documented type.

    ``shown`` is already masked when the variable is sensitive.
    """

    name: str
    expected: str
    shown: str


@dataclass(frozen=True)
class EnvContractCheck:
    """Result of :func:`check_env_contract`."""

    missing_required: tuple[str, ...]
    extra_keys: tuple[str, ...]
    type_errors: tuple[TypeIssue, ...]
    diagnostics: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is missing and no type is wrong."""
        return not self.missing_required and not self.type_errors


def is_sensitive(name: str, var_type: str | None) -> bool:
    """Return ``True`` when the variable's value must never be shown."""
    return var_type == "secret" or _SENSITIVE_RE.search(name) is not None


def mask_value(name: str, value: str, var_type: str | None) -> str:
    """Return the displayable form of ``value`` for variable ``name``."""
    if is_sensitive(name, var_type):
        return MASK
    return repr(value)


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the text after ``=`` into ``(value, comment)``; ``None`` if a quote is open."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    if raw.startswith("#"):
        return "", raw
    parts = re.split(r"\s#", raw, maxsplit=1)
    if len(parts) == 1:
        return raw, ""
    return parts[0].strip(), "#" + parts[1]


def _annotation(comment: str, number: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    token = match.group(1)
    if token not in TYPE_NAMES:
        raise ValueError(f"line {number} has unknown type annotation; expected one of {', '.join(TYPE_NAMES)}")
    return token


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in file order."""
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    seen: set[str] = set()
    for number, line in enumerate(text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        split = _split_value(match.group(2)) if match else None
        if match is None or split is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name, (value, comment) = match.group(1), split
        if name in seen:
            raise ValueError(f"line {number} redefines a key already documented")
        seen.add(name)
        entries.append(EnvExampleEntry(name, value, _annotation(comment, number), number, value == ""))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it."""
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _value_ok(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INTEGER_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractCheck:
    """Compare ``candidate`` with the contract documented in ``example_text``."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries = parse_env_example(example_text)
    documented = {entry.name for entry in entries}
    missing: list[str] = []
    type_errors: list[TypeIssue] = []
    diagnostics: list[str] = []
    for entry in entries:
        value = candidate.get(entry.name)
        if value is None or value == "":
            if entry.required:
                missing.append(entry.name)
                diagnostics.append(f"missing required variable {entry.name}")
            continue
        if entry.type is not None and not _value_ok(value, entry.type):
            shown = mask_value(entry.name, value, entry.type)
            type_errors.append(TypeIssue(entry.name, entry.type, shown))
            diagnostics.append(f"{entry.name} expects {entry.type}, got {shown}")
    extra = sorted(name for name in candidate if name not in documented)
    for name in extra:
        diagnostics.append(f"undocumented variable {name}={mask_value(name, candidate[name], None)}")
    return EnvContractCheck(tuple(missing), tuple(extra), tuple(type_errors), tuple(diagnostics))
