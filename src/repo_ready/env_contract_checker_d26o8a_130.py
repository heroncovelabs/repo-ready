"""Check a runtime environment against the contract declared in ``.env.example``.

Pure standard library and deterministic: the same inputs always produce the
same :class:`ContractResult`.

The template
------------
:func:`parse_env_example` reads ``KEY=VALUE`` lines.  Blank lines and lines
starting with ``#`` are skipped; an optional ``export`` prefix is allowed.
Values may be single or double quoted (quoted ``#`` is literal); an unquoted
value ends at a `` #`` inline comment.  An inline comment of the form
``# type: T`` annotates the variable, where ``T`` is one of:

- ``int`` (or ``integer``): a whole number, optional sign;
- ``bool``: one of ``true``, ``false``, ``1``, ``0``, ``yes``, ``no``, ``on``,
  ``off`` (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: a sensitive value; its raw text is never reported.

Without an annotation the type is ``str`` and any value is accepted.  Every
variable named in the template is required.  A malformed line, an unknown
annotation or a duplicate key raises :class:`EnvExampleError`.

The check
---------
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with the parsed template and reports:

- ``missing``: template variables absent from the candidate;
- ``extra``: candidate keys the template does not document;
- ``type_errors``: present values that do not match their annotation.

Masking
-------
A variable is sensitive when it is annotated ``secret`` or its name contains
one of :data:`SENSITIVE_MARKERS`.  Diagnostics never contain raw values: type
errors name the variable and expected type only, and sensitive values are
shown as :data:`MASK`.  Names of variables are always reported.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SENSITIVE_MARKERS",
    "TYPES",
    "ContractResult",
    "EnvContractError",
    "EnvExampleEntry",
    "TypeIssue",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Masked placeholder shown instead of sensitive values.
MASK = "********"

#: Substrings (case-insensitive) that mark a variable name as sensitive.
SENSITIVE_MARKERS: tuple[str, ...] = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "PRIVATE_KEY", "CREDENTIAL")

#: Supported annotation names mapped to canonical type names.
TYPES: Mapping[str, str] = {
    "str": "str",
    "int": "int",
    "integer": "int",
    "bool": "bool",
    "url": "url",
    "secret": "secret",
}

_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INTEGER_RE = re.compile(r"[+-]?\d+")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S*)\s*")


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One variable documented in ``.env.example``."""

    name: str
    value: str
    type: str
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the variable must be masked."""
        return is_sensitive_name(self.name) or self.type == "secret"


@dataclass(frozen=True)
class TypeIssue:
    """A present value that does not match its declared type.

    ``message`` shows the value only for non-sensitive variables; sensitive
    values appear as :data:`MASK`.
    """

    name: str
    expected: str
    message: str


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`check_env_contract`; all tuples are sorted."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeIssue, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is missing, extra or mistyped."""
        return not (self.missing or self.extra or self.type_errors)

    def diagnostics(self) -> tuple[str, ...]:
        """Return human readable lines; they never contain raw values."""
        lines = [f"missing required variable: {name}" for name in self.missing]
        lines += [f"undocumented variable: {name}" for name in self.extra]
        lines += [issue.message for issue in self.type_errors]
        return tuple(lines)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` contains a sensitive marker."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def mask_value(name: str, value: str) -> str:
    """Return :data:`MASK` for sensitive names, otherwise ``value`` unchanged."""
    return MASK if is_sensitive_name(name) else value


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the text after ``=`` into ``(value, comment)``.

    ``comment`` is empty when there is none.  Returns ``None`` when a quote is
    unterminated or trailing text follows a closing quote.
    """
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _resolve_type(name: str, comment: str, line: int) -> str:
    if not comment:
        return "str"
    annotation = _ANNOTATION_RE.fullmatch(comment)
    if annotation is None:
        return "str"
    type_name = annotation.group(1)
    if type_name not in TYPES:
        raise EnvContractError(f"line {line}: unknown type annotation for {name}: {type_name!r}")
    return TYPES[type_name]


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in order of appearance.

    Raises :class:`EnvContractError` for a malformed line, an unknown type
    annotation or a key defined twice.  Error messages name the line and the
    variable but never quote values.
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
        parts = _split_value(match.group(2)) if match else None
        if match is None or parts is None:
            raise EnvContractError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        if name in seen:
            raise EnvContractError(f"line {number}: {name} is already defined on line {seen[name]}")
        value, comment = parts
        seen[name] = number
        entries.append(EnvExampleEntry(name, value, _resolve_type(name, comment, number), number))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`OSError` when the file cannot be read and
    :class:`EnvContractError` for malformed content.
    """
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _is_valid(value: str, expected: str) -> bool:
    if expected == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if expected == "bool":
        return value.lower() in _BOOLEANS
    if expected == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(template: tuple[EnvExampleEntry, ...] | str, candidate: Mapping[str, str]) -> ContractResult:
    """Compare ``candidate`` (e.g. ``os.environ``) with the template.

    ``template`` is either the output of :func:`parse_env_example` or the
    ``.env.example`` text itself.  Every documented variable is required.
    Sensitive values are reported as :data:`MASK` only.
    """
    entries = parse_env_example(template) if isinstance(template, str) else tuple(template)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {entry.name for entry in entries}
    missing = tuple(sorted(entry.name for entry in entries if entry.name not in candidate))
    extra = tuple(sorted(key for key in candidate if key not in documented))
    type_errors: list[TypeIssue] = []
    for entry in sorted(entries, key=lambda item: item.name):
        if entry.name not in candidate or entry.type == "str" or entry.type == "secret":
            continue
        value = candidate[entry.name]
        if _is_valid(value, entry.type):
            continue
        shown = MASK if entry.sensitive else repr(value)
        message = f"{entry.name} is not a valid {entry.type} (value {shown})"
        type_errors.append(TypeIssue(entry.name, entry.type, message))
    return ContractResult(missing, extra, tuple(type_errors))
