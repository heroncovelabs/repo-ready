"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same report, and reports are sorted.

The template
------------
Blank lines and ``#`` comments are skipped.  Every other line must read
``KEY=VALUE`` (optionally prefixed with ``export``).  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment of the form ``# type: T`` annotates the key with a type ``T`` from
:data:`TYPES`:

- ``int``: a decimal integer with optional sign;
- ``bool``: one of ``true false 1 0 yes no on off`` (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any non-empty value; the value is always masked.

Keys without an annotation accept any value.  Every documented key is required.
A malformed line, an unknown annotation or a duplicate key raises
:class:`ValueError` naming the line number (never the value).

Masking
-------
A value is secret when its key is annotated ``secret`` or its name matches
:data:`SENSITIVE_NAME_PATTERN`.  Secret values are replaced by :data:`MASK`
everywhere they appear in a report, so raw secret values never reach
diagnostics.

The candidate
-------------
``candidate`` is a mapping of ``str`` to ``str`` (the runtime environment).
Keys missing from it are reported when required; keys present in it but not
documented in the template are reported as extra; values failing their
annotated type are reported as type mismatches.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "ContractReport",
    "EnvExampleEntry",
    "TypeMismatch",
    "check_env_contract",
    "is_secret",
    "mask_display",
    "parse_env_example",
    "parse_env_example_file",
    "render_report",
]

#: Replacement shown in place of any secret value.
MASK = "********"

#: Allowed ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Key names matching this pattern are treated as secret.
SENSITIVE_NAME_PATTERN = re.compile(r"SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE|CREDENTIAL|API_?KEY", re.IGNORECASE)

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvExampleEntry:
    """One ``KEY=VALUE`` line of a ``.env.example`` template."""

    name: str
    value: str
    annotation: str | None
    line: int


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that fails its annotated type; ``displayed`` is masked."""

    name: str
    expected: str
    displayed: str

    @property
    def message(self) -> str:
        """Return a diagnostic line that never includes the raw value."""
        return f"{self.name} is not a valid {self.expected} (got {self.displayed})"


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`; all tuples are sorted."""

    missing_required: tuple[str, ...]
    extra_undocumented: tuple[str, ...]
    type_mismatches: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not (self.missing_required or self.extra_undocumented or self.type_mismatches)


def is_secret(name: str, annotation: str | None) -> bool:
    """Return ``True`` when a key's value must be masked."""
    return annotation == "secret" or bool(SENSITIVE_NAME_PATTERN.search(name))


def mask_display(name: str, annotation: str | None, value: str) -> str:
    """Return the text to show for ``value``: masked when secret, ``<empty>`` when blank."""
    if is_secret(name, annotation) and value:
        return MASK
    return value if value else "<empty>"


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {line}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = _INLINE_COMMENT_RE.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    """Return the ``type:`` annotation named by an inline comment, if any."""
    if not comment.startswith("type:"):
        return None
    kind = comment[len("type:") :].strip()
    if kind not in TYPES:
        raise ValueError(f"line {line}: unknown type annotation {kind!r}; expected one of {', '.join(TYPES)}")
    return kind


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse a ``.env.example`` text into entries in file order.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` for malformed lines, unknown annotations and
    duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    first_line: dict[str, int] = {}
    for number, raw_line in enumerate(text.removeprefix("\ufeff").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        if name in first_line:
            raise ValueError(f"line {number}: duplicate key {name} (first defined on line {first_line[name]})")
        first_line[name] = number
        entries.append(EnvExampleEntry(name, value, _annotation(comment, number), number))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` when ``path`` is not a string or path-like,
    :class:`OSError` when the file cannot be read, and the errors of
    :func:`parse_env_example` for a malformed file.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches(value: str, annotation: str | None) -> bool:
    if not value or annotation is None or annotation == "secret":
        return True
    if annotation == "int":
        return bool(_INT_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    parts = urlsplit(value)
    return bool(parts.scheme and parts.netloc)


def check_env_contract(template_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract declared by ``template_text``.

    Every documented key is required.  Raises :class:`TypeError` when the
    candidate is not a mapping of strings to strings, and the errors of
    :func:`parse_env_example` for a malformed template.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries = parse_env_example(template_text)
    documented = {entry.name for entry in entries}
    missing = tuple(sorted(name for name in documented if name not in candidate))
    extra = tuple(sorted(name for name in candidate if name not in documented))
    mismatches = []
    for entry in sorted(entries, key=lambda item: item.name):
        value = candidate.get(entry.name)
        if value is None or _matches(value, entry.annotation):
            continue
        mismatches.append(
            TypeMismatch(entry.name, entry.annotation or "", mask_display(entry.name, entry.annotation, value))
        )
    return ContractReport(missing, extra, tuple(mismatches))


def render_report(report: ContractReport) -> str:
    """Render ``report`` as deterministic text; secret values never appear."""
    if report.ok:
        return "env contract: ok"
    lines = ["env contract: violations"]
    lines.extend(f"missing required: {name}" for name in report.missing_required)
    lines.extend(f"extra undocumented: {name}" for name in report.extra_undocumented)
    lines.extend(f"type mismatch: {mismatch.message}" for mismatch in report.type_mismatches)
    return "\n".join(lines)
