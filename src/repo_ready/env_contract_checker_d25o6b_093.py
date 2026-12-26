"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template into :class:`EnvSpec` records; :func:`validate_env_contract` compares a
candidate mapping with those records and returns a :class:`ContractResult`.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(double quotes accept ``\\"`` and ``\\\\`` escapes); an unquoted value ends at
whitespace followed by ``#``.  A trailing comment of the form
``# type: T`` annotates the variable with ``T`` being one of
:data:`TYPE_ANNOTATIONS`:

- ``int``: an optionally signed decimal integer;
- ``bool``: one of ``true false yes no on off 1 0`` (case-insensitive);
- ``url``: a value with a scheme and a network location;
- ``secret``: any non-empty value; always masked in diagnostics.

Variables without an annotation have type ``str`` and accept any value.
Every documented variable is required.  A duplicate key, a malformed line, an
unterminated quote, text after a closing quote or an unknown annotation raises
:class:`EnvExampleError` with the 1-based line number; the error never quotes
the template value.

Findings
--------
Each :class:`ContractFinding` has a ``kind`` (one of :data:`KINDS`), the
variable ``name`` and a ``message``.  Sensitive values are never printed:
a variable is sensitive when its type is ``secret`` or its name matches
:data:`SENSITIVE_NAME_PATTERN`.  Its value is shown only as :data:`MASK`.
Findings are sorted by kind in :data:`KINDS` order, then by name.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "DEFAULT_TYPE",
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPE_ANNOTATIONS",
    "TYPE_MISMATCH",
    "ContractFinding",
    "ContractResult",
    "EnvExampleError",
    "EnvSpec",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
    "render_report",
    "validate_env_contract",
]

#: Accepted ``# type:`` annotations.
TYPE_ANNOTATIONS: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Type of a variable without annotation.
DEFAULT_TYPE = "str"
#: Text that replaces every sensitive value in diagnostics.
MASK = "********"

MISSING = "missing"
TYPE_MISMATCH = "type_mismatch"
EXTRA = "extra"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, TYPE_MISMATCH, EXTRA)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Variable names matching this pattern are sensitive regardless of type.
SENSITIVE_NAME_PATTERN = (
    r"(?:PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH)"
)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SENSITIVE_RE = re.compile(SENSITIVE_NAME_PATTERN, re.IGNORECASE)
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_INLINE_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S*)\s*$")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEAN_VALUES = frozenset({"true", "false", "yes", "no", "on", "off", "1", "0"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` template cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable: its name, declared type and template line."""

    name: str
    type: str
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    name: str
    message: str


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`validate_env_contract`."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings


def is_sensitive(name: str, var_type: str = DEFAULT_TYPE) -> bool:
    """Return ``True`` if a variable of this name and type must be masked."""
    return var_type == "secret" or _SENSITIVE_RE.search(name) is not None


def mask_value(name: str, value: str, var_type: str = DEFAULT_TYPE) -> str:
    """Return ``value`` for display, or :data:`MASK` when it is sensitive."""
    if is_sensitive(name, var_type):
        return MASK
    return repr(value)


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=`` on one line."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        index = 1
        chars: list[str] = []
        while True:
            if index >= len(raw):
                raise EnvExampleError(f"line {number} has an unterminated quote")
            char = raw[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(raw) and raw[index + 1] in ('"', "\\"):
                index += 1
                char = raw[index]
            chars.append(char)
            index += 1
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {number} has text after the closing quote")
        return "".join(chars), rest
    if raw.startswith("#"):
        return "", raw
    parts = _INLINE_COMMENT_RE.split(raw, maxsplit=1)
    value = parts[0].strip()
    comment = raw[len(parts[0]) :].strip() if len(parts) > 1 else ""
    return value, comment


def _annotation(comment: str, number: int) -> str:
    if not comment:
        return DEFAULT_TYPE
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return DEFAULT_TYPE
    annotation = match.group(1)
    if annotation not in TYPE_ANNOTATIONS:
        raise EnvExampleError(f"line {number} has an unknown type annotation")
    return annotation


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse the text of a ``.env.example`` template into variable specs.

    Specs are returned in template order.  Raises :class:`EnvExampleError`
    for malformed lines, unterminated quotes, unknown annotations and duplicate
    keys, and :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        _, comment = _split_value(match.group(2).strip(), number)
        var_type = _annotation(comment, number)
        if name in seen:
            raise EnvExampleError(f"line {number} defines {name} again")
        seen.add(name)
        specs.append(EnvSpec(name, var_type, number))
    return tuple(specs)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvSpec, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` when ``path`` is not a path, :class:`OSError`
    when the file cannot be read and :class:`EnvExampleError` when it is
    malformed.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INTEGER_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEAN_VALUES
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def validate_env_contract(env_example_text: str, candidate: Mapping[str, str]) -> ContractResult:
    """Compare ``candidate`` (the runtime environment) with the template.

    Every documented variable is required: it is missing when absent from
    ``candidate`` or set to an empty string.  A present, non-empty value must
    match its annotated type.  Candidate keys that the template does not
    document are extra.  Findings are sorted by kind, then name.  Sensitive
    values are never included in messages.

    Raises :class:`TypeError` when ``candidate`` is not a mapping of strings.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    specs = parse_env_example(env_example_text)
    documented = {spec.name for spec in specs}
    findings: list[ContractFinding] = []
    for spec in specs:
        value = candidate.get(spec.name, "")
        if value == "":
            findings.append(
                ContractFinding(MISSING, spec.name, f"{spec.name} is required but not set in the environment")
            )
        elif not _matches_type(value, spec.type):
            shown = mask_value(spec.name, value, spec.type)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    spec.name,
                    f"{spec.name} value {shown} is not a valid {spec.type}",
                )
            )
    for name in candidate:
        if name not in documented:
            findings.append(
                ContractFinding(EXTRA, name, f"{name} is set but not documented in .env.example")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.name))
    return ContractResult(tuple(findings))


def render_report(result: ContractResult) -> str:
    """Return a human-readable report; one line per finding."""
    if result.ok:
        return "environment matches .env.example"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in result.findings)
