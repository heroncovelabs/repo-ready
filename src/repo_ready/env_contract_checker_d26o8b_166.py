"""Check a runtime environment mapping against the contract in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` reads a
``.env.example`` text into :class:`EnvSpec` records.  Each line is ``KEY=VALUE``
(optionally prefixed with ``export``).  Blank lines and ``#`` comment lines are
skipped.  Values may be single or double quoted; an unquoted value ends at a
`` #`` inline comment.  An inline comment of the form ``# type: T`` annotates
the variable with the type ``T``, which must be one of:

- ``int``    -> integer,
- ``bool``   -> boolean,
- ``url``    -> an absolute URL with a scheme and a host,
- ``secret`` -> a string whose value is always masked in diagnostics.

Without an annotation the type is ``string``.  Every documented key is required.

:func:`check_env` compares a candidate mapping (for example ``os.environ``)
with the parsed spec and returns an :class:`EnvCheckReport` holding sorted
:class:`EnvFinding` records.  Finding kinds are :data:`MISSING_REQUIRED`,
:data:`EXTRA_KEY` and :data:`TYPE_MISMATCH`.

Masking
-------
A variable is sensitive when it is annotated ``secret`` or its name contains
one of :data:`SENSITIVE_MARKERS` (case-insensitive).  Sensitive values are
never written to diagnostics: :func:`mask_value` renders them as
:data:`MASK`.  Messages name variables and types only, so raw values never
appear in any finding, in :meth:`EnvCheckReport.render` or in ``repr``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "EXTRA_KEY",
    "MASK",
    "MISSING_REQUIRED",
    "SENSITIVE_MARKERS",
    "TYPE_MISMATCH",
    "EnvCheckReport",
    "EnvFinding",
    "EnvSpec",
    "check_env",
    "check_env_file",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Mask rendered in place of any sensitive value.
MASK = "********"

#: Substrings (lower case) that mark a variable name as sensitive.
SENSITIVE_MARKERS: tuple[str, ...] = (
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "private",
    "api_key",
    "apikey",
)

#: Map from ``# type:`` annotation word to the internal type name.
ANNOTATION_TYPES: Mapping[str, str] = {
    "int": "integer",
    "bool": "boolean",
    "url": "url",
    "secret": "secret",
}

MISSING_REQUIRED = "missing_required"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
_KIND_ORDER = {MISSING_REQUIRED: 0, EXTRA_KEY: 1, TYPE_MISMATCH: 2}

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from ``.env.example``.

    ``type`` is ``string``, ``integer``, ``boolean``, ``url`` or ``secret``;
    ``example`` is the documented value and ``line`` its 1-based line number.
    """

    name: str
    type: str = "string"
    example: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation.  ``detail`` never contains a raw sensitive value."""

    kind: str
    variable: str
    detail: str


@dataclass(frozen=True)
class EnvCheckReport:
    """Result of :func:`check_env`: sorted findings and the variables checked."""

    findings: tuple[EnvFinding, ...]
    checked: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    def render(self) -> str:
        """Return one diagnostic line per finding, safe to print."""
        return "\n".join(f"{finding.kind}: {finding.variable}: {finding.detail}" for finding in self.findings)


def is_sensitive(name: str, var_type: str = "string") -> bool:
    """Return ``True`` when a variable of this name and type must be masked."""
    if var_type == "secret":
        return True
    lowered = name.lower()
    return any(marker in lowered for marker in SENSITIVE_MARKERS)


def mask_value(name: str, value: str, var_type: str = "string") -> str:
    """Return ``value`` unchanged unless the variable is sensitive, then :data:`MASK`."""
    return MASK if is_sensitive(name, var_type) else value


def _parse_value(raw: str, line: int) -> tuple[str, str | None]:
    """Return ``(value, annotation)`` for the text after ``=``.

    Raises :class:`ValueError` for an unterminated quote or junk after a
    closing quote.  The annotation is the word after ``# type:`` or ``None``.
    """
    raw = raw.strip()
    annotation: str | None = None
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {line}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line}: unexpected text after quoted value")
        comment = rest
    else:
        parts = re.split(r"\s(?=#)", raw, maxsplit=1)
        value = parts[0].strip()
        comment = parts[1] if len(parts) == 2 else ""
    match = _ANNOTATION_RE.search(comment) if comment else None
    if match:
        annotation = match.group(1).lower()
    return value, annotation


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of name to :class:`EnvSpec`.

    Raises :class:`TypeError` when ``text`` is not a string, and
    :class:`ValueError` for a malformed line, an unknown ``# type:``
    annotation or a duplicate key.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    specs: dict[str, EnvSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        value, annotation = _parse_value(match.group(2), number)
        var_type = "string"
        if annotation is not None:
            if annotation not in ANNOTATION_TYPES:
                raise ValueError(f"line {number}: unknown type annotation {annotation!r}")
            var_type = ANNOTATION_TYPES[annotation]
        if name in specs:
            raise ValueError(f"line {number}: {name} is already defined on line {specs[name].line}")
        specs[name] = EnvSpec(name, var_type, value, number)
    return specs


def _type_ok(value: str, var_type: str) -> bool:
    if var_type == "integer":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "boolean":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, EnvSpec]:
    """Read the ``.env.example`` file at ``path`` and parse it with :func:`parse_env_example`.

    The file is decoded as UTF-8.  Raises :class:`TypeError` when ``path`` is
    not a string or path-like object, :class:`OSError` when the file cannot be
    read, and :class:`ValueError` for malformed content.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like object, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def check_env_file(path: str | os.PathLike[str], env: Mapping[str, str]) -> EnvCheckReport:
    """Run :func:`check_env` against the ``.env.example`` file at ``path``."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like object, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return check_env(handle.read(), env)


def check_env(example_text: str, env: Mapping[str, str]) -> EnvCheckReport:
    """Compare the runtime mapping ``env`` with the contract in ``example_text``.

    Every key documented in the example is required.  The report lists
    documented keys missing from ``env``, keys in ``env`` that the example does
    not document, and values whose type does not match the annotation.  Values
    of sensitive variables are masked in the detail text.

    Raises :class:`TypeError` when ``env`` is not a mapping or holds
    non-string keys or values, and propagates :class:`ValueError` from
    :func:`parse_env_example`.
    """
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a mapping, got {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("env keys and values must be strings")
    specs = parse_env_example(example_text)
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            findings.append(
                EnvFinding(MISSING_REQUIRED, name, f"documented in .env.example on line {spec.line} but not set")
            )
            continue
        value = env[name]
        if not _type_ok(value, spec.type):
            shown = mask_value(name, value, spec.type)
            findings.append(
                EnvFinding(TYPE_MISMATCH, name, f"value {shown!r} is not a valid {spec.type}")
            )
    for name in env:
        if name not in specs:
            findings.append(EnvFinding(EXTRA_KEY, name, "set in the environment but not documented in .env.example"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return EnvCheckReport(tuple(findings), len(specs))
