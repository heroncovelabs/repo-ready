"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvSpec` records; :func:`check_env_contract` compares
a candidate mapping (for example ``os.environ``) with those specs and returns an
:class:`EnvCheckResult`.

Template syntax
---------------
Blank lines and ``#`` comment lines are skipped.  Every other line must read
``KEY=VALUE`` (an optional ``export`` prefix is allowed).  Values may be single
or double quoted; an unquoted value ends at a `` #`` inline comment.  A trailing
comment of the form ``# type: int|bool|url|secret`` annotates the variable:

- ``int``: the value must be an integer (``[+-]?digits``);
- ``bool``: the value must be one of ``true/false/1/0/yes/no/on/off``
  (case-insensitive);
- ``url``: the value must have a scheme and a network location;
- ``secret``: the value is masked in every diagnostic.

Variables whose names contain ``PASSWORD``, ``SECRET``, ``TOKEN``, ``PRIVATE``,
``CREDENTIAL`` or end in ``KEY`` are treated as sensitive and masked too.
Every documented variable is required.  A malformed line, an unknown type
annotation, an unterminated quote or a duplicate key raises :class:`EnvExampleError`.

Diagnostics
-----------
Diagnostics never contain a candidate value: type errors name only the variable
and the expected type, and secret or sensitive values are rendered as
:data:`MASK`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_ANNOTATIONS",
    "EnvCheckResult",
    "EnvExampleError",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

#: Text that replaces every secret or sensitive value in diagnostics.
MASK = "********"

#: Type annotations accepted after ``# type:`` in a template.
TYPE_ANNOTATIONS: tuple[str, ...] = ("int", "bool", "url", "secret")

_SENSITIVE_MARKERS = ("PASSWORD", "SECRET", "TOKEN", "PRIVATE", "CREDENTIAL")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)\s*$")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable: its example value, annotation and line."""

    name: str
    value: str
    type: str | None
    line: int

    @property
    def secret(self) -> bool:
        """Return ``True`` when the value must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvCheckResult:
    """Outcome of :func:`check_env_contract`; every tuple is sorted."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[str, ...]
    diagnostics: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is missing, extra or mistyped."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name looks like it holds a secret."""
    upper = name.upper()
    return upper.endswith("KEY") or any(marker in upper for marker in _SENSITIVE_MARKERS)


def _parse_value(name: str, raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, trailing_comment)`` for the raw right-hand side."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise EnvExampleError(f"line {line}: unterminated quote in {name}")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after quoted value of {name}")
        return raw[1:end], rest
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotation(name: str, comment: str, line: int) -> str | None:
    if not comment:
        return None
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    word = match.group(1)
    if word not in TYPE_ANNOTATIONS:
        raise EnvExampleError(f"line {line}: unknown type annotation {word!r} for {name}")
    return word


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of name to :class:`EnvSpec`.

    Raises :class:`TypeError` for non-text input and :class:`EnvExampleError`
    for malformed lines, unknown annotations or duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    specs: dict[str, EnvSpec] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise EnvExampleError(f"line {number}: {name} is already defined on line {specs[name].line}")
        value, comment = _parse_value(name, match.group(2), number)
        specs[name] = EnvSpec(name, value, _annotation(name, comment, number), number)
    return specs


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, EnvSpec]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`OSError` when the file cannot be read and the errors of
    :func:`parse_env_example` for malformed content.
    """
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _is_type(value: str, kind: str) -> bool:
    if kind == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if kind == "bool":
        return value.lower() in _BOOLEANS
    if kind == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def mask_value(spec: EnvSpec, value: str) -> str:
    """Return ``value``, or :data:`MASK` when ``spec`` is secret or sensitive."""
    return MASK if spec.secret else value


def check_env_contract(specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> EnvCheckResult:
    """Compare a runtime ``candidate`` mapping with the documented ``specs``.

    ``specs`` is the result of :func:`parse_env_example`.  Every documented
    variable is required: a missing one is reported in ``missing``, a candidate
    key with no documentation in ``extra``, and a value that fails its
    annotated type in ``type_errors``.  Secret and sensitive values are masked
    in ``diagnostics``.  Raises :class:`TypeError` for malformed arguments.
    """
    if not isinstance(specs, Mapping):
        raise TypeError(f"specs must be a mapping, got {type(specs).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, spec in specs.items():
        if not isinstance(spec, EnvSpec):
            raise TypeError(f"spec of {name!r} must be an EnvSpec, got {type(spec).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    missing = tuple(sorted(name for name in specs if name not in candidate))
    extra = tuple(sorted(name for name in candidate if name not in specs))
    type_errors: list[str] = []
    for name in sorted(specs):
        spec = specs[name]
        if name not in candidate or spec.type in (None, "secret"):
            continue
        value = candidate[name]
        if not _is_type(value, spec.type):
            type_errors.append(name)

    diagnostics: list[str] = []
    for name in missing:
        diagnostics.append(f"missing: {name} is documented in .env.example but not set")
    for name in extra:
        diagnostics.append(f"extra: {name} is set but not documented in .env.example")
    for name in type_errors:
        spec = specs[name]
        shown = mask_value(spec, candidate[name])
        diagnostics.append(f"type: {name}={shown} is not a valid {spec.type}")

    return EnvCheckResult(missing, extra, tuple(type_errors), tuple(diagnostics))
