"""Substitute ``${VAR}`` placeholders strictly from an explicit mapping.

``substitute_env_template`` expands a template string using only the mapping
passed by the caller -- the process environment is never consulted.  The
supported syntax is deliberately small:

- ``${NAME}``           -- replaced by ``mapping[NAME]``; a missing name is an
  error;
- ``${NAME:-default}``  -- replaced by ``mapping[NAME]`` when it is set and
  non-empty, otherwise by the literal ``default`` text (POSIX ``:-``
  semantics; the default is not expanded further and may not contain ``}``);
- ``$$``                -- an escaped, literal ``$``;
- any other ``$``       -- kept as is.

Names must match ``[A-Za-z_][A-Za-z0-9_]*``.  Malformed placeholders (empty,
unterminated or with an invalid name or operator) raise
``TemplateSyntaxError``.  Expansion is fail-closed: every placeholder without
a default whose name is missing from the mapping is collected and reported in
a single ``MissingVariableError`` and no partial output is returned.

Substituted values are inserted verbatim and never re-scanned, so identical
inputs always produce identical output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "MissingVariableError",
    "Placeholder",
    "TemplateSubstitutionError",
    "TemplateSyntaxError",
    "find_placeholders",
    "substitute_env_template",
]

_TOKEN = re.compile(r"\$\$|\$\{")
_BODY = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>.*))?", re.DOTALL)


class TemplateSubstitutionError(ValueError):
    """Base class for template substitution failures."""


class TemplateSyntaxError(TemplateSubstitutionError):
    """Raised when a placeholder is malformed."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(f"{message} at offset {offset}")
        self.offset = offset


class MissingVariableError(TemplateSubstitutionError):
    """Raised when required variables are absent from the mapping."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__("missing template variable(s): " + ", ".join(names))
        self.names = names


@dataclass(frozen=True)
class Placeholder:
    """A parsed ``${...}`` placeholder and its location in the template."""

    name: str
    default: str | None
    start: int
    end: int


def _parse(template: str) -> list[str | Placeholder]:
    """Split ``template`` into literal text chunks and placeholders."""
    parts: list[str | Placeholder] = []
    pos = 0
    while (match := _TOKEN.search(template, pos)) is not None:
        if match.start() > pos:
            parts.append(template[pos : match.start()])
        if match.group() == "$$":
            parts.append("$")
            pos = match.end()
            continue
        close = template.find("}", match.end())
        if close == -1:
            raise TemplateSyntaxError("unterminated placeholder", match.start())
        body = template[match.end() : close]
        parsed = _BODY.fullmatch(body)
        if parsed is None:
            raise TemplateSyntaxError(f"invalid placeholder ${{{body}}}", match.start())
        parts.append(
            Placeholder(
                name=parsed.group("name"),
                default=parsed.group("default"),
                start=match.start(),
                end=close + 1,
            )
        )
        pos = close + 1
    if pos < len(template):
        parts.append(template[pos:])
    return parts


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be a str, got {type(template).__name__}")
    return template


def find_placeholders(template: str) -> tuple[Placeholder, ...]:
    """Return every placeholder in ``template`` in document order."""
    parts = _parse(_check_template(template))
    return tuple(part for part in parts if isinstance(part, Placeholder))


def substitute_env_template(template: str, mapping: Mapping[str, str]) -> str:
    """Expand ``template`` using only ``mapping``.

    Raises ``TypeError`` for a non-string template, a non-mapping ``mapping``
    or non-string keys/values, ``TemplateSyntaxError`` for malformed
    placeholders and ``MissingVariableError`` (listing each missing name once,
    in order of first appearance) when a required variable is absent.
    """
    parts = _parse(_check_template(template))
    if not isinstance(mapping, Mapping):
        raise TypeError(f"mapping must be a Mapping, got {type(mapping).__name__}")
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"mapping keys must be str, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(
                f"mapping value for {key!r} must be str, got {type(value).__name__}"
            )

    out: list[str] = []
    missing: list[str] = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
            continue
        value = mapping.get(part.name)
        if part.default is not None:
            out.append(value if value else part.default)
        elif value is not None:
            out.append(value)
        elif part.name not in missing:
            missing.append(part.name)
    if missing:
        raise MissingVariableError(tuple(missing))
    return "".join(out)
