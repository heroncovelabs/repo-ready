"""Strict ``${VAR}`` / ``${VAR:-default}`` substitution from a mapping.

Only the supplied mapping is consulted; the process environment is never read.
Supported syntax:

* ``${NAME}`` is replaced with ``mapping[NAME]``.
* ``${NAME:-default}`` is replaced with ``mapping[NAME]`` when it is set and
  non-empty, otherwise with the literal ``default`` text (shell semantics).
  Defaults are not expanded further and may not contain ``}``.
* ``$$`` produces a literal ``$``.
* Any other ``$`` (for example bare ``$NAME``) is copied through unchanged.

Names must match ``[A-Za-z_][A-Za-z0-9_]*``.  Substitution is a single pass, so
values containing ``${...}`` are inserted verbatim and never re-expanded.

The substitutor fails closed: every placeholder without a default whose name is
absent from the mapping is collected, and :class:`MissingVariableError` is
raised listing them in sorted order.  Malformed placeholders raise
:class:`TemplateSyntaxError` with the offending offset.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_OPERATOR = ":-"


class TemplateSubstitutionError(ValueError):
    """Base class for substitution failures."""


class TemplateSyntaxError(TemplateSubstitutionError):
    """Raised when a template contains a malformed placeholder."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at offset {position}")
        self.position = position


class MissingVariableError(TemplateSubstitutionError):
    """Raised when required variables are absent from the mapping."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__("missing template variables: " + ", ".join(names))
        self.names = names


@dataclass(frozen=True)
class Placeholder:
    """One parsed ``${...}`` occurrence; ``end`` is exclusive."""

    name: str
    default: str | None
    start: int
    end: int


def _is_valid_name(name: str) -> bool:
    return _NAME_RE.fullmatch(name) is not None


def _parse(template: str) -> list[str | Placeholder]:
    """Split ``template`` into literal text chunks and placeholders."""
    if not isinstance(template, str):
        raise TypeError(
            f"template must be a str, got {type(template).__name__}"
        )
    parts: list[str | Placeholder] = []
    literal: list[str] = []
    index = 0
    length = len(template)
    while index < length:
        char = template[index]
        if char != "$" or index + 1 >= length:
            literal.append(char)
            index += 1
            continue
        following = template[index + 1]
        if following == "$":
            literal.append("$")
            index += 2
            continue
        if following != "{":
            literal.append(char)
            index += 1
            continue
        close = template.find("}", index + 2)
        if close == -1:
            raise TemplateSyntaxError("unterminated placeholder", index)
        body = template[index + 2 : close]
        name, operator, default = body.partition(_DEFAULT_OPERATOR)
        if not name:
            raise TemplateSyntaxError("empty variable name", index)
        if not _is_valid_name(name):
            raise TemplateSyntaxError(
                f"invalid variable name {name!r}", index
            )
        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append(
            Placeholder(
                name=name,
                default=default if operator else None,
                start=index,
                end=close + 1,
            )
        )
        index = close + 1
    if literal:
        parts.append("".join(literal))
    return parts


def _validate_mapping(mapping: Mapping[str, str]) -> None:
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"mapping must be a Mapping, got {type(mapping).__name__}"
        )
    for key in sorted(mapping, key=repr):
        if not isinstance(key, str):
            raise TypeError(
                f"mapping keys must be str, got {type(key).__name__}"
            )
        if not _is_valid_name(key):
            raise ValueError(f"invalid variable name in mapping: {key!r}")
        value = mapping[key]
        if not isinstance(value, str):
            raise TypeError(
                f"mapping value for {key!r} must be str, "
                f"got {type(value).__name__}"
            )


def find_placeholders(template: str) -> tuple[Placeholder, ...]:
    """Return every placeholder in ``template`` in order of appearance."""
    return tuple(
        part for part in _parse(template) if isinstance(part, Placeholder)
    )


def required_variables(template: str) -> tuple[str, ...]:
    """Return the sorted unique names referenced without a default."""
    return tuple(
        sorted(
            {
                placeholder.name
                for placeholder in find_placeholders(template)
                if placeholder.default is None
            }
        )
    )


def substitute(template: str, mapping: Mapping[str, str]) -> str:
    """Expand ``template`` strictly from ``mapping``.

    Raises :class:`TemplateSyntaxError` for malformed placeholders,
    :class:`MissingVariableError` when any required variable is absent, and
    :class:`TypeError` / :class:`ValueError` for invalid arguments.
    """
    parts = _parse(template)
    _validate_mapping(mapping)
    missing = sorted(
        {
            part.name
            for part in parts
            if isinstance(part, Placeholder)
            and part.default is None
            and part.name not in mapping
        }
    )
    if missing:
        raise MissingVariableError(tuple(missing))
    output: list[str] = []
    for part in parts:
        if isinstance(part, str):
            output.append(part)
        elif part.default is None:
            output.append(mapping[part.name])
        else:
            output.append(mapping.get(part.name) or part.default)
    return "".join(output)
