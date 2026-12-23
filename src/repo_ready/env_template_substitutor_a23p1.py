"""Strict ``${VAR}`` / ``${VAR:-default}`` substitution from an explicit mapping.

Values come only from the mapping passed in (never from ``os.environ``).
Supported syntax:

* ``${NAME}`` -- replaced by ``mapping[NAME]``; missing names are an error.
* ``${NAME:-default}`` -- replaced by ``mapping[NAME]`` when it is set and
  non-empty, otherwise by the literal ``default`` text (shell semantics).
* ``$$`` -- a literal ``$``.

Any other ``$`` is copied through unchanged. Names must match
``[A-Za-z_][A-Za-z0-9_]*``. Defaults are literal and may not contain ``}``.
Substitution is fail-closed: every missing variable is collected and reported
in a single :class:`MissingVariableError` before any output is returned.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = [
    "MissingVariableError",
    "TemplateError",
    "TemplateSyntaxError",
    "substitute",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_DEFAULT_SEP = ":-"


class TemplateError(ValueError):
    """Base class for template substitution errors."""


class TemplateSyntaxError(TemplateError):
    """Raised when a placeholder is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class MissingVariableError(TemplateError):
    """Raised when placeholders without defaults reference unset variables."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__("missing variables: " + ", ".join(names))
        self.names = names


def _validate_mapping(mapping: Mapping[str, str]) -> None:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"mapping must be a Mapping, got {type(mapping).__name__}")
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"mapping keys must be str, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(
                f"mapping value for {key!r} must be str, got {type(value).__name__}"
            )


def _parse_placeholder(body: str, position: int) -> tuple[str, str | None]:
    """Split a placeholder body into ``(name, default)``; default may be None."""
    name, sep, default = body.partition(_DEFAULT_SEP)
    if not _NAME_RE.match(name):
        raise TemplateSyntaxError(f"invalid variable name {name!r}", position)
    return name, default if sep else None


def substitute(template: str, mapping: Mapping[str, str]) -> str:
    """Return ``template`` with every placeholder resolved from ``mapping``.

    Raises:
        TypeError: if ``template`` is not a str or ``mapping`` is not a
            ``Mapping[str, str]``.
        TemplateSyntaxError: on an unterminated or malformed placeholder.
        MissingVariableError: listing (sorted, de-duplicated) every variable
            referenced without a default that is absent from ``mapping``.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, got {type(template).__name__}")
    _validate_mapping(mapping)

    parts: list[str] = []
    missing: set[str] = set()
    index = 0
    length = len(template)
    while index < length:
        dollar = template.find("$", index)
        if dollar == -1:
            parts.append(template[index:])
            break
        parts.append(template[index:dollar])
        next_char = template[dollar + 1 : dollar + 2]
        if next_char == "$":
            parts.append("$")
            index = dollar + 2
            continue
        if next_char != "{":
            parts.append("$")
            index = dollar + 1
            continue
        close = template.find("}", dollar + 2)
        if close == -1:
            raise TemplateSyntaxError("unterminated placeholder", dollar)
        name, default = _parse_placeholder(template[dollar + 2 : close], dollar)
        value = mapping.get(name)
        if default is not None:
            parts.append(value if value else default)
        elif value is None:
            missing.add(name)
        else:
            parts.append(value)
        index = close + 1

    if missing:
        raise MissingVariableError(tuple(sorted(missing)))
    return "".join(parts)
