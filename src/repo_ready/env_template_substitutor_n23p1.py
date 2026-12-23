"""Substitute ``${VAR}`` and ``${VAR:-default}`` placeholders from an explicit mapping.

Pure standard library.  :func:`substitute_env_template` takes a template string
and a mapping of variable names to text values and returns the rendered text.
Values are looked up only in the mapping passed in; the process environment is
never consulted.

Placeholders
------------
- ``${NAME}`` is replaced by the value of ``NAME``.  If ``NAME`` is absent from
  the mapping a :class:`MissingVariableError` is raised.
- ``${NAME:-default}`` is replaced by the value of ``NAME`` when it is set and
  non-empty, otherwise by ``default``.  The default is literal text: it is not
  substituted again and it ends at the first ``}``.  It may be empty.

``NAME`` must match ``[A-Za-z_][A-Za-z0-9_]*``.  A ``$`` that is not followed
by ``{`` is copied through unchanged.

Failing closed
--------------
Rendering is all-or-nothing: when any placeholder cannot be resolved, or is
malformed, an exception is raised and no partial text is returned.  Error
messages name the variable concerned but never quote values, so secrets held in
the mapping are not echoed.

Errors
------
- :class:`TypeError` for a template that is not a string, a mapping that is not
  a :class:`~collections.abc.Mapping`, or a mapping with non-string keys or
  values.
- :class:`MalformedPlaceholderError` (a :class:`ValueError`) for an unterminated
  placeholder, an invalid variable name, nested placeholders or unsupported
  syntax such as ``${NAME:value}``.
- :class:`MissingVariableError` for a placeholder with no value and no default.

Both placeholder errors derive from :class:`EnvTemplateError`, itself a
:class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = [
    "EnvTemplateError",
    "MalformedPlaceholderError",
    "MissingVariableError",
    "substitute_env_template",
    "substituteEnvTemplate",
]

_OPEN = "${"
_CLOSE = "}"
_BODY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?", re.DOTALL)


class EnvTemplateError(ValueError):
    """Base class for template substitution failures."""


class MalformedPlaceholderError(EnvTemplateError):
    """A placeholder is unterminated, nested or has invalid syntax."""


class MissingVariableError(EnvTemplateError):
    """A placeholder names a variable that is unset and has no default."""

    def __init__(self, name: str) -> None:
        super().__init__(f"variable {name} is not set and has no default")
        self.name = name


def _check_variables(variables: Mapping[str, str]) -> None:
    if not isinstance(variables, Mapping):
        raise TypeError(f"variables must be a mapping, got {type(variables).__name__}")
    for key, value in variables.items():
        if not isinstance(key, str):
            raise TypeError(f"variable name must be a string, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {key} must be a string, got {type(value).__name__}")


def _resolve(body: str, start: int, variables: Mapping[str, str]) -> str:
    if _OPEN in body:
        raise MalformedPlaceholderError(f"nested placeholder at offset {start}")
    match = _BODY_RE.fullmatch(body)
    if match is None:
        raise MalformedPlaceholderError(f"invalid placeholder at offset {start}")
    name, default = match.group(1), match.group(2)
    value = variables.get(name)
    if default is not None and not value:
        return default
    if value is not None:
        return value
    raise MissingVariableError(name)


def substitute_env_template(template: str, variables: Mapping[str, str]) -> str:
    """Render ``template`` using only the entries of ``variables``.

    Raises :class:`MissingVariableError` for an unresolved ``${NAME}``,
    :class:`MalformedPlaceholderError` for invalid placeholder syntax and
    :class:`TypeError` for wrongly typed arguments.  Nothing is returned on
    failure.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be a string, got {type(template).__name__}")
    _check_variables(variables)
    pieces: list[str] = []
    position = 0
    while True:
        start = template.find(_OPEN, position)
        if start == -1:
            pieces.append(template[position:])
            break
        pieces.append(template[position:start])
        end = template.find(_CLOSE, start + len(_OPEN))
        if end == -1:
            raise MalformedPlaceholderError(f"unterminated placeholder at offset {start}")
        pieces.append(_resolve(template[start + len(_OPEN) : end], start, variables))
        position = end + len(_CLOSE)
    return "".join(pieces)


substituteEnvTemplate = substitute_env_template
