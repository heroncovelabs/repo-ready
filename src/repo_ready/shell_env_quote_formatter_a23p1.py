"""Format shell-safe POSIX single-quoted environment export lines.

Names must be strict POSIX shell variable names: an ASCII letter or underscore
followed by ASCII letters, digits or underscores.  Values are wrapped in single
quotes, inside which the shell expands nothing; each embedded single quote is
written as ``'\\''`` (close the quote, add an escaped quote, reopen).

Nothing here reads the process environment or runs a shell.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_valid_env_name(name: str) -> bool:
    """Return ``True`` if ``name`` is a strict POSIX variable name.

    Raises :class:`TypeError` if ``name`` is not a string.
    """
    if not isinstance(name, str):
        raise TypeError(f"variable name must be a str, not {type(name).__name__}")
    return _NAME_RE.fullmatch(name) is not None


def validate_env_name(name: str) -> str:
    """Return ``name`` unchanged if it is a strict POSIX variable name.

    Raises :class:`TypeError` if ``name`` is not a string and
    :class:`ValueError` if it is not a valid name.
    """
    if not is_valid_env_name(name):
        raise ValueError(f"invalid POSIX variable name: {name!r}")
    return name


def quote_value(value: str) -> str:
    """Return ``value`` as a POSIX single-quoted shell word.

    Raises :class:`TypeError` if ``value`` is not a string and
    :class:`ValueError` if it contains a NUL character, which an environment
    variable cannot hold.  The value itself is never included in the message.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, not {type(value).__name__}")
    if "\0" in value:
        raise ValueError("value must not contain a NUL character")
    escaped = value.replace("'", "'\\''")
    return f"'{escaped}'"


def format_export(name: str, value: str) -> str:
    """Return ``export NAME='value'`` without a trailing newline.

    A value containing newlines yields a quoted word spanning several lines.
    Raises the errors of :func:`validate_env_name` and :func:`quote_value`.
    """
    return f"export {validate_env_name(name)}={quote_value(value)}"


def format_exports(variables: Mapping[str, str]) -> str:
    """Return one export statement per variable, sorted by name.

    Every statement ends with a newline; an empty mapping gives ``""``.
    Raises :class:`TypeError` if ``variables`` is not a mapping, plus the errors
    of :func:`format_export`.  No partial output is returned on error.
    """
    if not isinstance(variables, Mapping):
        raise TypeError(f"variables must be a mapping, not {type(variables).__name__}")
    # Validate names first so that mixed key types fail clearly, not in sorted().
    for name in variables:
        validate_env_name(name)
    return "".join(
        f"{format_export(name, variables[name])}\n" for name in sorted(variables)
    )
