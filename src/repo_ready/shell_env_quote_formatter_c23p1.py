"""Shell-safe POSIX ``export`` line formatting and strict variable-name checks.

``quote_posix`` wraps a value in single quotes so a POSIX shell reads it back
literally: no expansion, no word splitting, no globbing. Embedded single quotes
are written as ``'"'"'``.

``is_valid_env_name`` accepts only names matching ``[A-Za-z_][A-Za-z0-9_]*``
(full match, so a trailing newline is rejected). ``format_export_line`` combines
the two and refuses invalid names instead of emitting unsafe shell.

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for bad
content. Output is a pure function of its arguments.
"""

from __future__ import annotations

import re

_ENV_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_valid_env_name(name: str) -> bool:
    """Return True if ``name`` is a strict POSIX variable name.

    Raises ``TypeError`` if ``name`` is not a ``str``.
    """
    if not isinstance(name, str):
        raise TypeError(f"environment variable name must be str, not {type(name).__name__}")
    return _ENV_NAME_RE.fullmatch(name) is not None


def quote_posix(value: str) -> str:
    """Return ``value`` wrapped in POSIX single quotes.

    Raises ``TypeError`` for non-``str`` input and ``ValueError`` when the
    value contains a NUL character, which cannot appear in a shell word.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be str, not {type(value).__name__}")
    if "\x00" in value:
        raise ValueError("value must not contain NUL characters")
    return "'" + value.replace("'", "'\"'\"'") + "'"


def format_export_line(name: str, value: str) -> str:
    """Return ``export NAME='value'`` with a shell-safe quoted value.

    Raises ``TypeError`` for non-``str`` arguments, ``ValueError`` for an
    invalid variable name or a value containing NUL.
    """
    if not is_valid_env_name(name):
        raise ValueError(f"invalid POSIX environment variable name: {name!r}")
    return f"export {name}={quote_posix(value)}"
