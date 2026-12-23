"""Shell-safe POSIX environment export formatting.

Functions:

- :func:`is_valid_env_name` / :func:`validate_env_name` check strict POSIX
  portable variable names: a leading ASCII letter or underscore followed by
  ASCII letters, digits or underscores.  Nothing else (no ``-``, ``.``, spaces,
  leading digits, non-ASCII letters, trailing newlines) is accepted.
- :func:`shell_single_quote` wraps a value in POSIX single quotes.  Embedded
  single quotes are rendered as ``'"'"'`` so the result is always a single
  literal shell word.  No expansion happens inside single quotes, so ``$``,
  backticks, backslashes, spaces and newlines are preserved verbatim.
- :func:`format_export_line` builds ``export NAME='value'`` for a validated
  name.

Values containing a NUL character are rejected because a NUL byte cannot be
represented in a POSIX shell word or environment variable.
"""

from __future__ import annotations

import re

__all__ = [
    "format_export_line",
    "is_valid_env_name",
    "shell_single_quote",
    "validate_env_name",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTE_REPLACEMENT = "'\"'\"'"


def is_valid_env_name(name: object) -> bool:
    """Return ``True`` when ``name`` is a strict POSIX variable name.

    Non-string inputs and empty strings return ``False`` instead of raising.
    """
    if not isinstance(name, str):
        return False
    return _NAME_RE.fullmatch(name) is not None


def validate_env_name(name: object) -> str:
    """Return ``name`` unchanged if it is a strict POSIX variable name.

    Raises:
        TypeError: if ``name`` is not a ``str``.
        ValueError: if ``name`` is empty or does not match
            ``[A-Za-z_][A-Za-z0-9_]*``.
    """
    if not isinstance(name, str):
        raise TypeError(f"environment variable name must be str, not {type(name).__name__}")
    if name == "":
        raise ValueError("environment variable name must not be empty")
    if _NAME_RE.fullmatch(name) is None:
        raise ValueError(f"invalid POSIX environment variable name: {name!r}")
    return name


def shell_single_quote(value: str) -> str:
    """Return ``value`` as one POSIX single-quoted shell word.

    Every ``'`` in ``value`` is rendered as ``'"'"'``: close the quote, emit a
    double-quoted single quote, then reopen, so the output round-trips through
    a POSIX shell unchanged.

    Raises:
        TypeError: if ``value`` is not a ``str``.
        ValueError: if ``value`` contains a NUL character.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be str, not {type(value).__name__}")
    if "\x00" in value:
        raise ValueError("value must not contain NUL characters")
    return "'" + value.replace("'", _QUOTE_REPLACEMENT) + "'"


def format_export_line(name: str, value: str) -> str:
    """Return a shell ``export`` line assigning ``value`` to ``name``.

    The name is validated with :func:`validate_env_name` and the value is quoted
    with :func:`shell_single_quote`; the same errors are raised.

    Example:
        ``format_export_line("GREETING", "it's")`` returns
        ``export GREETING='it'"'"'s'``.
    """
    validate_env_name(name)
    return f"export {name}={shell_single_quote(value)}"
