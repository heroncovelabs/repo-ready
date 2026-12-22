"""Shell-safe formatting of POSIX ``export`` lines for environment variables.

``quote_value`` wraps a string in POSIX single quotes, so the shell treats the
result literally: no parameter expansion, command substitution, globbing or
word splitting happens inside the quotes.  A single quote inside the value is
written as ``'"'"'`` (close the quote, emit a double-quoted quote, reopen).

``validate_name`` enforces the strict POSIX variable-name grammar: an ASCII
letter or underscore followed by ASCII letters, digits or underscores.  Names
are never normalised; an invalid name is rejected with :class:`ValueError`.

``format_export_line`` and ``format_export_lines`` combine the two.  Output is
deterministic: multi-variable output is sorted by name and every line ends with
a newline.  Values containing NUL bytes cannot be represented in a shell
environment and are rejected.  Nothing here touches the environment, the
filesystem or a shell.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

__all__ = [
    "format_export_line",
    "format_export_lines",
    "is_valid_name",
    "quote_value",
    "validate_name",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SINGLE_QUOTE_ESCAPE = "'\"'\"'"


def is_valid_name(name: str) -> bool:
    """Return ``True`` when ``name`` is a strict POSIX variable name.

    Non-string input returns ``False`` rather than raising, so callers can use
    this as a plain predicate.
    """
    if not isinstance(name, str):
        return False
    return _NAME_RE.fullmatch(name) is not None


def validate_name(name: str) -> str:
    """Return ``name`` unchanged if it is a strict POSIX variable name.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    strings that are not valid names (empty, leading digit, or containing any
    character outside ASCII letters, digits and underscore).
    """
    if not isinstance(name, str):
        raise TypeError(f"variable name must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid POSIX variable name: {name!r}")
    return name


def quote_value(value: str) -> str:
    """Return ``value`` wrapped in POSIX single quotes.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` if
    the value contains a NUL character, which no shell environment can hold.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be str, not {type(value).__name__}")
    if "\x00" in value:
        raise ValueError("value must not contain NUL characters")
    return "'" + value.replace("'", _SINGLE_QUOTE_ESCAPE) + "'"


def format_export_line(name: str, value: str) -> str:
    """Return a single ``export NAME='value'`` line terminated by a newline."""
    return f"export {validate_name(name)}={quote_value(value)}\n"


def format_export_lines(variables: Mapping[str, str] | Iterable[tuple[str, str]]) -> str:
    """Return one ``export`` line per variable, sorted by name.

    ``variables`` may be a mapping or an iterable of ``(name, value)`` pairs.
    Every name and value is validated.  Duplicate names raise
    :class:`ValueError` instead of silently keeping one of the values.  An
    empty input returns an empty string.
    """
    pairs = list(variables.items()) if isinstance(variables, Mapping) else list(variables)

    seen: set[str] = set()
    for name, _ in pairs:
        validate_name(name)
        if name in seen:
            raise ValueError(f"duplicate variable name: {name!r}")
        seen.add(name)

    return "".join(format_export_line(name, value) for name, value in sorted(pairs))
