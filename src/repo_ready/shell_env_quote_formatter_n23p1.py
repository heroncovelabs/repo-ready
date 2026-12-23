"""Format shell-safe POSIX ``export`` lines for environment variables.

Values are wrapped in POSIX single quotes, which the shell reads literally:
no expansion, globbing or word splitting happens inside them.  An embedded
single quote is written as ``'\\''`` (close quote, escaped quote, reopen quote).
Names must match the strict POSIX portable character set
``[A-Za-z_][A-Za-z0-9_]*``.

Invalid input raises :class:`ShellEnvQuoteError`, a :class:`ValueError`
subclass.  Output is deterministic: :func:`format_export_lines` sorts by name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SINGLE_QUOTE = "'"
_ESCAPED_SINGLE_QUOTE = "'\\''"


class ShellEnvQuoteError(ValueError):
    """Raised for non-string, non-POSIX or otherwise unrepresentable input."""


def is_valid_shell_name(name: object) -> bool:
    """Return True when ``name`` is a strict POSIX variable name."""
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def validate_shell_name(name: object) -> str:
    """Return ``name`` unchanged if it is a strict POSIX variable name.

    Raises :class:`ShellEnvQuoteError` otherwise.
    """
    if not isinstance(name, str):
        raise ShellEnvQuoteError(
            f"variable name must be a string, not {type(name).__name__}"
        )
    if _NAME_RE.fullmatch(name) is None:
        raise ShellEnvQuoteError(f"invalid POSIX variable name: {name!r}")
    return name


def shell_single_quote(value: object) -> str:
    """Return ``value`` wrapped in POSIX single quotes.

    Raises :class:`ShellEnvQuoteError` for non-strings, NUL characters (which
    cannot appear in a shell word) and strings that are not valid Unicode
    (such as lone surrogates).
    """
    if not isinstance(value, str):
        raise ShellEnvQuoteError(
            f"value must be a string, not {type(value).__name__}"
        )
    if "\x00" in value:
        raise ShellEnvQuoteError("value must not contain NUL characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ShellEnvQuoteError("value is not valid Unicode text") from exc
    escaped = value.replace(_SINGLE_QUOTE, _ESCAPED_SINGLE_QUOTE)
    return f"{_SINGLE_QUOTE}{escaped}{_SINGLE_QUOTE}"


def format_export_line(name: object, value: object) -> str:
    """Return a shell-safe ``export NAME='value'`` line."""
    return f"export {validate_shell_name(name)}={shell_single_quote(value)}"


def format_export_lines(env: Mapping[object, object]) -> tuple[str, ...]:
    """Return one ``export`` line per entry of ``env``, sorted by name.

    Every name is validated and every value is quoted; any invalid entry
    raises :class:`ShellEnvQuoteError` before anything is returned.
    """
    if not isinstance(env, Mapping):
        raise ShellEnvQuoteError(
            f"env must be a mapping, not {type(env).__name__}"
        )
    checked = {validate_shell_name(name): value for name, value in env.items()}
    return tuple(
        format_export_line(name, checked[name]) for name in sorted(checked)
    )
