"""Format POSIX single-quoted ``export`` lines and validate variable names.

Names must match the strict POSIX form ``[A-Za-z_][A-Za-z0-9_]*`` (ASCII only).
Values are wrapped in single quotes; embedded single quotes become ``'\\''``.
Invalid input raises :class:`ShellEnvError` (a ``ValueError``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ShellEnvError(ValueError):
    """Raised for an invalid variable name or value."""


def is_valid_posix_name(name: object) -> bool:
    """Return True if ``name`` is a strict POSIX variable name."""
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def validate_posix_name(name: object) -> str:
    """Return ``name`` if valid, otherwise raise :class:`ShellEnvError`."""
    if not isinstance(name, str):
        raise ShellEnvError(f"variable name must be str, got {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise ShellEnvError(f"invalid POSIX variable name: {name!r}")
    return name


def quote_value(value: object) -> str:
    """Return ``value`` as a POSIX single-quoted shell word."""
    if not isinstance(value, str):
        raise ShellEnvError(f"value must be str, got {type(value).__name__}")
    if "\x00" in value:
        raise ShellEnvError("value must not contain NUL characters")
    return "'" + value.replace("'", "'\\''") + "'"


def format_export(name: str, value: str) -> str:
    """Return one ``export NAME='value'`` line (no trailing newline)."""
    return f"export {validate_posix_name(name)}={quote_value(value)}"


def format_exports(env: Mapping[str, str]) -> str:
    """Return export lines sorted by name, each newline-terminated.

    An empty mapping yields an empty string.
    """
    if not isinstance(env, Mapping):
        raise ShellEnvError(f"env must be a mapping, got {type(env).__name__}")
    lines = [format_export(name, env[name]) for name in sorted(env, key=_sort_key)]
    return "".join(line + "\n" for line in lines)


def _sort_key(name: object) -> str:
    return validate_posix_name(name)
