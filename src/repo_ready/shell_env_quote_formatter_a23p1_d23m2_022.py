"""Format POSIX single-quoted ``export`` lines and validate variable names."""

from __future__ import annotations

import re
from typing import Mapping

__all__ = [
    "EnvFormatError",
    "validate_env_name",
    "quote_value",
    "format_export",
    "format_exports",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvFormatError(ValueError):
    """Raised for invalid variable names or values."""


def validate_env_name(name: str) -> str:
    """Return ``name`` if it is a strict POSIX name, else raise."""
    if not isinstance(name, str):
        raise EnvFormatError("variable name must be a string")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvFormatError(f"invalid POSIX variable name: {name!r}")
    return name


def quote_value(value: str) -> str:
    """Return ``value`` as a POSIX single-quoted shell word."""
    if not isinstance(value, str):
        raise EnvFormatError("value must be a string")
    if "\x00" in value:
        raise EnvFormatError("value must not contain NUL")
    return "'" + value.replace("'", "'\\''") + "'"


def format_export(name: str, value: str) -> str:
    """Return a single ``export NAME='value'`` line (no newline)."""
    return f"export {validate_env_name(name)}={quote_value(value)}"


def format_exports(env: Mapping[str, str]) -> str:
    """Return export lines sorted by name, each newline-terminated."""
    if not isinstance(env, Mapping):
        raise EnvFormatError("env must be a mapping")
    return "".join(format_export(k, env[k]) + "\n" for k in sorted(env, key=str))
