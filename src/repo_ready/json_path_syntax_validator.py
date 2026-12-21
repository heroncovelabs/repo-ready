"""Strict SQLite/PostgreSQL JSON path syntax validator.

A valid path starts with the root ``$`` followed by zero or more steps:

* ``.key`` -- an object key made of letters, digits and ``_`` (not starting
  with a digit), or a double-quoted key ``."any text"`` where ``\\"`` and
  ``\\\\`` are the only escapes.
* ``[N]`` -- a non-negative array index written without leading zeros.
* ``[#]`` -- one past the last array element.
* ``[#-N]`` -- a negative array offset counted from the end (``N`` >= 1).

Anything else is rejected: whitespace, empty keys, leading zeros, wildcards,
unterminated brackets or quotes, and trailing text.  The module is pure
standard library and deterministic, suitable for a public repo or a private
repo and for Graded checks.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "JsonPathSyntaxError",
    "KeyStep",
    "IndexStep",
    "FromEndStep",
    "Step",
    "parse_json_path",
    "validate_json_path",
    "is_valid_json_path",
]

_KEY_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_DIGITS = frozenset("0123456789")
_KEY_CHARS = _KEY_START | _DIGITS


class JsonPathSyntaxError(ValueError):
    """Raised when a JSON path is malformed; ``position`` is a 0-based offset."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.message = message
        self.position = position


@dataclass(frozen=True)
class KeyStep:
    """Object member access."""

    key: str


@dataclass(frozen=True)
class IndexStep:
    """Absolute array index."""

    index: int


@dataclass(frozen=True)
class FromEndStep:
    """Array offset from the end: ``[#-N]`` has ``offset == N``; ``[#]`` has 0."""

    offset: int


Step = KeyStep | IndexStep | FromEndStep


def _parse_number(path: str, pos: int) -> tuple[int, int]:
    start = pos
    while pos < len(path) and path[pos] in _DIGITS:
        pos += 1
    digits = path[start:pos]
    if not digits:
        raise JsonPathSyntaxError("expected digits", start)
    if len(digits) > 1 and digits[0] == "0":
        raise JsonPathSyntaxError("leading zero in number", start)
    return int(digits), pos


def _parse_quoted(path: str, pos: int) -> tuple[str, int]:
    start = pos
    pos += 1
    out: list[str] = []
    while pos < len(path):
        ch = path[pos]
        if ch == '"':
            if not out:
                raise JsonPathSyntaxError("empty quoted key", start)
            return "".join(out), pos + 1
        if ch == "\\":
            pos += 1
            if pos >= len(path) or path[pos] not in ('"', "\\"):
                raise JsonPathSyntaxError("invalid escape", pos - 1)
            ch = path[pos]
        elif ord(ch) < 0x20:
            raise JsonPathSyntaxError("control character in key", pos)
        out.append(ch)
        pos += 1
    raise JsonPathSyntaxError("unterminated quoted key", start)


def _parse_bracket(path: str, pos: int) -> tuple[Step, int]:
    start = pos
    pos += 1
    if pos < len(path) and path[pos] == "#":
        pos += 1
        offset = 0
        if pos < len(path) and path[pos] == "-":
            offset, pos = _parse_number(path, pos + 1)
            if offset == 0:
                raise JsonPathSyntaxError("negative offset must be at least 1", pos - 1)
        step: Step = FromEndStep(offset)
    else:
        number, pos = _parse_number(path, pos)
        step = IndexStep(number)
    if pos >= len(path):
        raise JsonPathSyntaxError("unterminated bracket", start)
    if path[pos] != "]":
        raise JsonPathSyntaxError("invalid bracket", pos)
    return step, pos + 1


def parse_json_path(path: str) -> tuple[Step, ...]:
    """Parse ``path`` into steps, raising :class:`JsonPathSyntaxError` if invalid."""
    if not isinstance(path, str):
        raise TypeError("path must be a str")
    if not path.startswith("$"):
        raise JsonPathSyntaxError("path must start with '$'", 0)
    steps: list[Step] = []
    pos = 1
    while pos < len(path):
        ch = path[pos]
        if ch == ".":
            pos += 1
            if pos >= len(path):
                raise JsonPathSyntaxError("missing key after '.'", pos)
            if path[pos] == '"':
                key, pos = _parse_quoted(path, pos)
            elif path[pos] in _KEY_START:
                start = pos
                while pos < len(path) and path[pos] in _KEY_CHARS:
                    pos += 1
                key = path[start:pos]
            else:
                raise JsonPathSyntaxError("invalid key", pos)
            steps.append(KeyStep(key))
        elif ch == "[":
            step, pos = _parse_bracket(path, pos)
            steps.append(step)
        else:
            raise JsonPathSyntaxError("unexpected character", pos)
    return tuple(steps)


def validate_json_path(path: str) -> str | None:
    """Return ``None`` when ``path`` is valid, else a deterministic error message."""
    try:
        parse_json_path(path)
    except JsonPathSyntaxError as exc:
        return str(exc)
    return None


def is_valid_json_path(path: object) -> bool:
    """Return True only for a ``str`` that is a strictly valid JSON path."""
    return isinstance(path, str) and validate_json_path(path) is None
