"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901. ``apply_patch`` never mutates its inputs: the
patch is applied to a validated deep copy of the document, so a failing
operation leaves the caller's document untouched (atomic rollback). The
operations run strictly in order and object members keep their insertion
order, so the same inputs always produce the same output.

Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MISSING",
    "MAX_DEPTH",
    "JsonPatchError",
    "InvalidInputError",
    "PatchApplicationError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
    "json_equal",
]

MAX_DEPTH: Final[int] = 256
_OPS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_OP_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
# A list index can never have more digits than this without being out of range.
_MAX_INDEX_DIGITS: Final[int] = 20


class _Missing:
    """Sentinel meaning 'no value given' (``None`` is a legitimate JSON value)."""

    _instance: _Missing | None = None

    def __new__(cls) -> _Missing:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidInputError(JsonPatchError):
    """A patch, pointer, value or document is malformed. Nothing was applied."""


class PatchApplicationError(JsonPatchError):
    """A well-formed operation could not be applied to the document."""

    def __init__(self, index: int, op: str, path: str, reason: str) -> None:
        self.index = index
        self.op = op
        self.path = path
        self.reason = reason
        super().__init__(f"operation {index} ({op} {path!r}): {reason}")


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    absent (``MISSING``) for ``remove``.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str:
            raise InvalidInputError(f"op must be a str, got {type(self.op).__name__}")
        if type(self.path) is not str:
            raise InvalidInputError(f"path must be a str, got {type(self.path).__name__}")
        if self.op not in _OPS:
            raise InvalidInputError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise InvalidInputError("remove must not carry a value")
        else:
            if self.value is MISSING:
                raise InvalidInputError(f"{self.op} requires a value")
            validate_json_value(self.value)


def validate_json_value(value: Any) -> None:
    """Raise ``InvalidInputError`` unless ``value`` is plain JSON data.

    Accepted: ``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list``
    and ``dict`` with ``str`` keys, nested at most ``MAX_DEPTH`` levels deep.
    Tuples, sets, NaN and infinities are rejected.
    """
    # Iterative walk: no recursion, so depth is bounded by MAX_DEPTH, not the stack.
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise InvalidInputError(f"JSON value nested deeper than {MAX_DEPTH} levels")
        kind = type(current)
        if current is None or kind is bool or kind is int or kind is str:
            continue
        if kind is float:
            if current != current or current in (float("inf"), float("-inf")):
                raise InvalidInputError("non-finite float is not JSON")
            continue
        if kind is list:
            stack.extend((item, depth + 1) for item in current)
            continue
        if kind is dict:
            for key, item in current.items():
                if type(key) is not str:
                    raise InvalidInputError(
                        f"object keys must be str, got {type(key).__name__}"
                    )
                stack.append((item, depth + 1))
            continue
        raise InvalidInputError(f"not a JSON value: {kind.__name__}")


def _clone(value: Any) -> Any:
    """Deep copy of already-validated JSON data."""
    if type(value) is dict:
        return {key: _clone(item) for key, item in value.items()}
    if type(value) is list:
        return [_clone(item) for item in value]
    return value


def json_equal(left: Any, right: Any) -> bool:
    """JSON equality: ``True`` is not ``1``, ``1`` equals ``1.0``, objects ignore order."""
    stack: list[tuple[Any, Any]] = [(left, right)]
    while stack:
        a, b = stack.pop()
        ka, kb = type(a), type(b)
        if ka is bool or kb is bool:
            if ka is not kb or a != b:
                return False
            continue
        if ka in (int, float) and kb in (int, float):
            if a != b:
                return False
            continue
        if ka is not kb:
            return False
        if ka is list:
            if len(a) != len(b):
                return False
            stack.extend(zip(a, b))
            continue
        if ka is dict:
            if a.keys() != b.keys():
                return False
            stack.extend((a[key], b[key]) for key in a)
            continue
        if a != b:
            return False
    return True


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.
    """
    if type(pointer) is not str:
        raise InvalidInputError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidInputError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if "~" in raw and not re.fullmatch(r"(?:[^~]|~[01])*", raw):
            raise InvalidInputError(f"invalid '~' escape in pointer {pointer!r}")
        # Order matters: '~1' must become '/' before '~0' becomes '~'.
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw JSON Patch (a list of operation objects)."""
    if type(patch) not in (list, tuple):
        raise InvalidInputError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for position, entry in enumerate(patch):
        if type(entry) is not dict:
            raise InvalidInputError(
                f"patch entry {position} must be an object, got {type(entry).__name__}"
            )
        if any(type(key) is not str for key in entry):
            raise InvalidInputError(f"patch entry {position} has non-str member names")
        unknown = set(entry) - _OP_KEYS
        if unknown:
            raise InvalidInputError(
                f"patch entry {position} has unsupported members: {sorted(unknown)}"
            )
        if "op" not in entry or "path" not in entry:
            raise InvalidInputError(f"patch entry {position} needs 'op' and 'path'")
        operations.append(
            PatchOperation(
                op=entry["op"],
                path=entry["path"],
                value=entry["value"] if "value" in entry else MISSING,
            )
        )
    return tuple(operations)


def _index(token: str, *, allow_end: bool, length: int) -> int:
    """Turn a list reference token into an index, or raise PatchApplicationError."""
    if not _INDEX_RE.fullmatch(token) or len(token) > _MAX_INDEX_DIGITS:
        raise _Fail(f"invalid array index {token!r}")
    position = int(token)
    limit = length if allow_end else length - 1
    if position > limit:
        raise _Fail(f"array index {position} out of range")
    return position


class _Fail(Exception):
    """Internal: an operation failed; converted to PatchApplicationError with context."""


def _walk(document: Any, tokens: tuple[str, ...]) -> Any:
    """Return the value addressed by ``tokens``."""
    current = document
    for token in tokens:
        if type(current) is dict:
            if token not in current:
                raise _Fail(f"member {token!r} does not exist")
            current = current[token]
        elif type(current) is list:
            current = current[_index(token, allow_end=False, length=len(current))]
        else:
            raise _Fail(f"cannot descend into {type(current).__name__} at {token!r}")
    return current


def _apply_one(document: Any, op: PatchOperation) -> Any:
    """Apply one validated operation; return the new root document."""
    tokens = parse_pointer(op.path)
    if op.op == "test":
        if not json_equal(_walk(document, tokens), op.value):
            raise _Fail("test value does not match")
        return document

    if not tokens:
        if op.op == "remove":
            raise _Fail("cannot remove the whole document")
        return _clone(op.value)  # add or replace of the root

    parent = _walk(document, tokens[:-1])
    key = tokens[-1]
    if type(parent) is dict:
        if op.op == "add":
            parent[key] = _clone(op.value)
        elif key not in parent:
            raise _Fail(f"member {key!r} does not exist")
        elif op.op == "remove":
            del parent[key]
        else:
            parent[key] = _clone(op.value)
    elif type(parent) is list:
        if op.op == "add":
            if key == "-":
                parent.append(_clone(op.value))
            else:
                parent.insert(
                    _index(key, allow_end=True, length=len(parent)),
                    _clone(op.value),
                )
        else:
            if key == "-":
                raise _Fail("'-' is only valid for add")
            position = _index(key, allow_end=False, length=len(parent))
            if op.op == "remove":
                del parent[position]
            else:
                parent[position] = _clone(op.value)
    else:
        raise _Fail(f"cannot modify inside {type(parent).__name__}")
    return document


def apply_patch(document: Any, patch: Any) -> Any:
    """Return a new document with ``patch`` applied; the inputs are not modified.

    Raises ``InvalidInputError`` for malformed input and
    ``PatchApplicationError`` (carrying the failing operation index) when an
    operation cannot be applied. On any error no partial result is returned.
    """
    validate_json_value(document)
    operations = parse_patch(patch)
    result = _clone(document)
    for position, op in enumerate(operations):
        try:
            result = _apply_one(result, op)
        except _Fail as failure:
            raise PatchApplicationError(position, op.op, op.path, str(failure)) from None
    return result
