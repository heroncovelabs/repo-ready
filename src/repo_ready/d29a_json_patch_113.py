"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are RFC 6901 JSON Pointers.  ``apply_patch`` never mutates its inputs:
the document is validated and copied first, every operation runs against that
private copy, and only a fully successful run returns the result.  If any
operation fails the copy is discarded, so the caller's document is unchanged
(atomic rollback).

Documents and patch values are restricted to strict JSON data: ``dict`` with
``str`` keys, ``list``, ``str``, ``int`` (not ``bool``), finite ``float``,
``bool`` and ``None``.  Subclasses and other Python types are rejected rather
than coerced.  Nesting deeper than :data:`MAX_DEPTH` is rejected, which also
stops cyclic structures.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "InvalidPatchError",
    "PatchApplicationError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_pointer",
]

MAX_DEPTH: Final[int] = 256
OPERATIONS: Final[tuple[str, ...]] = ("add", "remove", "replace", "test")

# Longest array index accepted; longer digit strings cannot address a real
# element and are rejected before conversion (avoids huge-int conversion).
_MAX_INDEX_DIGITS: Final[int] = 18
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE: Final[re.Pattern[str]] = re.compile(r"~(?![01])")


class _Missing:
    """Sentinel type meaning "no value was given" (``None`` is valid JSON)."""

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Final[Any] = _Missing()

class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A patch, operation, pointer or document is malformed."""


class PatchApplicationError(JsonPatchError):
    """A well-formed operation could not be applied to the document.

    ``index`` is the zero-based position of the failing operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


# ---------------------------------------------------------------------------
# Validation and copying of JSON data
# ---------------------------------------------------------------------------


def _check_json(value: Any, what: str, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise InvalidPatchError(f"{what}: nesting deeper than {MAX_DEPTH} levels")
    kind = type(value)
    if value is None or kind is bool or kind is str:
        return
    if kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise InvalidPatchError(f"{what}: non-finite float is not JSON")
        return
    if kind is list:
        for item in value:
            _check_json(item, what, depth + 1)
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise InvalidPatchError(
                    f"{what}: object keys must be str, got {type(key).__name__}"
                )
            _check_json(item, what, depth + 1)
        return
    raise InvalidPatchError(f"{what}: unsupported type {kind.__name__}")


def _clone(value: Any) -> Any:
    """Deep-copy already validated JSON data."""
    kind = type(value)
    if kind is list:
        return [_clone(item) for item in value]
    if kind is dict:
        return {key: _clone(item) for key, item in value.items()}
    return value


def _category(value: Any) -> str:
    kind = type(value)
    if value is None:
        return "null"
    if kind is bool:
        return "bool"
    if kind is int or kind is float:
        return "number"
    if kind is str:
        return "string"
    if kind is list:
        return "array"
    return "object"


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values the way RFC 6902 ``test`` does.

    Numbers compare by numeric value (``1 == 1.0``); booleans never equal
    numbers (``True`` is not ``1``); arrays are ordered; objects are unordered.
    Both arguments must be strict JSON data (see module docstring).
    """
    _check_json(left, "left")
    _check_json(right, "right")
    return _json_equal(left, right)


def _json_equal(left: Any, right: Any) -> bool:
    cat = _category(left)
    if cat != _category(right):
        return False
    if cat == "array":
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if cat == "object":
        if left.keys() != right.keys():
            return False
        return all(_json_equal(left[key], right[key]) for key in left)
    return left == right


# ---------------------------------------------------------------------------
# JSON Pointer handling
# ---------------------------------------------------------------------------


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` addresses the whole document and yields ``()``.  Any other pointer
    must start with ``/``.  ``~1`` decodes to ``/`` and ``~0`` to ``~``; a
    ``~`` followed by anything else is an error.
    """
    if type(pointer) is not str:
        raise InvalidPatchError(
            f"path must be str, got {type(pointer).__name__}"
        )
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise InvalidPatchError(f"invalid '~' escape in path {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _parse_index(token: str, *, allow_dash: bool) -> int | None:
    """Return the array index for ``token``; ``None`` means ``-`` (append)."""
    if token == "-" and allow_dash:
        return None
    if len(token) > _MAX_INDEX_DIGITS or not _INDEX_RE.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r}")
    return int(token)


def _lookup(container: Any, token: str) -> Any:
    if type(container) is dict:
        if token not in container:
            raise PatchApplicationError(f"member {token!r} does not exist")
        return container[token]
    if type(container) is list:
        index = _parse_index(token, allow_dash=False)
        assert index is not None
        if index >= len(container):
            raise PatchApplicationError(f"array index {index} out of range")
        return container[index]
    raise PatchApplicationError(
        f"cannot descend into {_category(container)} with {token!r}"
    )


def _resolve(root: Any, tokens: Sequence[str]) -> Any:
    node = root
    for token in tokens:
        node = _lookup(node, token)
    return node


# ---------------------------------------------------------------------------
# Patch operations
# ---------------------------------------------------------------------------

_ALLOWED_KEYS: Final[dict[str, frozenset[str]]] = {
    "add": frozenset({"op", "path", "value"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
}


@dataclass(frozen=True)
class PatchOperation:
    """One validated RFC 6902 operation.

    ``value`` is required for ``add``, ``replace`` and ``test`` and must be
    absent (:data:`MISSING`) for ``remove``.  The value is deep-copied on
    construction, so later changes to the caller's object do not affect it.
    """

    op: str
    path: str
    value: Any = MISSING

    def __post_init__(self) -> None:
        if type(self.op) is not str:
            raise InvalidPatchError(
                f"op must be str, got {type(self.op).__name__}"
            )
        if self.op not in OPERATIONS:
            raise InvalidPatchError(f"unsupported op {self.op!r}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not MISSING:
                raise InvalidPatchError("remove must not carry a value")
            return
        if self.value is MISSING:
            raise InvalidPatchError(f"{self.op} requires a value")
        _check_json(self.value, f"{self.op} value")
        object.__setattr__(self, "value", _clone(self.value))

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> PatchOperation:
        """Build an operation from a JSON-style object such as ``{"op": ...}``."""
        if type(record) is not dict:
            raise InvalidPatchError(
                f"operation must be a dict, got {type(record).__name__}"
            )
        for key in record:
            if type(key) is not str:
                raise InvalidPatchError(
                    f"operation keys must be str, got {type(key).__name__}"
                )
        op = record.get("op", MISSING)
        if op is MISSING:
            raise InvalidPatchError("operation is missing 'op'")
        if type(op) is not str:
            raise InvalidPatchError(f"op must be str, got {type(op).__name__}")
        if op not in _ALLOWED_KEYS:
            raise InvalidPatchError(f"unsupported op {op!r}")
        unknown = set(record) - _ALLOWED_KEYS[op]
        if unknown:
            raise InvalidPatchError(
                f"{op} operation has unexpected members {sorted(unknown)!r}"
            )
        if "path" not in record:
            raise InvalidPatchError(f"{op} operation is missing 'path'")
        value = record.get("value", MISSING)
        return cls(op=op, path=record["path"], value=value)


def _coerce(item: Any, index: int) -> PatchOperation:
    if isinstance(item, PatchOperation):
        return item
    try:
        return PatchOperation.from_mapping(item)
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"patch[{index}]: {exc}") from exc


def _apply_one(root: Any, op: PatchOperation) -> Any:
    """Apply one operation to ``root`` (a private copy) and return the new root."""
    tokens = parse_pointer(op.path)

    if op.op == "test":
        actual = _resolve(root, tokens)
        if not _json_equal(actual, op.value):
            raise PatchApplicationError(f"test failed at {op.path!r}")
        return root

    if not tokens:
        # Whole-document target: add and replace swap the root; remove has no
        # meaningful result, so it is refused instead of guessed.
        if op.op == "remove":
            raise PatchApplicationError("cannot remove the whole document")
        return _clone(op.value)

    parent = _resolve(root, tokens[:-1])
    key = tokens[-1]

    if type(parent) is dict:
        if op.op == "add":
            parent[key] = _clone(op.value)
        elif op.op == "replace":
            if key not in parent:
                raise PatchApplicationError(f"member {key!r} does not exist")
            parent[key] = _clone(op.value)
        else:  # remove
            if key not in parent:
                raise PatchApplicationError(f"member {key!r} does not exist")
            del parent[key]
        return root

    if type(parent) is list:
        if op.op == "add":
            index = _parse_index(key, allow_dash=True)
            if index is None:
                parent.append(_clone(op.value))
            elif index > len(parent):
                raise PatchApplicationError(f"array index {index} out of range")
            else:
                parent.insert(index, _clone(op.value))
            return root
        index = _parse_index(key, allow_dash=False)
        assert index is not None
        if index >= len(parent):
            raise PatchApplicationError(f"array index {index} out of range")
        if op.op == "replace":
            parent[index] = _clone(op.value)
        else:  # remove
            del parent[index]
        return root

    raise PatchApplicationError(
        f"cannot modify inside {_category(parent)} at {op.path!r}"
    )


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    ``patch`` must be a list or tuple whose items are :class:`PatchOperation`
    instances or JSON-style dicts.  Every operation is validated before any
    runs.  The input ``document`` is never modified; on any failure the
    partially patched copy is discarded and an error is raised.

    Raises :class:`InvalidPatchError` for malformed input and
    :class:`PatchApplicationError` (with ``index`` set) when an operation
    cannot be applied.
    """
    if type(patch) not in (list, tuple):
        raise InvalidPatchError(
            f"patch must be a list of operations, got {type(patch).__name__}"
        )
    _check_json(document, "document")
    operations = [_coerce(item, i) for i, item in enumerate(patch)]

    result = _clone(document)  # private working copy; discarded on failure
    for index, op in enumerate(operations):
        try:
            result = _apply_one(result, op)
        except PatchApplicationError as exc:
            raise PatchApplicationError(
                f"operation {index} ({op.op} {op.path!r}): {exc}", index=index
            ) from exc
    return result
