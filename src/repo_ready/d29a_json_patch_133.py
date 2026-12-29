"""RFC 6902 JSON Patch subset with RFC 6901 pointers and atomic application.

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.  The
``move`` and ``copy`` operations are rejected as unsupported.

Public API
----------
``parse_pointer(pointer)``
    Split an RFC 6901 JSON Pointer into unescaped reference tokens.
``PatchOperation``
    Frozen, validated record of one patch operation.
``parse_patch(records)``
    Validate a sequence of raw operation mappings into ``PatchOperation``
    objects.
``apply_patch(document, patch)``
    Apply a patch and return the new document.  Operations are applied in
    order to a private deep copy; the caller's document is never mutated, and
    if any operation fails the copy is discarded, so the failure leaves no
    partial result behind (atomic rollback).
``json_equal(left, right)``
    JSON-semantics equality used by ``test``: ``true`` never equals ``1``,
    ``1`` equals ``1.0`` and object member order is ignored.

Values are JSON values: ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys.  Tuples, sets, non-finite
floats and anything nested deeper than :data:`MAX_DEPTH` are rejected.
Array indices must be canonical decimal integers (no sign, no leading zeros)
and ``-`` is accepted only as the end-of-array index for ``add``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "JsonPatchError",
    "InvalidPatchError",
    "PatchApplicationError",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

JsonValue = Union[None, bool, int, float, str, list, dict]

MAX_DEPTH = 512
SUPPORTED_OPS = ("add", "remove", "replace", "test")
_OPS_WITH_VALUE = frozenset({"add", "replace", "test"})
_OPS_ALLOWED_KEYS = {
    "add": frozenset({"op", "path", "value"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
}
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JsonPatchError):
    """A pointer, operation record, value or document is malformed."""


class PatchApplicationError(JsonPatchError):
    """A well-formed operation could not be applied to the document.

    ``index`` is the zero-based position of the failing operation, or ``None``
    when the failure happened outside a patch run.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.index = index


# ---------------------------------------------------------------------------
# JSON value validation and equality
# ---------------------------------------------------------------------------


def validate_json_value(value: Any, *, name: str = "value") -> None:
    """Raise :class:`InvalidPatchError` unless ``value`` is a JSON value.

    The check is iterative, so cyclic or very deep structures are rejected by
    the depth limit instead of exhausting the interpreter stack.
    """
    stack: list[tuple[Any, int, str]] = [(value, 0, name)]
    while stack:
        item, depth, where = stack.pop()
        if item is None or isinstance(item, (bool, str)):
            continue
        if isinstance(item, int):
            continue  # Python ints are exact; never converted here.
        if isinstance(item, float):
            if not math.isfinite(item):
                raise InvalidPatchError(f"{where} must be a finite number")
            continue
        if isinstance(item, (list, dict)):
            if depth + 1 > MAX_DEPTH:
                raise InvalidPatchError(f"{where} nests deeper than {MAX_DEPTH}")
            if isinstance(item, list):
                for pos, child in enumerate(item):
                    stack.append((child, depth + 1, f"{where}[{pos}]"))
            else:
                for key, child in item.items():
                    if not isinstance(key, str):
                        raise InvalidPatchError(f"{where} has a non-string key")
                    stack.append((child, depth + 1, f"{where}.{key}"))
            continue
        raise InvalidPatchError(
            f"{where} has unsupported type {type(item).__name__}"
        )


def _copy_json(value: JsonValue) -> JsonValue:
    """Deep-copy an already validated JSON value."""
    return copy.deepcopy(value)


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values with JSON semantics.

    Booleans are distinct from numbers, ``int`` and ``float`` compare by
    numeric value, arrays are ordered and objects are unordered.  Both inputs
    must be valid JSON values.
    """
    validate_json_value(left, name="left")
    validate_json_value(right, name="right")
    stack: list[tuple[Any, Any]] = [(left, right)]
    while stack:
        a, b = stack.pop()
        if isinstance(a, bool) or isinstance(b, bool):
            if not (isinstance(a, bool) and isinstance(b, bool) and a is b):
                return False
            continue
        if a is None or b is None:
            if a is not b:
                return False
            continue
        if isinstance(a, str) or isinstance(b, str):
            if not (isinstance(a, str) and isinstance(b, str) and a == b):
                return False
            continue
        if isinstance(a, (int, float)) or isinstance(b, (int, float)):
            if not (
                isinstance(a, (int, float))
                and isinstance(b, (int, float))
                and a == b
            ):
                return False
            continue
        if isinstance(a, list) or isinstance(b, list):
            if not (isinstance(a, list) and isinstance(b, list)):
                return False
            if len(a) != len(b):
                return False
            stack.extend(zip(a, b))
            continue
        # Both are dicts (validated above).
        if set(a.keys()) != set(b.keys()):
            return False
        stack.extend((a[k], b[k]) for k in a)
    return True


# ---------------------------------------------------------------------------
# JSON Pointer
# ---------------------------------------------------------------------------


def parse_pointer(pointer: Any) -> tuple[str, ...]:
    """Return the unescaped reference tokens of an RFC 6901 pointer.

    ``""`` addresses the whole document and yields ``()``.  Any other pointer
    must start with ``/``; ``~`` may only appear as ``~0`` or ``~1``.
    """
    if not isinstance(pointer, str):
        raise InvalidPatchError("pointer must be a str")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise InvalidPatchError(f"pointer {pointer!r} must start with '/'")
    tokens: list[str] = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE.search(raw):
            raise InvalidPatchError(f"pointer {pointer!r} has an invalid '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def _array_index(token: str, *, allow_end: bool, length: int) -> int:
    """Return the integer index named by ``token`` within an array.

    With ``allow_end`` the token ``-`` is accepted and yields ``length``.
    """
    if token == "-" and allow_end:
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchApplicationError(f"{token!r} is not a valid array index")
    return int(token)


# ---------------------------------------------------------------------------
# Operation records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is meaningful for ``add``, ``replace`` and ``test`` and is
    ``None`` for ``remove``.
    """

    op: str
    path: str
    value: JsonValue = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise InvalidPatchError(
                f"unsupported op {self.op!r}; expected one of {', '.join(SUPPORTED_OPS)}"
            )
        if not isinstance(self.path, str):
            raise InvalidPatchError("path must be a str")
        parse_pointer(self.path)
        if self.op in _OPS_WITH_VALUE:
            validate_json_value(self.value)
        elif self.value is not None:
            raise InvalidPatchError("remove operations must not carry a value")


def _parse_record(index: int, record: Any) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(record, Mapping):
        raise InvalidPatchError(f"{where} must be a mapping")
    for key in record:
        if not isinstance(key, str):
            raise InvalidPatchError(f"{where} has a non-string member name")
    if "op" not in record:
        raise InvalidPatchError(f"{where} is missing 'op'")
    if "path" not in record:
        raise InvalidPatchError(f"{where} is missing 'path'")
    op = record["op"]
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise InvalidPatchError(f"{where} has unsupported op {op!r}")
    unknown = set(record) - _OPS_ALLOWED_KEYS[op]
    if unknown:
        raise InvalidPatchError(
            f"{where} has unexpected member(s): {', '.join(sorted(unknown))}"
        )
    if op in _OPS_WITH_VALUE and "value" not in record:
        raise InvalidPatchError(f"{where} ({op}) is missing 'value'")
    try:
        return PatchOperation(
            op=op,
            path=record["path"],
            value=record.get("value"),
        )
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"{where}: {exc}") from None


def parse_patch(records: Any) -> tuple[PatchOperation, ...]:
    """Validate raw operation mappings and return them as ``PatchOperation``.

    ``records`` must be a list or tuple.  Strings, mappings and other
    sequences are rejected.
    """
    if not isinstance(records, (list, tuple)):
        raise InvalidPatchError("patch must be a list of operations")
    return tuple(_parse_record(i, rec) for i, rec in enumerate(records))


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------


def _locate(document: Any, tokens: Sequence[str]) -> Any:
    """Return the value addressed by ``tokens``; raise if it is absent."""
    current = document
    for depth, token in enumerate(tokens):
        if isinstance(current, dict):
            if token not in current:
                raise PatchApplicationError(
                    f"path {_join(tokens[: depth + 1])} does not exist"
                )
            current = current[token]
        elif isinstance(current, list):
            idx = _array_index(token, allow_end=False, length=len(current))
            if idx >= len(current):
                raise PatchApplicationError(
                    f"path {_join(tokens[: depth + 1])} does not exist"
                )
            current = current[idx]
        else:
            raise PatchApplicationError(
                f"path {_join(tokens[:depth])} is a scalar and has no children"
            )
    return current


def _join(tokens: Sequence[str]) -> str:
    return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens) or "''"


def _apply_one(document: JsonValue, op: PatchOperation) -> JsonValue:
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise PatchApplicationError("cannot remove the whole document")
        if op.op == "test":
            if not json_equal(document, op.value):
                raise PatchApplicationError("test failed at ''")
            return document
        return _copy_json(op.value)  # add / replace of the root

    if op.op == "test":
        target = _locate(document, tokens)
        if not json_equal(target, op.value):
            raise PatchApplicationError(f"test failed at {_join(tokens)}")
        return document

    parent = _locate(document, tokens[:-1])
    key = tokens[-1]
    if not isinstance(parent, (dict, list)):
        raise PatchApplicationError(
            f"parent of {_join(tokens)} is a scalar and has no children"
        )

    if isinstance(parent, dict):
        if op.op == "add":
            parent[key] = _copy_json(op.value)
        elif key not in parent:
            raise PatchApplicationError(f"path {_join(tokens)} does not exist")
        elif op.op == "replace":
            parent[key] = _copy_json(op.value)
        else:  # remove
            del parent[key]
        return document

    # parent is a list
    if op.op == "add":
        idx = _array_index(key, allow_end=True, length=len(parent))
        if idx > len(parent):
            raise PatchApplicationError(f"index {key} is beyond the array end")
        parent.insert(idx, _copy_json(op.value))
    else:
        idx = _array_index(key, allow_end=False, length=len(parent))
        if idx >= len(parent):
            raise PatchApplicationError(f"index {key} is out of range")
        if op.op == "replace":
            parent[idx] = _copy_json(op.value)
        else:  # remove
            del parent[idx]
    return document


def apply_patch(document: Any, patch: Any) -> JsonValue:
    """Apply ``patch`` to ``document`` and return the resulting document.

    The input document is left untouched.  Operations run in order against a
    private copy; on any failure :class:`PatchApplicationError` is raised with
    the failing operation's ``index`` and no partial result is returned.
    Malformed input raises :class:`InvalidPatchError` before anything runs.
    """
    validate_json_value(document, name="document")
    operations = parse_patch(patch)
    result: JsonValue = _copy_json(document)
    for index, op in enumerate(operations):
        try:
            result = _apply_one(result, op)
        except PatchApplicationError as exc:
            raise PatchApplicationError(
                f"operation {index} ({op.op} {op.path!r}) failed: {exc}",
                index=index,
            ) from None
    return result
