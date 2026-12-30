"""JSON Patch (RFC 6902) subset: ``add``, ``remove``, ``replace`` and ``test``.

``parse_patch`` validates a raw patch document (a list of operation objects)
into immutable :class:`PatchOperation` records.  ``apply_patch`` applies them
to a deep copy of the target document, so a failing operation never leaves a
partially patched result behind: either every operation succeeds and the new
document is returned, or :class:`JsonPatchError` is raised and the caller's
document is untouched.

Validation is deliberately stricter than the RFC:

* operation objects may only carry the members their ``op`` defines
  (unknown members are rejected rather than ignored);
* documents and values must be plain JSON data: ``None``, ``bool``, ``int``,
  finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys;
* the root document cannot be removed.

JSON Pointers (RFC 6901) must be empty or start with ``/``; ``~`` must be
followed by ``0`` or ``1``; array indices must be ``0`` or a decimal number
without leading zeros, and ``-`` (append) is only accepted by ``add``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_MEMBERS = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``tokens`` holds the decoded JSON Pointer reference tokens of ``path``.
    ``value`` is ``None`` for ``remove``; use ``op`` to tell it apart from an
    explicit JSON ``null``.
    """

    op: str
    path: str
    value: Any = None
    tokens: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"'op' must be one of {', '.join(SUPPORTED_OPS)}")
        try:
            tokens = parse_pointer(self.path)
        except JsonPatchError as exc:
            raise JsonPatchError(f"'path': {exc}") from None
        if self.op == "remove":
            if not tokens:
                raise JsonPatchError("cannot remove the root document")
            if self.value is not None:
                raise JsonPatchError("'remove' does not take a value")
        else:
            _check_json(self.value, "'value'")
        object.__setattr__(self, "tokens", tokens)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Decode a JSON Pointer into its reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def parse_patch(patch: object) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document and return its operations in order."""
    if isinstance(patch, (str, bytes, bytearray)) or not isinstance(patch, Sequence):
        raise JsonPatchError("patch must be a list of operation objects")
    return tuple(_parse_operation(index, raw) for index, raw in enumerate(patch))


def apply_patch(document: Any, patch: object) -> Any:
    """Apply ``patch`` to a copy of ``document`` and return the result.

    ``patch`` is a raw patch document; its entries may also be
    :class:`PatchOperation` instances, such as the output of
    :func:`parse_patch`.  The input document is never modified.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op}): {exc}") from None
    return result


def _parse_operation(index: int, raw: object) -> PatchOperation:
    where = f"operation {index}"
    if isinstance(raw, PatchOperation):
        return raw
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{where} must be an object")
    if not all(isinstance(key, str) for key in raw):
        raise JsonPatchError(f"{where} member names must be strings")
    op = raw.get("op")
    if not isinstance(op, str) or op not in _MEMBERS:
        raise JsonPatchError(f"{where} 'op' must be one of {', '.join(SUPPORTED_OPS)}")
    allowed = _MEMBERS[op]
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise JsonPatchError(f"{where} has unsupported members: {', '.join(unknown)}")
    missing = sorted(allowed - set(raw))
    if missing:
        raise JsonPatchError(f"{where} is missing members: {', '.join(missing)}")
    try:
        return PatchOperation(
            op=op, path=raw["path"], value=copy.deepcopy(raw.get("value"))
        )
    except JsonPatchError as exc:
        raise JsonPatchError(f"{where} {exc}") from None


def _check_json(value: Any, where: str) -> None:
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return
    if kind is float:
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} contains a non-finite number")
        return
    if kind is list:
        for item in value:
            _check_json(item, where)
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise JsonPatchError(f"{where} contains a non-string object key")
            _check_json(item, where)
        return
    raise JsonPatchError(f"{where} contains unsupported type {type(value).__name__}")


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    if not operation.tokens:
        if operation.op == "test":
            _require_equal(document, operation.value)
            return document
        return copy.deepcopy(operation.value)
    parent = _resolve(document, operation.tokens[:-1])
    key = operation.tokens[-1]
    if operation.op == "add":
        _add(parent, key, copy.deepcopy(operation.value))
    elif operation.op == "remove":
        _remove(parent, key)
    elif operation.op == "replace":
        _replace(parent, key, copy.deepcopy(operation.value))
    else:
        _require_equal(_get(parent, key), operation.value)
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    target = document
    for token in tokens:
        target = _get(target, token)
    return target


def _get(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot reference {token!r} inside a scalar value")


def _add(container: Any, token: str, value: Any) -> None:
    if isinstance(container, dict):
        container[token] = value
    elif isinstance(container, list):
        container.insert(_index(container, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {token!r} to a scalar value")


def _remove(container: Any, token: str) -> None:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        del container[token]
    elif isinstance(container, list):
        del container[_index(container, token, allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove {token!r} from a scalar value")


def _replace(container: Any, token: str, value: Any) -> None:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        container[token] = value
    elif isinstance(container, list):
        container[_index(container, token, allow_end=False)] = value
    else:
        raise JsonPatchError(f"cannot replace {token!r} in a scalar value")


def _index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if token == "-":
        if not allow_end:
            raise JsonPatchError("'-' is only valid for add")
        return len(array)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"{token!r} is not a valid array index")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} is out of range")
    return index


def _require_equal(actual: Any, expected: Any) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError("test failed: value does not match")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right
