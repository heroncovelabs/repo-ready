"""Apply a subset of RFC 6902 JSON Patch (variant d28f-163).

Supported operations are ``add``, ``remove``, ``replace`` and ``test``.
Paths are RFC 6901 JSON Pointers: ``""`` is the whole document, ``~1``
decodes to ``/`` and ``~0`` to ``~``.

Patches are atomic: :func:`apply_patch` works on a deep copy of the
document, so when any operation fails the caller's document is left
untouched and a :class:`JsonPatchError` names the failing operation.

Validation is strict:

* documents and values must be JSON-compatible (``None``, ``bool``,
  ``int``, finite ``float``, ``str``, ``list`` and ``dict`` with ``str``
  keys);
* each operation must be a mapping with exactly the members its ``op``
  needs (``op``, ``path`` and, for ``add``/``replace``/``test``,
  ``value``);
* array indices must be canonical decimal integers (no sign, no leading
  zeros); ``-`` is accepted only by ``add`` and means "append".

``test`` compares values by JSON semantics: ``1`` equals ``1.0`` but
``true`` does not equal ``1``, and object member order is irrelevant.

Only the Python standard library is used; results are deterministic.
"""

import copy
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OPERATIONS",
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_patch",
    "parse_pointer",
]

OPERATIONS = frozenset({"add", "remove", "replace", "test"})

_MEMBERS = {
    "add": frozenset({"op", "path", "value"}),
    "remove": frozenset({"op", "path"}),
    "replace": frozenset({"op", "path", "value"}),
    "test": frozenset({"op", "path", "value"}),
}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """A validated patch operation; ``value`` is ``None`` for ``remove``."""

    op: str
    path: str
    value: Any = None


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into its decoded reference tokens."""
    if not isinstance(path, str):
        raise JsonPatchError(f"path must be a string, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {path!r}")
    tokens = []
    for raw in path[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPatchError(f"invalid escape in path: {path!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def parse_patch(patch: Iterable[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate raw patch records and return them as :class:`PatchOperation`."""
    if isinstance(patch, (str, bytes, Mapping)) or not isinstance(patch, Iterable):
        raise JsonPatchError("patch must be a sequence of operation objects")
    operations = []
    for index, record in enumerate(patch):
        if not isinstance(record, Mapping):
            raise JsonPatchError("operation must be an object", index)
        op = record.get("op")
        if not isinstance(op, str) or op not in OPERATIONS:
            raise JsonPatchError(f"unsupported op {op!r}", index)
        keys = set(record)
        missing = sorted(_MEMBERS[op] - keys)
        if missing:
            raise JsonPatchError(f"{op!r} is missing {', '.join(missing)}", index)
        extra = sorted(map(str, keys - _MEMBERS[op]))
        if extra:
            raise JsonPatchError(f"{op!r} has unexpected members {', '.join(extra)}", index)
        path = record["path"]
        try:
            parse_pointer(path)
            value = record.get("value")
            _check_json(value)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
        operations.append(PatchOperation(op=op, path=path, value=value))
    return tuple(operations)


def apply_patch(document: Any, patch: Iterable[Mapping[str, Any]]) -> Any:
    """Return a patched copy of ``document``; the input is never modified.

    All operations succeed or none take effect: on the first failure a
    :class:`JsonPatchError` is raised and the original document is intact.
    """
    _check_json(document)
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_one(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _apply_one(document: Any, operation: PatchOperation) -> Any:
    tokens = parse_pointer(operation.path)
    value = copy.deepcopy(operation.value)
    if operation.op == "test":
        if not _json_equal(_resolve(document, tokens), value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if not tokens:
        if operation.op == "remove":
            raise JsonPatchError("cannot remove the whole document")
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if operation.op != "add" and key not in parent:
            raise JsonPatchError(f"path not found: {operation.path!r}")
        if operation.op == "remove":
            del parent[key]
        else:
            parent[key] = value
    elif isinstance(parent, list):
        if operation.op == "add":
            if key == "-":
                parent.append(value)
            else:
                parent.insert(_array_index(parent, key, allow_end=True), value)
        elif operation.op == "remove":
            del parent[_array_index(parent, key)]
        else:
            parent[_array_index(parent, key)] = value
    else:
        raise JsonPatchError(f"cannot address into a scalar at {operation.path!r}")
    return document


def _resolve(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for depth, token in enumerate(tokens):
        where = "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens[: depth + 1])
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path not found: {where!r}")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(current, token)]
        else:
            raise JsonPatchError(f"cannot address into a scalar at {where!r}")
    return current


def _array_index(array: list[Any], token: str, *, allow_end: bool = False) -> int:
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _check_json(value: Any) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"non-finite number {value!r} is not JSON")
        return
    if isinstance(value, list):
        for item in value:
            _check_json(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"object keys must be strings, got {key!r}")
            _check_json(item)
        return
    raise JsonPatchError(f"{type(value).__name__} is not a JSON value")


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right
