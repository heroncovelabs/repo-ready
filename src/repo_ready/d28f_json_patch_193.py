"""RFC 6902 JSON Patch subset (variant d28f-193): ``add``, ``remove``, ``replace``, ``test``.

Patches are validated in full before anything is applied, and operations are
applied to a deep copy of the target document.  If any operation fails the
copy is discarded and the caller's document is left untouched, so a patch
either applies completely or not at all.

Documents and values must be JSON-compatible: ``None``, ``bool``, ``int``,
finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.  Paths are
RFC 6901 JSON Pointers.  Unknown operation members are rejected rather than
ignored so that typos such as ``"vaule"`` surface as errors.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_VALUE_OPS = frozenset({"add", "replace", "test"})


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``index`` is the position of the offending operation in the patch, or
    ``None`` when the error is not tied to a single operation.
    """

    def __init__(self, message: str, index: int | None = None) -> None:
        prefix = f"operation {index}: " if index is not None else ""
        super().__init__(prefix + message)
        self.index = index


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation.

    ``value`` is only meaningful for ``add``, ``replace`` and ``test``; it is
    ``None`` for ``remove``.
    """

    op: str
    path: str
    value: Any = None

    @property
    def tokens(self) -> tuple[str, ...]:
        """Return the decoded reference tokens of ``path``."""
        return parse_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into decoded reference tokens.

    The empty string refers to the whole document and yields ``()``.  Raises
    ``TypeError`` for non-strings and ``JsonPatchError`` for pointers that do
    not start with ``/`` or contain an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError("pointer must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape_token(raw))
    return tuple(tokens)


def parse_patch(patch: Sequence[Mapping[str, Any]]) -> tuple[PatchOperation, ...]:
    """Validate ``patch`` and return it as a tuple of :class:`PatchOperation`.

    An empty patch is valid and yields ``()``.  Each operation must be a
    mapping with a supported ``op``, a string ``path``, a JSON-compatible
    ``value`` where the operation requires one, and no other members.
    """
    if isinstance(patch, (str, bytes)) or not isinstance(patch, Sequence):
        raise TypeError("patch must be a sequence of operation mappings")
    return tuple(_parse_operation(item, index) for index, item in enumerate(patch))


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply ``patch`` to ``document`` atomically and return the result.

    ``document`` is never mutated.  The whole patch is validated first; then
    operations run in order against a deep copy.  If any operation fails, a
    ``JsonPatchError`` naming the operation index is raised and no partial
    result is exposed.
    """
    _check_json_value(document, "document")
    operations = parse_patch(patch)
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(str(exc), index) from None
    return result


def _parse_operation(item: object, index: int) -> PatchOperation:
    if not isinstance(item, Mapping):
        raise JsonPatchError("operation must be a mapping", index)
    op = item.get("op")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"'op' must be one of {', '.join(SUPPORTED_OPS)}", index)
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in item if key not in allowed)
    if unknown:
        raise JsonPatchError(f"unexpected member(s): {', '.join(unknown)}", index)
    if "path" not in item:
        raise JsonPatchError("missing 'path'", index)
    path = item["path"]
    if not isinstance(path, str):
        raise JsonPatchError("'path' must be a string", index)
    try:
        parse_pointer(path)
    except JsonPatchError as exc:
        raise JsonPatchError(str(exc), index) from None
    if op not in _VALUE_OPS:
        return PatchOperation(op=op, path=path)
    if "value" not in item:
        raise JsonPatchError("missing 'value'", index)
    value = item["value"]
    try:
        _check_json_value(value, "value")
    except (TypeError, ValueError) as exc:
        raise JsonPatchError(str(exc), index) from None
    return PatchOperation(op=op, path=path, value=copy.deepcopy(value))


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    tokens = operation.tokens
    op = operation.op
    if not tokens:
        if op == "remove":
            raise JsonPatchError("cannot remove the document root")
        if op == "test":
            if not _json_equal(document, operation.value):
                raise JsonPatchError("test failed at ''")
            return document
        return copy.deepcopy(operation.value)

    parent = _resolve(document, tokens[:-1], operation.path)
    key = tokens[-1]
    if isinstance(parent, dict):
        if op == "add":
            parent[key] = copy.deepcopy(operation.value)
            return document
        if key not in parent:
            raise JsonPatchError(f"path {operation.path!r} does not exist")
        if op == "remove":
            del parent[key]
        elif op == "replace":
            parent[key] = copy.deepcopy(operation.value)
        elif not _json_equal(parent[key], operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    if isinstance(parent, list):
        if op == "add":
            position = len(parent) if key == "-" else _array_index(key, operation.path)
            if position > len(parent):
                raise JsonPatchError(f"index out of range in {operation.path!r}")
            parent.insert(position, copy.deepcopy(operation.value))
            return document
        position = _array_index(key, operation.path)
        if position >= len(parent):
            raise JsonPatchError(f"index out of range in {operation.path!r}")
        if op == "remove":
            del parent[position]
        elif op == "replace":
            parent[position] = copy.deepcopy(operation.value)
        elif not _json_equal(parent[position], operation.value):
            raise JsonPatchError(f"test failed at {operation.path!r}")
        return document
    raise JsonPatchError(f"parent of {operation.path!r} is not a container")


def _resolve(document: Any, tokens: tuple[str, ...], path: str) -> Any:
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise JsonPatchError(f"path {path!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            position = _array_index(token, path)
            if position >= len(current):
                raise JsonPatchError(f"index out of range in {path!r}")
            current = current[position]
        else:
            raise JsonPatchError(f"path {path!r} does not exist")
    return current


def _array_index(token: str, path: str) -> int:
    if token == "-":
        raise JsonPatchError(f"'-' is only valid for add in {path!r}")
    if not token.isascii() or not token.isdigit() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"invalid array index in {path!r}")
    return int(token)


def _unescape_token(raw: str) -> str:
    out = []
    position = 0
    while position < len(raw):
        char = raw[position]
        if char == "~":
            following = raw[position + 1 : position + 2]
            if following == "0":
                out.append("~")
            elif following == "1":
                out.append("/")
            else:
                raise JsonPatchError("invalid '~' escape in pointer")
            position += 2
        else:
            out.append(char)
            position += 1
    return "".join(out)


def _check_json_value(value: Any, label: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return
    if isinstance(value, list):
        for item in value:
            _check_json_value(item, label)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{label} contains a non-string object key")
            _check_json_value(item, label)
        return
    raise TypeError(f"{label} contains unsupported type {type(value).__name__}")


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, treating booleans as distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    return type(left) is type(right) and left == right
