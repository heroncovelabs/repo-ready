"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pointers follow RFC 6901 (``~0`` and ``~1`` escapes, ``-`` appends to arrays).
The module is stdlib-only and never mutates its inputs.

Atomicity
---------
:func:`apply_patch` validates the whole patch and the whole document first,
then applies every operation to a deep copy.  The copy is returned only when
all operations succeed; on any failure a :class:`JsonPatchError` is raised and
the caller's document is untouched, so there is nothing to roll back.

Validation
----------
Documents and patch values must be JSON values: ``None``, ``bool``, ``int``,
finite ``float``, ``str``, ``list`` and ``dict`` with ``str`` keys.  Nesting
deeper than :data:`MAX_DEPTH` is rejected.  Patch records must be dicts with
only the members ``op``, ``path`` and (for ``add``, ``replace``, ``test``)
``value``.  Unknown operations, unknown members and malformed pointers are
errors.

Equality for ``test`` is JSON equality: booleans never equal numbers, and
``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "MAX_DEPTH",
    "OPERATIONS",
    "JsonPatchError",
    "JsonValue",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

MAX_DEPTH = 200

OPERATIONS = ("add", "remove", "replace", "test")

JsonValue = Union[None, bool, int, float, str, list, dict]

_VALUE_OPS = frozenset({"add", "replace", "test"})
_RECORD_KEYS = {"op", "path", "value"}
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for invalid patches, invalid documents and failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    ``value`` is ``None`` for ``remove``; for the other operations it is a
    deep copy of the JSON value supplied in the patch record.
    """

    op: str
    path: str
    value: JsonValue = None


def _check_json(value: Any, where: str, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite float is not JSON")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _check_json(item, f"{where}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(
                    f"{where}: object key must be str, got {type(key).__name__}"
                )
            _check_json(item, f"{where}/{key}", depth + 1)
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


def json_equal(a: JsonValue, b: JsonValue) -> bool:
    """Return True when two JSON values are equal under JSON semantics."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return False


def parse_pointer(pointer: Any) -> list[str]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(
            f"path must be str, got {type(pointer).__name__}"
        )
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"path must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        out = []
        while i < len(raw):
            ch = raw[i]
            if ch != "~":
                out.append(ch)
                i += 1
                continue
            nxt = raw[i + 1] if i + 1 < len(raw) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape in path {pointer!r}")
            i += 2
        tokens.append("".join(out))
    return tokens


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a JSON Patch document and return its operations in order."""
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, record in enumerate(patch):
        where = f"patch[{index}]"
        if not isinstance(record, dict):
            raise JsonPatchError(
                f"{where}: record must be an object, got {type(record).__name__}"
            )
        unknown = set(record) - _RECORD_KEYS
        if unknown:
            raise JsonPatchError(f"{where}: unknown member(s) {sorted(unknown)!r}")
        if "op" not in record or "path" not in record:
            raise JsonPatchError(f"{where}: 'op' and 'path' are required")
        op = record["op"]
        if not isinstance(op, str) or op not in OPERATIONS:
            raise JsonPatchError(f"{where}: unsupported op {op!r}")
        path = record["path"]
        parse_pointer(path)  # validates type and syntax
        if op in _VALUE_OPS:
            if "value" not in record:
                raise JsonPatchError(f"{where}: '{op}' requires 'value'")
            value = record["value"]
            _check_json(value, f"{where}/value")
            value = copy.deepcopy(value)
        else:
            if "value" in record:
                raise JsonPatchError(f"{where}: 'remove' takes no 'value'")
            value = None
        operations.append(PatchOperation(op=op, path=path, value=value))
    return tuple(operations)


def _index(token: str, length: int, where: str, allow_end: bool) -> int:
    """Resolve an array reference token to an index for a list of ``length``."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError(f"{where}: '-' does not name an existing element")
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPatchError(f"{where}: invalid array index {token!r}")
    if len(token) > 18:
        raise JsonPatchError(f"{where}: array index {token!r} out of range")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"{where}: array index {index} out of range")
    return index


def _resolve_parent(doc: JsonValue, tokens: list[str], where: str) -> Any:
    """Walk all but the last token and return the container holding the target."""
    node = doc
    for depth, token in enumerate(tokens[:-1]):
        location = _describe(tokens[: depth + 1])
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"{where}: no member at {location}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, len(node), where, allow_end=False)]
        else:
            raise JsonPatchError(f"{where}: cannot descend into scalar at {location}")
    return node


def _describe(tokens: list[str]) -> str:
    return "/" + "/".join(t.replace("~", "~0").replace("/", "~1") for t in tokens)


def _apply_one(doc: JsonValue, op: PatchOperation, where: str) -> JsonValue:
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise JsonPatchError(f"{where}: cannot remove the document root")
        if op.op == "test":
            if not json_equal(doc, op.value):
                raise JsonPatchError(f"{where}: test failed at root")
            return doc
        return copy.deepcopy(op.value)

    parent = _resolve_parent(doc, tokens, where)
    key = tokens[-1]

    if isinstance(parent, dict):
        if op.op == "add":
            parent[key] = op.value
        elif op.op == "remove":
            if key not in parent:
                raise JsonPatchError(f"{where}: no member at {op.path!r}")
            del parent[key]
        elif op.op == "replace":
            if key not in parent:
                raise JsonPatchError(f"{where}: no member at {op.path!r}")
            parent[key] = op.value
        else:  # test
            if key not in parent:
                raise JsonPatchError(f"{where}: no member at {op.path!r}")
            if not json_equal(parent[key], op.value):
                raise JsonPatchError(f"{where}: test failed at {op.path!r}")
    elif isinstance(parent, list):
        if op.op == "add":
            parent.insert(_index(key, len(parent), where, allow_end=True), op.value)
        elif op.op == "remove":
            del parent[_index(key, len(parent), where, allow_end=False)]
        elif op.op == "replace":
            parent[_index(key, len(parent), where, allow_end=False)] = op.value
        else:  # test
            index = _index(key, len(parent), where, allow_end=False)
            if not json_equal(parent[index], op.value):
                raise JsonPatchError(f"{where}: test failed at {op.path!r}")
    else:
        raise JsonPatchError(f"{where}: cannot address into scalar at {op.path!r}")
    return doc


def apply_patch(document: JsonValue, patch: Any) -> JsonValue:
    """Apply an RFC 6902 patch and return the patched document.

    The input document and patch are not modified.  If any operation fails,
    :class:`JsonPatchError` is raised and no partial result is returned.
    """
    _check_json(document, "document")
    operations = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, op in enumerate(operations):
        working = _apply_one(working, op, f"patch[{index}]")
    return working
