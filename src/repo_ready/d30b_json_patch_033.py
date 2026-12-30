"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

``apply_patch`` validates the document and every operation before touching
anything, works on a private copy, and returns the patched copy.  The input
document is never modified, and when any operation fails the copy is discarded
so the caller sees either the complete patched document or a
:class:`JsonPatchError` (atomic rollback).

Paths are RFC 6901 JSON pointers.  Array indices must be canonical decimal
integers (no signs, no leading zeros); ``-`` is accepted only as the target of
``add`` and means "append".

Only JSON values are accepted: ``dict`` with ``str`` keys, ``list``, ``str``,
``bool``, ``None``, ``int`` and finite ``float``.  Anything else, including
NaN, infinities, tuples and cyclic structures, is rejected with
:class:`JsonPatchError`.  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "JsonPatchError",
    "JsonValue",
    "MAX_DEPTH",
    "NO_VALUE",
    "PatchOperation",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
]

JsonValue = Union[dict, list, str, bool, None, int, float]

MAX_DEPTH: Final[int] = 256
"""Maximum nesting depth of JSON containers accepted in documents and values."""

SUPPORTED_OPS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})

_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")
_OP_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})


class JsonPatchError(ValueError):
    """Raised for any invalid input, malformed operation or failed operation."""


class _NoValue:
    """Sentinel type meaning "no value member was given"."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_VALUE"


NO_VALUE: Final[Any] = _NoValue()


@dataclass(frozen=True)
class PatchOperation:
    """One validated JSON Patch operation.

    ``value`` must be a JSON value for ``add``, ``replace`` and ``test`` and must
    be left as :data:`NO_VALUE` for ``remove``.
    """

    op: str
    path: str
    value: Any = NO_VALUE

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op: {self.op!r}")
        if not isinstance(self.path, str):
            raise JsonPatchError("path must be a string")
        parse_pointer(self.path)  # raises on malformed pointers
        if self.op == "remove":
            if self.value is not NO_VALUE:
                raise JsonPatchError("remove must not carry a value")
        else:
            if self.value is NO_VALUE:
                raise JsonPatchError(f"{self.op} requires a value")
            _validate_json(self.value, "value", 0, set())


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("pointer must be a string")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        i = 0
        out = []
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                nxt = raw[i + 1 : i + 2]
                if nxt == "0":
                    out.append("~")
                elif nxt == "1":
                    out.append("/")
                else:
                    raise JsonPatchError(f"invalid escape in pointer: {pointer!r}")
                i += 2
            else:
                out.append(ch)
                i += 1
        tokens.append("".join(out))
    return tuple(tokens)


def _validate_json(value: Any, where: str, depth: int, active: set[int]) -> None:
    """Reject anything that is not a plain JSON value; detect cycles and depth."""
    if depth > MAX_DEPTH:
        raise JsonPatchError(f"{where}: nesting deeper than {MAX_DEPTH}")
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where}: non-finite float")
        return
    if isinstance(value, (dict, list)):
        if id(value) in active:
            raise JsonPatchError(f"{where}: cyclic structure")
        active.add(id(value))
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise JsonPatchError(f"{where}: object keys must be strings")
                    _validate_json(item, f"{where}/{key}", depth + 1, active)
            else:
                for idx, item in enumerate(value):
                    _validate_json(item, f"{where}[{idx}]", depth + 1, active)
        finally:
            active.discard(id(value))
        return
    raise JsonPatchError(f"{where}: unsupported type {type(value).__name__}")


def _copy_json(value: Any) -> Any:
    """Copy an already validated JSON value (containers are rebuilt)."""
    if isinstance(value, dict):
        return {k: _copy_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_json(v) for v in value]
    return value


def json_equal(left: Any, right: Any) -> bool:
    """Strict JSON equality: ``True`` != ``1``, ``1`` == ``1.0``, order matters in arrays."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a patch document (list/tuple of operation objects) into operations.

    Each element must be a :class:`PatchOperation` or a ``dict`` with exactly the
    members ``op``, ``path`` and, for ``add``/``replace``/``test``, ``value``.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    ops: list[PatchOperation] = []
    for index, record in enumerate(patch):
        where = f"operation {index}"
        if isinstance(record, PatchOperation):
            ops.append(record)
            continue
        if not isinstance(record, dict):
            raise JsonPatchError(f"{where}: must be an object")
        for key in record:
            if not isinstance(key, str) or key not in _OP_KEYS:
                raise JsonPatchError(f"{where}: unknown member {key!r}")
        if "op" not in record or "path" not in record:
            raise JsonPatchError(f"{where}: 'op' and 'path' are required")
        op = record["op"]
        path = record["path"]
        if not isinstance(op, str) or op not in SUPPORTED_OPS:
            raise JsonPatchError(f"{where}: unsupported op: {op!r}")
        if op == "remove":
            if "value" in record:
                raise JsonPatchError(f"{where}: remove must not carry a value")
            value: Any = NO_VALUE
        else:
            if "value" not in record:
                raise JsonPatchError(f"{where}: {op} requires a value")
            value = record["value"]
        try:
            ops.append(PatchOperation(op=op, path=path, value=value))
        except JsonPatchError as exc:
            raise JsonPatchError(f"{where}: {exc}") from None
    return tuple(ops)


def _index_token(token: str, where: str) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"{where}: invalid array index {token!r}")
    return int(token)


def _resolve_parent(doc: Any, tokens: tuple[str, ...], where: str) -> Any:
    """Walk all but the last token; return the container that holds the target."""
    node = doc
    for depth, token in enumerate(tokens[:-1]):
        if isinstance(node, dict):
            if token not in node:
                raise JsonPatchError(f"{where}: path not found at {token!r}")
            node = node[token]
        elif isinstance(node, list):
            idx = _index_token(token, where)
            if idx >= len(node):
                raise JsonPatchError(f"{where}: index {idx} out of range")
            node = node[idx]
        else:
            raise JsonPatchError(f"{where}: cannot descend into a scalar")
    return node


def _apply_one(doc: Any, op: PatchOperation, where: str) -> Any:
    """Apply one operation to ``doc`` (a private copy); return the new root."""
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise JsonPatchError(f"{where}: cannot remove the whole document")
        if op.op == "add" or op.op == "replace":
            return _copy_json(op.value)
        # test on root
        if not json_equal(doc, op.value):
            raise JsonPatchError(f"{where}: test failed at root")
        return doc

    parent = _resolve_parent(doc, tokens, where)
    last = tokens[-1]

    if isinstance(parent, dict):
        if op.op == "add":
            parent[last] = _copy_json(op.value)
        elif op.op == "replace":
            if last not in parent:
                raise JsonPatchError(f"{where}: replace target missing: {last!r}")
            parent[last] = _copy_json(op.value)
        elif op.op == "remove":
            if last not in parent:
                raise JsonPatchError(f"{where}: remove target missing: {last!r}")
            del parent[last]
        else:  # test
            if last not in parent:
                raise JsonPatchError(f"{where}: test target missing: {last!r}")
            if not json_equal(parent[last], op.value):
                raise JsonPatchError(f"{where}: test failed at {last!r}")
        return doc

    if isinstance(parent, list):
        if op.op == "add":
            if last == "-":
                idx = len(parent)
            else:
                idx = _index_token(last, where)
                if idx > len(parent):
                    raise JsonPatchError(f"{where}: index {idx} out of range")
            parent.insert(idx, _copy_json(op.value))
            return doc
        if last == "-":
            raise JsonPatchError(f"{where}: '-' is only valid for add")
        idx = _index_token(last, where)
        if idx >= len(parent):
            raise JsonPatchError(f"{where}: index {idx} out of range")
        if op.op == "replace":
            parent[idx] = _copy_json(op.value)
        elif op.op == "remove":
            del parent[idx]
        else:  # test
            if not json_equal(parent[idx], op.value):
                raise JsonPatchError(f"{where}: test failed at index {idx}")
        return doc

    raise JsonPatchError(f"{where}: cannot address into a scalar")


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the new document.

    The input is validated first, operations run in order on a private copy, and
    any failure raises :class:`JsonPatchError` with the input left untouched.
    """
    _validate_json(document, "document", 0, set())
    ops = parse_patch(patch)
    working = _copy_json(document)
    for index, op in enumerate(ops):
        working = _apply_one(working, op, f"operation {index}")
    return working
