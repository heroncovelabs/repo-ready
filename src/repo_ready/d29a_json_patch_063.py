"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Pure standard library (variant d29a-063).

- :class:`PatchOperation` is a validated, frozen record of one patch step.
- :func:`parse_patch` validates a raw patch document (a list of mappings with
  ``op``, ``path`` and, where required, ``value``) into operations.
- :func:`apply_patch` applies operations to a JSON document and returns a new
  document.  The input is never mutated.  All steps run on a private deep copy,
  so a failing step (malformed record, missing target, failed ``test``) raises
  :class:`JSONPatchError` and leaves the caller's document untouched: the
  rollback is the discarded copy.

Only JSON values are accepted: ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` and ``dict`` with ``str`` keys.  ``move`` and ``copy`` are
not implemented and are rejected as unsupported.  Unknown members of a patch
record are rejected rather than ignored.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JSONPatchError",
    "PatchValidationError",
    "PatchApplicationError",
    "PatchOperation",
    "SUPPORTED_OPS",
    "parse_pointer",
    "parse_patch",
    "apply_patch",
    "json_equal",
]

SUPPORTED_OPS: tuple[str, ...] = ("add", "remove", "replace", "test")

_MAX_DEPTH = 512
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_RECORD_KEYS = frozenset({"op", "path", "value"})


class JSONPatchError(Exception):
    """Base class for every error raised by this module."""


class PatchValidationError(JSONPatchError, ValueError):
    """A patch record, path, or JSON value is malformed."""


class PatchApplicationError(JSONPatchError):
    """A well-formed operation cannot be applied to the document."""


class _Missing:
    """Sentinel type for an absent ``value`` member; survives deepcopy."""

    def __repr__(self) -> str:
        return "MISSING"

    def __deepcopy__(self, memo: dict[int, Any]) -> _Missing:
        return self

    def __copy__(self) -> _Missing:
        return self


_MISSING: Any = _Missing()


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch step.

    ``value`` is :data:`_MISSING` for ``remove`` and is required for the other
    operations (``None`` is a legal JSON value and is accepted).
    """

    op: str
    path: str
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise PatchValidationError(f"op must be a str, got {type(self.op).__name__}")
        if self.op not in SUPPORTED_OPS:
            raise PatchValidationError(f"unsupported op: {self.op!r}")
        if not isinstance(self.path, str):
            raise PatchValidationError(f"path must be a str, got {type(self.path).__name__}")
        parse_pointer(self.path)
        if self.op == "remove":
            if self.value is not _MISSING:
                raise PatchValidationError("remove must not carry a value")
        else:
            if self.value is _MISSING:
                raise PatchValidationError(f"{self.op} requires a value")
            _validate_json(self.value, "value")


def parse_pointer(path: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(path, str):
        raise PatchValidationError(f"pointer must be a str, got {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise PatchValidationError(f"pointer must be empty or start with '/': {path!r}")
    tokens: list[str] = []
    for raw in path[1:].split("/"):
        i = 0
        out: list[str] = []
        while i < len(raw):
            ch = raw[i]
            if ch == "~":
                nxt = raw[i + 1 : i + 2]
                if nxt == "0":
                    out.append("~")
                elif nxt == "1":
                    out.append("/")
                else:
                    raise PatchValidationError(f"invalid escape in pointer: {path!r}")
                i += 2
            else:
                out.append(ch)
                i += 1
        tokens.append("".join(out))
    return tuple(tokens)


def _validate_json(value: Any, where: str, depth: int = 0) -> None:
    """Reject anything that is not a JSON value, without comparing or hashing it."""
    if depth > _MAX_DEPTH:
        raise PatchValidationError(f"{where}: nesting deeper than {_MAX_DEPTH}")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PatchValidationError(f"{where}: non-finite float is not JSON")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json(item, f"{where}[{idx}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PatchValidationError(
                    f"{where}: object keys must be str, got {type(key).__name__}"
                )
            _validate_json(item, f"{where}.{key}", depth + 1)
        return
    raise PatchValidationError(f"{where}: not a JSON value: {type(value).__name__}")


def json_equal(left: Any, right: Any) -> bool:
    """Strict JSON equality: ``true`` never equals ``1``; ``1`` equals ``1.0``."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[k], right[k]) for k in left)
    return False


def _coerce_record(record: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if not isinstance(record, Mapping):
        raise PatchValidationError(f"{where}: must be a mapping, got {type(record).__name__}")
    keys = set(record.keys())
    if not all(isinstance(k, str) for k in keys):
        raise PatchValidationError(f"{where}: member names must be str")
    unknown = keys - _RECORD_KEYS
    if unknown:
        names = ", ".join(sorted(repr(k) for k in unknown))
        raise PatchValidationError(f"{where}: unsupported members: {names}")
    if "op" not in record:
        raise PatchValidationError(f"{where}: missing 'op'")
    if "path" not in record:
        raise PatchValidationError(f"{where}: missing 'path'")
    op = record["op"]
    path = record["path"]
    if not isinstance(op, str):
        raise PatchValidationError(f"{where}: 'op' must be a str, got {type(op).__name__}")
    if op not in SUPPORTED_OPS:
        raise PatchValidationError(f"{where}: unsupported op {op!r}")
    if not isinstance(path, str):
        raise PatchValidationError(f"{where}: 'path' must be a str, got {type(path).__name__}")
    value = record["value"] if "value" in record else _MISSING
    try:
        return PatchOperation(op=op, path=path, value=value)
    except PatchValidationError as exc:
        raise PatchValidationError(f"{where}: {exc}") from None


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw patch document (a list of records) into operations.

    Each element may be a :class:`PatchOperation` or a mapping with ``op``,
    ``path`` and, for ``add``/``replace``/``test``, ``value``.
    """
    if not isinstance(patch, (list, tuple)):
        raise PatchValidationError(f"patch must be a list, got {type(patch).__name__}")
    ops: list[PatchOperation] = []
    for index, record in enumerate(patch):
        if isinstance(record, PatchOperation):
            ops.append(record)
        else:
            ops.append(_coerce_record(record, index))
    return tuple(ops)


def _resolve_parent(doc: Any, tokens: tuple[str, ...], full: str) -> tuple[Any, str]:
    """Walk to the container holding the last token; return (container, key)."""
    node = doc
    for token in tokens[:-1]:
        node = _step(node, token, full)
    return node, tokens[-1]


def _step(node: Any, token: str, full: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise PatchApplicationError(f"path not found: {full!r}")
        return node[token]
    if isinstance(node, list):
        idx = _array_index(token, full)
        if idx >= len(node):
            raise PatchApplicationError(f"path not found: {full!r}")
        return node[idx]
    raise PatchApplicationError(f"path not found: {full!r}")


def _array_index(token: str, full: str) -> int:
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchApplicationError(f"invalid array index {token!r} in {full!r}")
    return int(token)


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    tokens = parse_pointer(op.path)
    if not tokens:
        if op.op == "remove":
            raise PatchApplicationError("cannot remove the document root")
        if op.op == "test":
            if not json_equal(doc, op.value):
                raise PatchApplicationError("test failed at root")
            return doc
        return copy.deepcopy(op.value)

    parent, key = _resolve_parent(doc, tokens, op.path)

    if op.op == "test":
        target = _step(parent, key, op.path)
        if not json_equal(target, op.value):
            raise PatchApplicationError(f"test failed at {op.path!r}")
        return doc

    if op.op == "add":
        if isinstance(parent, dict):
            parent[key] = copy.deepcopy(op.value)
        elif isinstance(parent, list):
            if key == "-":
                idx = len(parent)
            else:
                idx = _array_index(key, op.path)
                if idx > len(parent):
                    raise PatchApplicationError(f"index out of range in {op.path!r}")
            parent.insert(idx, copy.deepcopy(op.value))
        else:
            raise PatchApplicationError(f"path not found: {op.path!r}")
        return doc

    if op.op == "replace":
        if isinstance(parent, dict):
            if key not in parent:
                raise PatchApplicationError(f"path not found: {op.path!r}")
            parent[key] = copy.deepcopy(op.value)
        elif isinstance(parent, list):
            idx = _array_index(key, op.path)
            if idx >= len(parent):
                raise PatchApplicationError(f"path not found: {op.path!r}")
            parent[idx] = copy.deepcopy(op.value)
        else:
            raise PatchApplicationError(f"path not found: {op.path!r}")
        return doc

    # remove
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchApplicationError(f"path not found: {op.path!r}")
        del parent[key]
    elif isinstance(parent, list):
        idx = _array_index(key, op.path)
        if idx >= len(parent):
            raise PatchApplicationError(f"path not found: {op.path!r}")
        del parent[idx]
    else:
        raise PatchApplicationError(f"path not found: {op.path!r}")
    return doc


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply a patch to ``document`` and return the resulting new document.

    ``patch`` is validated in full before anything runs.  Operations apply in
    order to a private copy; on any failure :class:`JSONPatchError` is raised
    and ``document`` is unchanged.  Errors name the failing operation index.
    """
    _validate_json(document, "document")
    ops = parse_patch(patch)
    working = copy.deepcopy(document)
    for index, op in enumerate(ops):
        try:
            working = _apply_one(working, op)
        except PatchApplicationError as exc:
            raise PatchApplicationError(f"operation {index} ({op.op}): {exc}") from None
    return working
