"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

Paths are JSON Pointers (RFC 6901): ``""`` addresses the whole document and
``/a/0/b`` addresses nested members.  Within a segment ``~1`` decodes to ``/``
and ``~0`` decodes to ``~``; any other ``~`` escape is malformed.  Array
indices are canonical non-negative decimals (no leading zeros, no sign); the
token ``-`` appends when used with ``add``.

:func:`apply_patch` is atomic: it works on a deep copy of the document and
only returns that copy when every operation succeeds.  On any failure it
raises :class:`JsonPatchError` and the caller's document is left untouched,
so no partial state can leak out.

Operations are plain mappings with an ``op`` string, a ``path`` string and,
for ``add``, ``replace`` and ``test``, a ``value`` key.  ``value`` may be any
JSON value.  Patches are sequences of such mappings applied in order.

Only the Python standard library is used; results are fully deterministic.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "JsonPatchError",
    "PatchOperation",
    "apply_patch",
    "parse_operations",
    "parse_pointer",
]

SUPPORTED_OPS = ("add", "remove", "replace", "test")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class JsonPatchError(ValueError):
    """Raised for malformed patches, bad pointers and failed operations."""


@dataclass(frozen=True)
class PatchOperation:
    """One validated patch operation.

    Attributes:
        op: One of ``"add"``, ``"remove"``, ``"replace"`` or ``"test"``.
        path: The JSON Pointer the operation targets.
        value: The operand for ``add``, ``replace`` and ``test``; ``None``
            for ``remove``.
    """

    op: str
    path: str
    value: Any = None


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into its unescaped reference tokens.

    Raises :class:`JsonPatchError` when ``pointer`` is not a string, does not
    start with ``/`` (unless empty), or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if "~" in raw.replace("~0", "").replace("~1", ""):
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def parse_operations(patch: Any) -> list[PatchOperation]:
    """Validate a raw patch and return its operations as dataclasses.

    ``patch`` must be a list (not a string or mapping) of objects.  Each
    object needs a supported ``op``, a string ``path`` and, for ``add``,
    ``replace`` and ``test``, a ``value`` key.  Unknown members are rejected.
    Raises :class:`JsonPatchError` with the operation index on any problem.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    operations = []
    for index, entry in enumerate(patch):
        where = f"operation {index}"
        if not isinstance(entry, Mapping):
            raise JsonPatchError(f"{where} must be an object, got {type(entry).__name__}")
        op = entry.get("op")
        if not isinstance(op, str) or op not in SUPPORTED_OPS:
            raise JsonPatchError(f"{where} has unsupported op {op!r}")
        path = entry.get("path")
        if not isinstance(path, str):
            raise JsonPatchError(f"{where} path must be a string")
        parse_pointer(path)
        allowed = {"op", "path"} | ({"value"} if op in _VALUE_OPS else set())
        unknown = sorted(set(entry) - allowed)
        if unknown:
            raise JsonPatchError(f"{where} has unexpected members {unknown}")
        if op in _VALUE_OPS and "value" not in entry:
            raise JsonPatchError(f"{where} ({op}) requires a 'value' member")
        operations.append(PatchOperation(op, path, copy.deepcopy(entry.get("value"))))
    return operations


def _resolve_parent(document: Any, tokens: list[str], where: str) -> tuple[Any, str]:
    """Walk all but the last token; return ``(container, last_token)``."""
    current = document
    for token in tokens[:-1]:
        current = _step(current, token, where)
    return current, tokens[-1]


def _step(container: Any, token: str, where: str) -> Any:
    """Descend one level, failing when the token does not exist."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"{where}: no member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_index(token, len(container), where, exists=True)]
    raise JsonPatchError(f"{where}: cannot descend into {type(container).__name__}")


def _index(token: str, length: int, where: str, *, exists: bool) -> int:
    """Validate an array index token against ``length``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"{where}: invalid array index {token!r}")
    position = int(token)
    limit = length - 1 if exists else length
    if position > limit:
        raise JsonPatchError(f"{where}: array index {position} out of range")
    return position


def _apply_one(document: Any, operation: PatchOperation, index: int) -> Any:
    """Apply one operation, returning the (possibly new) document."""
    where = f"operation {index} ({operation.op} {operation.path!r})"
    tokens = parse_pointer(operation.path)
    if not tokens:
        return _apply_root(document, operation, where)

    parent, last = _resolve_parent(document, tokens, where)
    if isinstance(parent, dict):
        if operation.op == "add":
            parent[last] = copy.deepcopy(operation.value)
        elif operation.op == "remove":
            if last not in parent:
                raise JsonPatchError(f"{where}: no member {last!r}")
            del parent[last]
        elif operation.op == "replace":
            if last not in parent:
                raise JsonPatchError(f"{where}: no member {last!r}")
            parent[last] = copy.deepcopy(operation.value)
        else:
            if last not in parent:
                raise JsonPatchError(f"{where}: no member {last!r}")
            _require_equal(parent[last], operation.value, where)
    elif isinstance(parent, list):
        if operation.op == "add":
            position = _index(last, len(parent), where, exists=False) if last != "-" else len(parent)
            parent.insert(position, copy.deepcopy(operation.value))
        elif operation.op == "remove":
            del parent[_index(last, len(parent), where, exists=True)]
        elif operation.op == "replace":
            parent[_index(last, len(parent), where, exists=True)] = copy.deepcopy(operation.value)
        else:
            _require_equal(parent[_index(last, len(parent), where, exists=True)], operation.value, where)
    else:
        raise JsonPatchError(f"{where}: cannot modify {type(parent).__name__}")
    return document


def _apply_root(document: Any, operation: PatchOperation, where: str) -> Any:
    """Handle the whole-document pointer ``""``."""
    if operation.op == "remove":
        raise JsonPatchError(f"{where}: cannot remove the whole document")
    if operation.op == "test":
        _require_equal(document, operation.value, where)
        return document
    return copy.deepcopy(operation.value)


def _require_equal(actual: Any, expected: Any, where: str) -> None:
    if not _json_equal(actual, expected):
        raise JsonPatchError(f"{where}: test failed")


def _json_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON values so that ``1`` and ``true`` stay distinct."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return actual.keys() == expected.keys() and all(
            _json_equal(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, Sequence) and isinstance(expected, Sequence) \
            and not isinstance(actual, str) and not isinstance(expected, str):
        return len(actual) == len(expected) and all(
            _json_equal(a, e) for a, e in zip(actual, expected)
        )
    return type(actual) is type(expected) and actual == expected


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply an RFC 6902 patch subset to ``document`` atomically.

    Args:
        document: A JSON-compatible value (dict, list, str, int, float, bool
            or None).  It is never mutated.
        patch: A list of operation objects; see :func:`parse_operations`.

    Returns:
        A new document with every operation applied in order.  An empty
        patch returns a deep copy of ``document``.

    Raises:
        JsonPatchError: when the patch is malformed, a pointer does not
            resolve, an index is out of range, or a ``test`` fails.  The
            input document is unchanged in every case.
    """
    operations = parse_operations(patch)
    working = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        working = _apply_one(working, operation, index)
    return working
