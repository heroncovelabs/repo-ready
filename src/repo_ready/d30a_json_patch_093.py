"""RFC 6902 JSON Patch subset: ``add``, ``remove``, ``replace`` and ``test``.

``apply_patch`` never mutates its input. It works on a validated deep copy of
the document and returns the patched copy, so a failure at any operation
leaves the caller's document untouched (atomic rollback by construction).

Patch operations are validated up front by :func:`parse_patch`, which returns
immutable :class:`PatchOperation` records. Documents and values must be
JSON-compatible: ``dict`` with ``str`` keys, ``list``, ``str``, ``int``
(not ``bool``), finite ``float``, ``bool`` and ``None``. Tuples, sets, NaN,
infinities and other types are rejected rather than converted.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Final, Union

__all__ = [
    "MAX_DEPTH",
    "InvalidDocumentError",
    "InvalidPatchError",
    "JSONPatchError",
    "JSONValue",
    "PatchApplyError",
    "PatchOperation",
    "PatchTestFailed",
    "apply_patch",
    "json_equal",
    "parse_patch",
    "parse_pointer",
    "validate_json_value",
]

JSONValue = Union[None, bool, int, float, str, list, dict]

MAX_DEPTH: Final[int] = 512
"""Maximum nesting depth accepted for documents and values."""

OPERATIONS: Final[frozenset[str]] = frozenset({"add", "remove", "replace", "test"})
_VALUE_OPS: Final[frozenset[str]] = frozenset({"add", "replace", "test"})
_OP_KEYS: Final[frozenset[str]] = frozenset({"op", "path", "value"})
_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"(0|[1-9][0-9]*)\Z")
_MAX_INDEX_DIGITS: Final[int] = 18


class JSONPatchError(ValueError):
    """Base class for every error raised by this module."""


class InvalidPatchError(JSONPatchError):
    """The patch document, an operation, a pointer or a value is malformed."""


class InvalidDocumentError(JSONPatchError):
    """The target document or a value is not JSON-compatible."""


class PatchApplyError(JSONPatchError):
    """An otherwise valid operation cannot be applied to the document."""


class PatchTestFailed(PatchApplyError):
    """A ``test`` operation found a value different from the expected one."""


@dataclass(frozen=True)
class PatchOperation:
    """A validated patch operation.

    ``value`` is ``None`` for ``remove`` and for every operation whose value
    was not supplied; ``has_value`` tells the two apart for ``add``, ``replace``
    and ``test``. ``tokens`` holds the unescaped reference tokens of ``path``.
    """

    op: str
    path: str
    tokens: tuple[str, ...]
    value: JSONValue = None
    has_value: bool = False


# --------------------------------------------------------------------------
# JSON-compatibility and equality
# --------------------------------------------------------------------------


def validate_json_value(value: Any, *, what: str = "value") -> None:
    """Raise :class:`InvalidDocumentError` unless *value* is JSON-compatible.

    Containers must be acyclic and no deeper than :data:`MAX_DEPTH`.
    """
    _check_json(value, what, depth=0, active=set())


def _check_json(value: Any, what: str, depth: int, active: set[int]) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise InvalidDocumentError(f"{what} contains a non-finite float")
        return
    if isinstance(value, (list, dict)):
        if depth >= MAX_DEPTH:
            raise InvalidDocumentError(f"{what} is nested deeper than {MAX_DEPTH} levels")
        marker = id(value)
        if marker in active:
            raise InvalidDocumentError(f"{what} contains a reference cycle")
        active.add(marker)
        try:
            if isinstance(value, list):
                for item in value:
                    _check_json(item, what, depth + 1, active)
            else:
                for key, item in value.items():
                    if type(key) is not str:
                        raise InvalidDocumentError(
                            f"{what} has a non-string object key of type {type(key).__name__}"
                        )
                    _check_json(item, what, depth + 1, active)
        finally:
            active.discard(marker)
        return
    raise InvalidDocumentError(f"{what} has unsupported type {type(value).__name__}")


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality: ``true`` never equals ``1``; ``1`` equals ``1.0``."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    return False


# --------------------------------------------------------------------------
# JSON pointers
# --------------------------------------------------------------------------


def parse_pointer(path: Any) -> tuple[str, ...]:
    """Split an RFC 6901 JSON pointer into unescaped reference tokens.

    ``""`` designates the whole document and yields ``()``.
    """
    if type(path) is not str:
        raise InvalidPatchError(f"path must be a string, not {type(path).__name__}")
    if path == "":
        return ()
    if not path.startswith("/"):
        raise InvalidPatchError(f"path {path!r} must be empty or start with '/'")
    tokens = []
    for raw in path[1:].split("/"):
        tokens.append(_unescape(raw, path))
    return tuple(tokens)


def _unescape(raw: str, path: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "~":
            if i + 1 >= len(raw) or raw[i + 1] not in "01":
                raise InvalidPatchError(f"invalid '~' escape in path {path!r}")
            out.append("/" if raw[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def parse_patch(patch: Any) -> tuple[PatchOperation, ...]:
    """Validate a raw JSON Patch (a list of operation objects).

    Raises :class:`InvalidPatchError` (or :class:`InvalidDocumentError` for a
    non-JSON ``value``) and returns the operations in their original order.
    """
    if type(patch) is not list:
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    return tuple(_parse_operation(item, index) for index, item in enumerate(patch))


def _parse_operation(item: Any, index: int) -> PatchOperation:
    where = f"operation {index}"
    if type(item) is not dict:
        raise InvalidPatchError(f"{where} must be an object, not {type(item).__name__}")
    unknown = set(item) - _OP_KEYS
    if unknown:
        raise InvalidPatchError(f"{where} has unknown members: {sorted(map(str, unknown))}")
    if "op" not in item:
        raise InvalidPatchError(f"{where} is missing 'op'")
    if "path" not in item:
        raise InvalidPatchError(f"{where} is missing 'path'")
    op = item["op"]
    if type(op) is not str or op not in OPERATIONS:
        raise InvalidPatchError(f"{where} has unsupported op {op!r}")
    try:
        tokens = parse_pointer(item["path"])
    except InvalidPatchError as exc:
        raise InvalidPatchError(f"{where}: {exc}") from None
    if op in _VALUE_OPS:
        if "value" not in item:
            raise InvalidPatchError(f"{where} ({op}) is missing 'value'")
        value = item["value"]
        try:
            validate_json_value(value, what=f"{where} value")
        except InvalidDocumentError as exc:
            raise InvalidDocumentError(str(exc)) from None
        value = copy.deepcopy(value)
        has_value = True
    else:
        if "value" in item:
            raise InvalidPatchError(f"{where} (remove) must not have 'value'")
        if not tokens:
            raise InvalidPatchError(f"{where} (remove) cannot target the whole document")
        value = None
        has_value = False
    return PatchOperation(op=op, path=item["path"], tokens=tokens, value=value, has_value=has_value)


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------


def apply_patch(
    document: Any, patch: Union[list, tuple[Union[PatchOperation, dict], ...]]
) -> JSONValue:
    """Apply *patch* to *document* and return the new document.

    The input document and the patch are never modified. Operations run in
    order on a private copy; if any operation fails the copy is discarded and
    a :class:`JSONPatchError` subclass is raised, so the caller never observes
    a partially applied patch.
    """
    validate_json_value(document, what="document")
    if isinstance(patch, PatchOperation):
        raise InvalidPatchError("patch must be a list of operations, not a single operation")
    if type(patch) not in (list, tuple):
        raise InvalidPatchError(f"patch must be a list, not {type(patch).__name__}")
    if all(isinstance(p, PatchOperation) for p in patch):
        operations = tuple(patch)
    else:
        operations = parse_patch(list(patch))
    for op in operations:
        _check_operation_record(op)

    working = copy.deepcopy(document)
    for index, op in enumerate(operations):
        try:
            working = _apply_one(working, op)
        except JSONPatchError as exc:
            raise type(exc)(f"operation {index} ({op.op} {op.path!r}): {exc}") from None
    return working


def _check_operation_record(op: Any) -> None:
    if not isinstance(op, PatchOperation):
        raise InvalidPatchError(f"expected PatchOperation, got {type(op).__name__}")
    if type(op.op) is not str or op.op not in OPERATIONS:
        raise InvalidPatchError(f"unsupported op {op.op!r}")
    if type(op.tokens) is not tuple or not all(type(t) is str for t in op.tokens):
        raise InvalidPatchError("PatchOperation.tokens must be a tuple of strings")
    if op.op in _VALUE_OPS:
        if op.has_value is not True:
            raise InvalidPatchError(f"{op.op} operation requires a value")
        validate_json_value(op.value, what="operation value")
    elif op.has_value or op.value is not None:
        raise InvalidPatchError("remove operation must not carry a value")
    if op.op == "remove" and not op.tokens:
        raise InvalidPatchError("remove cannot target the whole document")


def _apply_one(doc: Any, op: PatchOperation) -> Any:
    if op.op == "test":
        target = _lookup(doc, op.tokens)
        if not json_equal(target, op.value):
            raise PatchTestFailed("value does not match the expected value")
        return doc
    if op.op == "add":
        return _add(doc, op.tokens, op.value)
    if op.op == "replace":
        return _replace(doc, op.tokens, op.value)
    return _remove(doc, op.tokens)


def _lookup(doc: Any, tokens: tuple[str, ...]) -> Any:
    node = doc
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchApplyError(f"no member {token!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_existing_index(token, node)]
        else:
            raise PatchApplyError(f"cannot descend into a {_kind(node)} with {token!r}")
    return node


def _kind(node: Any) -> str:
    if node is None:
        return "null"
    if isinstance(node, bool):
        return "boolean"
    if isinstance(node, (int, float)):
        return "number"
    if isinstance(node, str):
        return "string"
    return type(node).__name__


def _index_value(token: str) -> int:
    if not _INDEX_RE.match(token):
        raise PatchApplyError(f"{token!r} is not a valid array index")
    if len(token) > _MAX_INDEX_DIGITS:
        return 10 ** _MAX_INDEX_DIGITS  # larger than any possible list length
    return int(token)


def _existing_index(token: str, seq: list) -> int:
    if token == "-":
        raise PatchApplyError("'-' cannot address an existing array element")
    idx = _index_value(token)
    if idx >= len(seq):
        raise PatchApplyError(f"array index {token} is out of range (length {len(seq)})")
    return idx


def _parent_and_key(doc: Any, tokens: tuple[str, ...]) -> tuple[Any, str]:
    parent = _lookup(doc, tokens[:-1])
    if not isinstance(parent, (dict, list)):
        raise PatchApplyError(f"parent of {tokens[-1]!r} is a {_kind(parent)}, not a container")
    return parent, tokens[-1]


def _add(doc: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = copy.deepcopy(value)
    else:
        if key == "-":
            idx = len(parent)
        else:
            idx = _index_value(key)
            if idx > len(parent):
                raise PatchApplyError(f"array index {key} is out of range (length {len(parent)})")
        parent.insert(idx, copy.deepcopy(value))
    return doc


def _replace(doc: Any, tokens: tuple[str, ...], value: Any) -> Any:
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchApplyError(f"no member {key!r} to replace")
        parent[key] = copy.deepcopy(value)
    else:
        parent[_existing_index(key, parent)] = copy.deepcopy(value)
    return doc


def _remove(doc: Any, tokens: tuple[str, ...]) -> Any:
    parent, key = _parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchApplyError(f"no member {key!r} to remove")
        del parent[key]
    else:
        del parent[_existing_index(key, parent)]
    return doc
