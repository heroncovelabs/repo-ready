"""Apply RFC 6902 JSON Patch documents atomically.

:func:`apply_patch` applies a list of ``add``, ``remove``, ``replace``,
``move``, ``copy`` and ``test`` operations to a private copy of the document
and returns that copy.  Neither the document nor the patch is ever mutated, so
when any operation fails the raised :class:`JsonPatchError` leaves the caller
with exactly the state it started from.  The whole patch is checked for
well-formedness before its first operation runs.

Locations are RFC 6901 JSON Pointers: :func:`parse_pointer` validates and
unescapes one, :func:`resolve_pointer` looks one up in dicts and lists.

Removing the document root is rejected, because no JSON document would remain;
use ``replace`` with an empty path to swap the whole document.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_INVALID_ESCAPE = re.compile(r"~(?![01])")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_FROM_OPS = frozenset({"move", "copy"})
_ALL_OPS = _VALUE_OPS | _FROM_OPS | {"remove"}


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied.

    ``operation_index`` is the zero-based position of the offending operation,
    or ``None`` when the error does not belong to a single operation.
    """

    def __init__(self, message: str, operation_index: int | None = None) -> None:
        self.operation_index = operation_index
        if operation_index is not None:
            message = f"operation {operation_index}: {message}"
        super().__init__(message)


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or its target is unusable."""


class JsonPatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a different value."""


@dataclass(frozen=True)
class _Operation:
    """A validated operation; ``source`` and ``value`` are set only if used."""

    op: str
    path: str
    source: str = ""
    value: object = None


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Return the unescaped reference tokens of a JSON Pointer.

    The empty pointer addresses the whole document and has no tokens.  Raises
    :class:`JsonPointerError` for a non-string, a non-empty pointer without a
    leading ``/``, or a ``~`` that is not part of ``~0`` or ``~1``.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(
            f"JSON Pointer must be a string, got {type(pointer).__name__}"
        )
    if not pointer:
        return ()
    if not pointer.startswith("/"):
        raise JsonPointerError(f"JSON Pointer {pointer!r} must be empty or start with '/'")
    if _INVALID_ESCAPE.search(pointer):
        raise JsonPointerError(
            f"JSON Pointer {pointer!r} has a '~' not followed by '0' or '1'"
        )
    # '~1' must be decoded first so that '~01' becomes '~1' rather than '/'.
    return tuple(
        token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")
    )


def resolve_pointer(document: object, pointer: str) -> object:
    """Return the value ``pointer`` addresses in ``document``, uncopied.

    Raises :class:`JsonPointerError` when the pointer is malformed or does not
    address an existing value.
    """
    return _walk(document, parse_pointer(pointer), pointer)


def apply_patch(document: object, patch: list[dict[str, object]]) -> object:
    """Return a new document with every operation of ``patch`` applied in order.

    ``document`` and ``patch`` are never mutated and share no mutable state
    with the result.  Any failure raises :class:`JsonPatchError` (or its
    subclass :class:`JsonPointerError` or :class:`JsonPatchTestError`) and
    discards the effects of all operations.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    index: int | None = None
    try:
        result = _clone(document)
        operations = []
        for index, raw in enumerate(patch):
            operations.append(_parse_operation(raw))
        for index, operation in enumerate(operations):
            result = _apply_operation(result, operation)
    except JsonPatchError as exc:
        raise type(exc)(str(exc), index) from exc
    except RecursionError:
        raise JsonPatchError("JSON value is circular or nested too deeply", index) from None
    return result


def _parse_operation(raw: object) -> _Operation:
    """Validate one patch entry; unrecognized members are ignored (RFC 6902 4)."""
    if not isinstance(raw, dict):
        raise JsonPatchError(f"must be an object, got {type(raw).__name__}")
    op = _required(raw, "op")
    if not isinstance(op, str) or op not in _ALL_OPS:
        raise JsonPatchError(f"unknown op {op!r}")
    path = _pointer_member(raw, "path")
    if op in _VALUE_OPS:
        return _Operation(op, path, value=_clone(_required(raw, "value")))
    if op in _FROM_OPS:
        return _Operation(op, path, source=_pointer_member(raw, "from"))
    return _Operation(op, path)


def _required(raw: dict[str, object], name: str) -> object:
    """Return member ``name`` of an operation, which must be present."""
    if name not in raw:
        raise JsonPatchError(f"missing required member {name!r}")
    return raw[name]


def _pointer_member(raw: dict[str, object], name: str) -> str:
    """Return member ``name`` of an operation, which must be a valid pointer."""
    pointer = _required(raw, name)
    if not isinstance(pointer, str):
        raise JsonPointerError(
            f"member {name!r} must be a string, got {type(pointer).__name__}"
        )
    parse_pointer(pointer)
    return pointer


def _apply_operation(root: object, operation: _Operation) -> object:
    """Apply ``operation`` to the private copy ``root`` and return the new root."""
    op, path = operation.op, operation.path
    if op == "add":
        return _add(root, path, operation.value)
    if op == "remove":
        _remove(root, path)
        return root
    if op == "replace":
        return _replace(root, path, operation.value)
    if op == "move":
        return _move(root, operation.source, path)
    if op == "copy":
        return _add(root, path, _clone(resolve_pointer(root, operation.source)))
    if not _json_equal(resolve_pointer(root, path), operation.value):
        raise JsonPatchTestError(f"test failed: value at {path!r} differs")
    return root


def _add(root: object, path: str, value: object) -> object:
    """Set an object member, insert into an array, or replace the root."""
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _walk(root, tokens[:-1], path)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        # Inserting is also allowed one past the last element.
        position = len(parent) if token == "-" else _index(token, len(parent) + 1, path)
        parent.insert(position, value)
    else:
        raise _not_a_container(parent, token, path)
    return root


def _remove(root: object, path: str) -> object:
    """Delete the existing value at ``path`` and return it."""
    tokens = parse_pointer(path)
    if not tokens:
        raise JsonPointerError("cannot remove the document root")
    parent = _walk(root, tokens[:-1], path)
    key = _existing_key(parent, tokens[-1], path)
    return parent.pop(key)


def _replace(root: object, path: str, value: object) -> object:
    """Overwrite the existing value at ``path``."""
    tokens = parse_pointer(path)
    if not tokens:
        return value
    parent = _walk(root, tokens[:-1], path)
    parent[_existing_key(parent, tokens[-1], path)] = value
    return root


def _move(root: object, source: str, path: str) -> object:
    """Remove the value at ``source`` and add it at ``path``."""
    source_tokens, path_tokens = parse_pointer(source), parse_pointer(path)
    resolve_pointer(root, source)
    if source_tokens == path_tokens:
        return root
    if path_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPointerError(f"cannot move {source!r} into its own descendant {path!r}")
    return _add(root, path, _remove(root, source))


def _walk(document: object, tokens: tuple[str, ...], pointer: str) -> object:
    """Follow ``tokens`` from ``document``; ``pointer`` is used in errors only."""
    current = document
    for token in tokens:
        current = current[_existing_key(current, token, pointer)]
    return current


def _existing_key(container: object, token: str, pointer: str) -> str | int:
    """Return the dict key or list index of the existing child ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"{pointer!r}: member {token!r} does not exist")
        return token
    if isinstance(container, list):
        if token == "-":
            raise JsonPointerError(f"{pointer!r}: '-' addresses a nonexistent array element")
        return _index(token, len(container), pointer)
    raise _not_a_container(container, token, pointer)


def _index(token: str, limit: int, pointer: str) -> int:
    """Parse ``token`` as an RFC 6901 array index below ``limit``."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise JsonPointerError(f"{pointer!r}: invalid array index {token!r}")
    # Comparing lengths first keeps int() away from absurdly long digit strings.
    if len(token) > len(str(limit)) or int(token) >= limit:
        raise JsonPointerError(f"{pointer!r}: array index {token} is out of range")
    return int(token)


def _not_a_container(value: object, token: str, pointer: str) -> JsonPointerError:
    """Build the error for looking up ``token`` in a scalar."""
    return JsonPointerError(
        f"{pointer!r}: cannot look up {token!r} in a {type(value).__name__} value"
    )


def _clone(value: object) -> object:
    """Deep-copy a JSON value, rejecting anything JSON cannot represent.

    Unlike :func:`copy.deepcopy`, containers referenced from several places
    become independent copies, so patching one location cannot alter another.
    """
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise JsonPatchError(f"object member name {key!r} is not a string")
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise JsonPatchError(f"{value!r} is not a JSON number")
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise JsonPatchError(f"{type(value).__name__} is not a JSON value")


def _json_equal(left: object, right: object) -> bool:
    """Compare JSON values per RFC 6902 4.6.

    Numbers compare numerically (``1`` equals ``1.0``), but booleans never
    equal numbers, unlike with Python's ``==``.
    """
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(item, right[key]) for key, item in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    return isinstance(left, bool) == isinstance(right, bool) and left == right
