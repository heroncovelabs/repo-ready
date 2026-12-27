"""Apply RFC 6902 JSON Patch documents with atomic rollback.

JSON Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0`` to ``~``
(in that order), the empty pointer refers to the whole document, and array
indices are decimal integers without leading zeros.  Any other ``~`` escape
is malformed.

:func:`apply_patch` never mutates its inputs.  It works on a deep copy of the
target document and returns the patched copy only when every operation
succeeds; on any failure a :class:`PatchError` is raised and the caller's
document is untouched, which is the atomic rollback guarantee.

Operations
----------
``add``      insert a member, or insert before an array index (``-`` appends).
``remove``   delete the value at ``path``; it must exist.
``replace``  overwrite the value at ``path``; it must exist.
``move``     remove the value at ``from`` and add it at ``path``.  ``path``
             must not lie inside ``from``.
``copy``     add a copy of the value at ``from`` to ``path``.
``test``     succeed only when the value at ``path`` equals ``value``.

Equality for ``test`` is JSON equality: ``true`` never equals ``1`` and
``1`` equals ``1.0``.

Only the Python standard library is used; results are deterministic.
"""

import copy
import re

__all__ = ["JsonPointerError", "PatchError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPointerError(ValueError):
    """Raised for a malformed JSON Pointer string."""


class PatchError(ValueError):
    """Raised when a patch is malformed or an operation cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    Args:
        pointer: A ``str``.  ``""`` yields ``[]`` (the whole document); any
            other value must start with ``/``.

    Raises:
        TypeError: when ``pointer`` is not a ``str``.
        JsonPointerError: when the pointer does not start with ``/`` or
            contains an escape other than ``~0`` or ``~1``.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw) or raw.endswith("~"):
            raise JsonPointerError(f"invalid escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _is_container(value: object) -> bool:
    return isinstance(value, (dict, list))


def _index(token: str, container: list, pointer: str, allow_end: bool) -> int:
    """Validate an array index token and return it as an ``int``."""
    if token == "-" and allow_end:
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r} in {pointer!r}")
    position = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if position > limit:
        raise PatchError(f"array index {position} out of range in {pointer!r}")
    return position


def _resolve_parent(document: object, tokens: list[str], pointer: str) -> object:
    """Return the container that holds the value addressed by ``tokens``."""
    node = document
    for token in tokens[:-1]:
        if isinstance(node, dict):
            if token not in node:
                raise PatchError(f"missing parent member {token!r} in {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, node, pointer, allow_end=False)]
        else:
            raise PatchError(f"cannot traverse scalar at {token!r} in {pointer!r}")
    return node


def _get(document: object, tokens: list[str], pointer: str) -> object:
    """Return the value addressed by ``tokens`` or raise :class:`PatchError`."""
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchError(f"missing member {token!r} in {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_index(token, node, pointer, allow_end=False)]
        else:
            raise PatchError(f"cannot traverse scalar at {token!r} in {pointer!r}")
    return node


def _json_equal(left: object, right: object) -> bool:
    """JSON equality: booleans never equal numbers, numbers compare by value."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if type(left) is not type(right):
        return False
    return left == right


def _add(document: object, tokens: list[str], value: object, pointer: str) -> object:
    if not tokens:
        return value
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, parent, pointer, allow_end=True), value)
    else:
        raise PatchError(f"cannot add into scalar parent of {pointer!r}")
    return document


def _remove(document: object, tokens: list[str], pointer: str) -> object:
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"missing member {last!r} in {pointer!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, parent, pointer, allow_end=False)]
    else:
        raise PatchError(f"cannot remove from scalar parent of {pointer!r}")
    return document


def _replace(document: object, tokens: list[str], value: object, pointer: str) -> object:
    if not tokens:
        return value
    _get(document, tokens, pointer)  # the target must already exist
    parent = _resolve_parent(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_index(last, parent, pointer, allow_end=False)] = value
    return document


def _check_object(op: object, index: int) -> dict:
    if not isinstance(op, dict):
        raise PatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise PatchError(f"operation {index} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchError(f"operation {index} needs a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchError(f"operation {index} ({name}) needs a 'value'")
    if name in ("move", "copy") and not isinstance(op.get("from"), str):
        raise PatchError(f"operation {index} ({name}) needs a string 'from'")
    return op


def _tokens(pointer: str) -> list[str]:
    try:
        return parse_pointer(pointer)
    except JsonPointerError as exc:
        raise PatchError(str(exc)) from exc


def _apply_one(document: object, op: dict, index: int) -> object:
    name = op["op"]
    pointer = op["path"]
    tokens = _tokens(pointer)
    if name == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]), pointer)
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]), pointer)
    if name == "remove":
        return _remove(document, tokens, pointer)
    if name == "test":
        actual = _get(document, tokens, pointer)
        if not _json_equal(actual, op["value"]):
            raise PatchError(f"test failed at {pointer!r}")
        return document

    source = op["from"]
    source_tokens = _tokens(source)
    if name == "copy":
        value = copy.deepcopy(_get(document, source_tokens, source))
        return _add(document, tokens, value, pointer)

    # move
    if len(source_tokens) < len(tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise PatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
    value = _get(document, source_tokens, source)
    document = _remove(document, source_tokens, source)
    return _add(document, tokens, value, pointer)


def apply_patch(document: object, patch: list) -> object:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the result.

    The inputs are never modified.  Operations run in order on a deep copy;
    if any operation fails the whole patch is rolled back and the error is
    raised, so no partial result escapes.

    Args:
        document: Any JSON value (dict, list, str, number, bool or None).
        patch: A list of operation objects, each with an ``op`` naming one of
            ``add``, ``remove``, ``replace``, ``move``, ``copy`` or ``test``,
            a string ``path``, plus ``value`` (add, replace, test) or a string
            ``from`` (move, copy).

    Raises:
        PatchError: when the patch is malformed or any operation fails.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, raw in enumerate(patch):
        op = _check_object(raw, index)
        try:
            working = _apply_one(working, op, index)
        except PatchError as exc:
            raise PatchError(f"operation {index} failed: {exc}") from exc
    return working
