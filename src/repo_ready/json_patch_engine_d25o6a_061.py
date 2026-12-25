"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

Public API
----------
``parse_pointer(pointer)``
    Split an RFC 6901 JSON Pointer into unescaped reference tokens.  ``""``
    addresses the whole document and yields ``[]``; every other pointer must
    start with ``/``.  ``~1`` decodes to ``/`` and ``~0`` to ``~``; any other
    use of ``~`` is rejected.

``apply_patch(document, patch)``
    Apply the list of operations in ``patch`` to ``document`` and return the
    resulting document.  The input is never mutated: the operations run on a
    deep copy, so any failure leaves the caller's data untouched (atomic
    rollback) and raises :class:`PatchError`.  The returned document shares no
    structure with ``patch`` either.

Operations
----------
``add``      insert or overwrite a member, or insert into an array (``-`` appends).
``remove``   delete an existing member or array element.
``replace``  overwrite an existing member or array element.
``move``     remove ``from`` and add its value at ``path``.  ``from`` may not be
             a proper prefix of ``path`` (moving a value into its own descendant).
``copy``     add a deep copy of the value at ``from`` to ``path``.
``test``     succeed only when the value at ``path`` equals ``value``; JSON
             equality is used, so ``true`` never equals ``1``.

Array indices must be ``0`` or a decimal number without leading zeros and must
address an existing element (``add`` may also address the position just past
the end).  The whole document is the root: ``add`` and ``replace`` on ``""``
return the value, and ``remove`` on ``""`` is an error.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["OPERATIONS", "PatchError", "apply_patch", "parse_pointer"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class PatchError(ValueError):
    """Raised for malformed pointers, malformed operations and failed operations."""


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of an RFC 6901 ``pointer``.

    Raises ``TypeError`` when ``pointer`` is not a string and ``PatchError``
    when it is not empty and does not start with ``/``, or contains an invalid
    ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"invalid pointer {pointer!r}: must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise PatchError(f"invalid pointer {pointer!r}: bad '~' escape")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _list_index(container: list, token: str, pointer: str,
                allow_end: bool = False, allow_dash: bool = False) -> int:
    """Return the array position addressed by ``token``, validating it."""
    if allow_dash and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) + 1 if allow_end else len(container)
    if index >= limit:
        raise PatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _get(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        if isinstance(node, dict):
            if token not in node:
                raise PatchError(f"path not found: {pointer!r}")
            node = node[token]
        elif isinstance(node, list):
            node = node[_list_index(node, token, pointer)]
        else:
            raise PatchError(f"cannot descend into a scalar along {pointer!r}")
    return node


def _parent(document: Any, tokens: list[str], pointer: str) -> tuple[Any, str]:
    """Return the container holding the last token and that token."""
    parent = _get(document, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise PatchError(f"parent of {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent, last = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_list_index(parent, last, pointer, allow_end=True, allow_dash=True), value)
    return document


def _remove(document: Any, tokens: list[str], pointer: str) -> Any:
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent, last = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"path not found: {pointer!r}")
        del parent[last]
    else:
        del parent[_list_index(parent, last, pointer)]
    return document


def _replace(document: Any, tokens: list[str], value: Any, pointer: str) -> Any:
    if not tokens:
        return value
    parent, last = _parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"path not found: {pointer!r}")
        parent[last] = value
    else:
        parent[_list_index(parent, last, pointer)] = value
    return document


def _equal(left: Any, right: Any) -> bool:
    """JSON equality: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    return left is None and right is None


def _apply_one(document: Any, op: Any, pointer_hint: str) -> Any:
    if not isinstance(op, dict):
        raise PatchError("operation must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise PatchError(f"unknown operation {name!r}")
    path = op.get("path")
    if not isinstance(path, str):
        raise PatchError("operation 'path' must be a string")
    tokens = parse_pointer(path)
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchError(f"'{name}' requires a 'value' member")

    if name == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]), path)
    if name == "remove":
        return _remove(document, tokens, path)
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]), path)
    if name == "test":
        actual = _get(document, tokens, path)
        if not _equal(actual, op["value"]):
            raise PatchError(f"test failed at {path!r}")
        return document

    source = op.get("from")
    if not isinstance(source, str):
        raise PatchError(f"'{name}' requires a string 'from' member")
    from_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_get(document, from_tokens, source))
        return _add(document, tokens, value, path)

    # move
    if len(from_tokens) < len(tokens) and tokens[:len(from_tokens)] == from_tokens:
        raise PatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _get(document, from_tokens, source)
    document = _remove(document, from_tokens, source)
    return _add(document, tokens, value, path)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply the RFC 6902 operations in ``patch`` to a copy of ``document``.

    Returns the patched document.  Raises ``PatchError`` (leaving ``document``
    unchanged) when ``patch`` is not a list of valid operations or any
    operation fails.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    result = copy.deepcopy(document)
    for position, op in enumerate(patch):
        try:
            result = _apply_one(result, op, "")
        except PatchError as exc:
            raise PatchError(f"operation {position} failed: {exc}") from exc
    return result
