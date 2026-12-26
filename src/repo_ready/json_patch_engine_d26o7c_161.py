"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

The public entry point is :func:`apply_patch`.  It never mutates the document
it receives: every operation runs against a deep copy, and the copy is only
returned when all operations succeed.  Any failure raises
:class:`JsonPatchError`, so the caller's document is left exactly as it was
(atomic rollback).

Pointers
--------
``parse_pointer`` splits a JSON Pointer into reference tokens.  The empty
string designates the whole document.  Otherwise the pointer must start with
``/``; ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``, and any other
``~`` sequence is rejected.

Array indices must be ``0`` or a decimal number without leading zeros.  The
token ``-`` means "one past the last element" and is only valid for ``add``.

Operations
----------
``add``, ``remove``, ``replace``, ``move``, ``copy`` and ``test`` behave as
described in RFC 6902.  Additional rules enforced here:

* a parent of the target must exist (no implicit creation);
* a ``move`` may not move a location into one of its own descendants;
* ``remove`` and ``replace`` require the target to exist;
* ``test`` compares JSON values strictly, so ``true`` never equals ``1``.
"""

import copy
import re

__all__ = ["JsonPatchError", "PointerError", "apply_patch", "parse_pointer", "unescape_token"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")
_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Raised when a patch is malformed or cannot be applied."""


class PointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` becomes ``/`` and ``~0`` becomes ``~``."""
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    if _BAD_TILDE_RE.search(token):
        raise PointerError(f"invalid escape sequence in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    ``""`` gives ``[]`` (the whole document); ``"/"`` gives ``[""]``.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, allow_end: bool) -> int:
    """Validate an array index token against an array of ``length`` items."""
    if not _INDEX_RE.fullmatch(token):
        raise PointerError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range for length {length}")
    return index


def _step(container, token: str):
    """Return the existing child of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"missing member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise PointerError(f"cannot descend into a scalar at {token!r}")


def _resolve(document, tokens: list[str]):
    """Return the value that ``tokens`` designate inside ``document``."""
    node = document
    for token in tokens:
        node = _step(node, token)
    return node


def _add(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise PointerError(f"cannot add into a scalar at {last!r}")
    return document


def _remove(document, tokens: list[str]):
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing member {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent), allow_end=False)]
    else:
        raise PointerError(f"cannot remove from a scalar at {last!r}")
    return document


def _replace(document, tokens: list[str], value):
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PointerError(f"missing member {last!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent), allow_end=False)] = value
    else:
        raise PointerError(f"cannot replace inside a scalar at {last!r}")
    return document


def _json_equal(left, right) -> bool:
    """Strict JSON equality: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _require(op: dict, name: str):
    if name not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {name!r}")
    return op[name]


def _apply_one(document, op):
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")
    path = _require(op, "path")
    if not isinstance(path, str):
        raise JsonPatchError("path must be a string")
    tokens = parse_pointer(path)

    if name in ("move", "copy"):
        source = _require(op, "from")
        if not isinstance(source, str):
            raise JsonPatchError("from must be a string")
        source_tokens = parse_pointer(source)

    if name == "add":
        return _add(document, tokens, copy.deepcopy(_require(op, "value")))
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(op, "value")))
    if name == "remove":
        return _remove(document, tokens)
    if name == "test":
        expected = _require(op, "value")
        actual = _resolve(document, tokens)
        if not _json_equal(actual, expected):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if name == "copy":
        value = copy.deepcopy(_resolve(document, source_tokens))
        return _add(document, tokens, value)

    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = _resolve(document, source_tokens)
    document = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document, patch):
    """Apply the RFC 6902 operations in ``patch`` to ``document``.

    Args:
        document: JSON-compatible value (dicts, lists, strings, numbers,
            booleans and ``None``).  It is never modified.
        patch: A list of operation objects, each with an ``op`` member and a
            ``path`` member, plus ``value`` (add, replace, test) or ``from``
            (move, copy) as the operation requires.

    Returns:
        A new document with every operation applied in order.

    Raises:
        JsonPatchError: The patch is malformed, an operation fails, or a
            ``test`` does not match.  The error message names the failing
            operation index.  ``document`` is left unchanged.
        TypeError: ``patch`` is not a list.
    """
    if not isinstance(patch, list):
        raise TypeError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return result
