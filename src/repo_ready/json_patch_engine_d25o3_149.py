"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer paths.

:func:`apply_patch` takes a JSON document (any JSON value) and a patch (a list
of operation objects) and returns a new document.  The caller's document and
patch are never mutated: the work is done on a deep copy, so a failure at any
operation leaves nothing changed and raises :class:`JsonPatchError`.  Rollback
is therefore atomic by construction.

Supported operations are ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0``
decodes to ``~`` (in that order); any other ``~`` is malformed.  Array indices
must be ``0`` or a decimal number without leading zeros.  The token ``-``
names the position past the last element and is valid only for ``add``.

Rules enforced beyond the RFC's text:

* a missing parent, a missing member for ``remove``/``replace``/``copy``/
  ``move``/``test`` source, or an out-of-range index is an error;
* ``move`` may not move a value into one of its own descendants;
* ``test`` compares JSON values by type, so ``true`` is not equal to ``1``;
* the root pointer ``""`` cannot be removed or moved.

Only the Python standard library is used; results are deterministic.
"""

import copy
import re

__all__ = ["JsonPatchError", "OPERATIONS", "apply_patch", "parse_pointer"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for a malformed pointer, malformed patch or failed operation."""


def parse_pointer(pointer):
    """Return the unescaped reference tokens of an RFC 6901 ``pointer``.

    ``""`` (the whole document) gives ``[]``.  Any other pointer must start
    with ``/``.  Raises :class:`JsonPatchError` for a non-string pointer, a
    pointer without a leading ``/`` or an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_TILDE_RE.search(raw):
            raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _is_container(value):
    return isinstance(value, (dict, list))


def _index(token, length, allow_end):
    """Convert an array ``token`` to an index valid for a list of ``length``."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("'-' index is only valid for add")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _step(container, token, allow_end=False):
    """Return the key or index addressed by ``token`` inside ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return token
    if isinstance(container, list):
        return _index(token, len(container), allow_end)
    raise JsonPatchError(f"cannot address {token!r} inside a scalar value")


def _get(document, tokens):
    """Return the value at ``tokens`` (not a copy)."""
    current = document
    for token in tokens:
        current = current[_step(current, token)]
    return current


def _parent(document, tokens):
    """Return the container holding the final token of ``tokens``."""
    if not tokens:
        raise JsonPatchError("the root has no parent")
    container = _get(document, tokens[:-1])
    if not _is_container(container):
        raise JsonPatchError("parent of the target is a scalar value")
    return container


def _add(document, tokens, value):
    if not tokens:
        return value
    container = _parent(document, tokens)
    last = tokens[-1]
    if isinstance(container, dict):
        container[last] = value
    else:
        container.insert(_index(last, len(container), allow_end=True), value)
    return document


def _replace(document, tokens, value):
    if not tokens:
        return value
    container = _parent(document, tokens)
    container[_step(container, tokens[-1])] = value
    return document


def _remove(document, tokens):
    if not tokens:
        raise JsonPatchError("the root document cannot be removed")
    container = _parent(document, tokens)
    del container[_step(container, tokens[-1])]
    return document


def _json_equal(left, right):
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if _is_container(left) or _is_container(right):
        return False
    return left == right


def _require_pointer(op, key):
    if key not in op:
        raise JsonPatchError(f"operation {op.get('op')!r} requires member {key!r}")
    return parse_pointer(op[key])


def _apply_one(document, op):
    """Apply one operation object to ``document`` and return the new document."""
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation must be an object, got {type(op).__name__}")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"unknown operation {name!r}")

    if name == "add":
        tokens = _require_pointer(op, "path")
        if "value" not in op:
            raise JsonPatchError("add requires member 'value'")
        return _add(document, tokens, copy.deepcopy(op["value"]))
    if name == "replace":
        tokens = _require_pointer(op, "path")
        if "value" not in op:
            raise JsonPatchError("replace requires member 'value'")
        return _replace(document, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, _require_pointer(op, "path"))
    if name == "test":
        tokens = _require_pointer(op, "path")
        if "value" not in op:
            raise JsonPatchError("test requires member 'value'")
        actual = _get(document, tokens)
        if not _json_equal(actual, op["value"]):
            raise JsonPatchError(f"test failed at {op['path']!r}")
        return document
    if name == "copy":
        source = _require_pointer(op, "from")
        tokens = _require_pointer(op, "path")
        value = copy.deepcopy(_get(document, source))
        return _add(document, tokens, value)

    # move
    source = _require_pointer(op, "from")
    tokens = _require_pointer(op, "path")
    if not source:
        raise JsonPatchError("the root document cannot be moved")
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise JsonPatchError("cannot move a value into one of its own descendants")
    value = _get(document, source)
    document = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document, patch):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: Any JSON value.  It is deep-copied; the caller's object is
            never modified.
        patch: A list of operation objects, each a dict with an ``op`` member
            (one of ``add``, ``remove``, ``replace``, ``move``, ``copy``,
            ``test``) and a ``path`` member, plus ``value`` (add, replace,
            test) or ``from`` (move, copy) as the operation requires.

    Returns:
        The patched document as a new value.

    Raises:
        JsonPatchError: if ``patch`` is not a list, or any operation is
            malformed or fails.  Because the work happens on a copy, the
            caller's document is unchanged on failure.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for position, op in enumerate(patch):
        try:
            result = _apply_one(result, op)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {position} failed: {exc}") from None
    return result
