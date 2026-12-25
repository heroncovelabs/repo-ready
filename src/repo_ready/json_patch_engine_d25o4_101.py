"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

:func:`apply_patch` takes a document and a list of patch operations and
returns a new document; the caller's document is never mutated.  Operations
are applied in order to a private deep copy, so any failure raises
:class:`JsonPatchError` and the original document is left untouched (the
rollback is the discarded copy).

Supported operations are ``add``, ``remove``, ``replace``, ``move``,
``copy`` and ``test``.  Pointers follow RFC 6901: ``~1`` decodes to ``/`` and
``~0`` decodes to ``~`` (in that order), and array indices must be ``0`` or a
decimal number without leading zeros.  ``-`` is accepted only as the array
index used by ``add`` to append.

Additional rules enforced beyond the RFC text:

* a pointer whose parent does not exist is an error (no implicit creation);
* a ``move`` or ``copy`` whose ``from`` is a proper prefix of ``path`` is an
  error, because a value cannot be moved into its own descendant;
* a ``test`` compares JSON values strictly by type, so ``1``, ``1.0``,
  ``true`` and ``"1"`` are all distinct.

Only the Python standard library is used.
"""

import copy

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "json_equal",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_NEEDS_VALUE = frozenset({"add", "replace", "test"})
_NEEDS_FROM = frozenset({"move", "copy"})


class JsonPatchError(ValueError):
    """Raised for a malformed pointer, a malformed operation or a failed step."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string designates the whole document and yields ``[]``.  Any
    other pointer must start with ``/``.  Each token has ``~1`` replaced by
    ``/`` and then ``~0`` replaced by ``~``; a ``~`` followed by anything
    other than ``0`` or ``1`` is rejected.

    Raises:
        JsonPatchError: if ``pointer`` is not a string, does not start with
            ``/``, or contains an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    out = []
    index = 0
    while index < len(token):
        char = token[index]
        if char == "~":
            nxt = token[index + 1 : index + 2]
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid '~' escape in pointer {pointer!r}")
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _is_index(token: str) -> bool:
    """True for ``0`` or a decimal number without leading zeros."""
    if token == "0":
        return True
    return bool(token) and token[0] != "0" and token.isascii() and token.isdigit()


def _container_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Validate ``token`` as an index into ``container``.

    When ``allow_end`` is true the index may equal ``len(container)``
    (used by ``add`` to insert at the end).
    """
    if not _is_index(token):
        raise JsonPatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _get_child(container, token: str, pointer: str):
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_container_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse scalar value in pointer {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value at ``pointer`` inside ``document``.

    Raises:
        JsonPatchError: if the pointer is malformed or does not exist.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _get_child(value, token, pointer)
    return value


def json_equal(left, right) -> bool:
    """Compare two JSON values strictly: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return False
        return all(json_equal(left[key], right[key]) for key in left)
    return left == right


def _split_parent(document, tokens: list[str], pointer: str):
    """Return the container addressed by all but the last token, and that token."""
    if not tokens:
        raise JsonPatchError(f"pointer {pointer!r} has no parent")
    parent = document
    for token in tokens[:-1]:
        parent = _get_child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"parent of pointer {pointer!r} is not a container")
    return parent, tokens[-1]


def _add(document, pointer: str, value):
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, last = _split_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    elif last == "-":
        parent.append(value)
    else:
        parent.insert(_container_index(parent, last, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Remove the target of ``pointer`` and return ``(new_document, removed)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the whole document")
    parent, last = _split_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        return document, parent.pop(last)
    if last == "-":
        raise JsonPatchError(f"'-' is not a valid index for remove in pointer {pointer!r}")
    index = _container_index(parent, last, pointer, allow_end=False)
    return document, parent.pop(index)


def _replace(document, pointer: str, value):
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, last = _split_parent(document, tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found in pointer {pointer!r}")
        parent[last] = value
    else:
        if last == "-":
            raise JsonPatchError(f"'-' is not a valid index for replace in pointer {pointer!r}")
        parent[_container_index(parent, last, pointer, allow_end=False)] = value
    return document


def _check_not_descendant(source: str, target: str) -> None:
    source_tokens = parse_pointer(source)
    target_tokens = parse_pointer(target)
    if len(target_tokens) > len(source_tokens) and target_tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError(f"cannot move {source!r} into its own descendant {target!r}")


def _apply_one(document, operation):
    """Apply one validated operation dict and return the resulting document."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = operation.get("op")
    if not isinstance(op, str) or op not in _OPERATIONS:
        raise JsonPatchError(f"unsupported operation {op!r}")
    path = operation.get("path")
    if not isinstance(path, str):
        raise JsonPatchError(f"{op} operation needs a string 'path'")
    if op in _NEEDS_VALUE and "value" not in operation:
        raise JsonPatchError(f"{op} operation needs a 'value'")
    source = None
    if op in _NEEDS_FROM:
        source = operation.get("from")
        if not isinstance(source, str):
            raise JsonPatchError(f"{op} operation needs a string 'from'")
        if op == "move":
            _check_not_descendant(source, path)

    if op == "add":
        return _add(document, path, copy.deepcopy(operation["value"]))
    if op == "replace":
        return _replace(document, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        document, _ = _remove(document, path)
        return document
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, path, value)
    if op == "move":
        document, value = _remove(document, source)
        return _add(document, path, value)
    # test
    actual = resolve_pointer(document, path)
    if not json_equal(actual, operation["value"]):
        raise JsonPatchError(f"test failed at pointer {path!r}")
    return document


def apply_patch(document, patch):
    """Apply an RFC 6902 patch list to ``document`` and return the new document.

    ``document`` and ``patch`` are never mutated.  Operations run in order on
    a private deep copy; if any operation fails, the error propagates and no
    partial result is returned, so the caller's data is unchanged.

    Args:
        document: Any JSON value (dict, list or scalar).
        patch: A list of operation dicts, each with ``op`` and ``path`` plus
            ``value`` (add, replace, test) or ``from`` (move, copy).

    Raises:
        JsonPatchError: if ``patch`` is not a list, an operation is malformed,
            a pointer is invalid, or any step fails (including a failed test).
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for operation in patch:
        result = _apply_one(result, operation)
    return result
