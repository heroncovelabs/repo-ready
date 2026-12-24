"""Apply RFC 6902 JSON Patch documents with RFC 6901 JSON Pointer validation.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patching is atomic: every operation runs against a deep
copy of the input, so when any operation fails a :class:`JsonPatchError` is
raised and nothing of the partial work is visible.  The caller's document and
patch are never mutated.

Pointers are parsed by :func:`parse_pointer`, which rejects pointers that do
not start with ``/`` and invalid escapes; ``~1`` decodes to ``/`` and ``~0``
to ``~``.  Array indices must be ``0`` or a decimal without leading zeros;
``-`` (one past the last element) is only accepted as an ``add`` target.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~(?![01])")
_MISSING = object()


class JsonPatchError(ValueError):
    """Raised when a pointer or patch operation is invalid or cannot apply."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    if _ESCAPE_RE.search(pointer):
        raise JsonPatchError(f"invalid escape sequence in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _array_index(container: list, token: str, pointer: str, *, allow_end: bool) -> int:
    """Return the list index named by ``token``, validating its range."""
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the member of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document, tokens: list[str], pointer: str):
    """Follow every token in ``tokens`` and return the value reached."""
    value = document
    for token in tokens:
        value = _child(value, token, pointer)
    return value


def resolve_pointer(document, pointer: str):
    """Return a deep copy of the value ``pointer`` refers to in ``document``."""
    return copy.deepcopy(_walk(document, parse_pointer(pointer), pointer))


def _json_equal(left, right) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return type(left) is type(right) and left == right


def _add(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _remove(document, tokens: list[str], pointer: str):
    """Remove the target of ``tokens`` and return the removed value."""
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _walk(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        return parent.pop(token)
    if isinstance(parent, list):
        return parent.pop(_array_index(parent, token, pointer, allow_end=False))
    raise JsonPatchError(f"parent of {pointer!r} is not a container")


def _replace(document, tokens: list[str], pointer: str, value):
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1], pointer)
    token = tokens[-1]
    if isinstance(parent, dict):
        if token not in parent:
            raise JsonPatchError(f"member {token!r} not found in {pointer!r}")
        parent[token] = value
    elif isinstance(parent, list):
        parent[_array_index(parent, token, pointer, allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return document


def _field(operation: dict, name: str):
    value = operation.get(name, _MISSING)
    if value is _MISSING:
        raise JsonPatchError(f"operation {operation.get('op')!r} requires {name!r}")
    return value


def _apply_operation(document, operation):
    """Apply one operation to ``document`` (mutated in place) and return the result."""
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation must be an object, got {type(operation).__name__}")
    op = _field(operation, "op")
    path = _field(operation, "path")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(_field(operation, "value")))
    if op == "remove":
        _remove(document, tokens, path)
        return document
    if op == "replace":
        return _replace(document, tokens, path, copy.deepcopy(_field(operation, "value")))
    if op == "test":
        if not _json_equal(_walk(document, tokens, path), _field(operation, "value")):
            raise JsonPatchError(f"test failed at {path!r}")
        return document
    if op in ("move", "copy"):
        source = _field(operation, "from")
        from_tokens = parse_pointer(source)
        if op == "copy":
            value = copy.deepcopy(_walk(document, from_tokens, source))
            return _add(document, tokens, path, value)
        if tokens == from_tokens:
            _walk(document, from_tokens, source)
            return document
        if tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {path!r}")
        value = _remove(document, from_tokens, source)
        return _add(document, tokens, path, value)
    raise JsonPatchError(f"unknown operation {op!r}")


def apply_patch(document, patch):
    """Apply the RFC 6902 ``patch`` to ``document`` and return the result.

    Args:
        document: Any JSON-compatible value; it is never mutated.
        patch: A list of operation dicts.

    Raises:
        JsonPatchError: When the patch is malformed or any operation fails.
            No partial result is produced.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index}: {exc}") from exc
    return result
