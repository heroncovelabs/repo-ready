"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` takes a JSON document (built from ``dict``, ``list``,
``str``, numbers, ``bool`` and ``None``) and a list of operation objects and
returns the patched document.  All six operations are supported: ``add``,
``remove``, ``replace``, ``move``, ``copy`` and ``test``.

Application is atomic.  Operations run against a deep copy of the input, so
when any operation fails a :class:`JsonPatchError` is raised, the partially
patched copy is discarded and the caller's document is left exactly as it
was.  The caller's patch list and values are never mutated either.

Pointers are validated strictly:

* a non-empty pointer must start with ``/``;
* ``~`` must be followed by ``0`` or ``1`` (``~0`` decodes to ``~`` and
  ``~1`` to ``/``, in that order of precedence);
* array indices must be ``0`` or a decimal without leading zeros and must be
  in range; ``-`` (past the end) is only accepted as the target of ``add``;
* every parent along the path must exist and be a container;
* ``move`` may not relocate a value into one of its own descendants.

Only the Python standard library is used.
"""

import copy
import re
from typing import Any, List, Sequence

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised when a pointer is invalid or a patch operation cannot apply."""


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must start with '/'")
    tokens = pointer[1:].split("/")
    for token in tokens:
        if _BAD_ESCAPE_RE.search(token):
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _array_index(container: list, token: str, pointer: str, allow_end: bool) -> int:
    """Return the list index named by ``token``; ``allow_end`` admits ``len``."""
    if token == "-" and allow_end:
        return len(container)
    limit = len(container) if allow_end else len(container) - 1
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"pointer {pointer!r}: invalid array index {token!r}")
    index = int(token)
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r}: array index {index} out of range")
    return index


def _child(node: Any, token: str, pointer: str) -> Any:
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"pointer {pointer!r}: member {token!r} not found")
        return node[token]
    if isinstance(node, list):
        return node[_array_index(node, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r}: cannot traverse into a scalar")


def _walk(doc: Any, tokens: Sequence[str], pointer: str) -> Any:
    node = doc
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` in ``doc`` without modifying ``doc``."""
    return _walk(doc, parse_pointer(pointer), pointer)


def _parent(doc: Any, tokens: Sequence[str], pointer: str) -> Any:
    parent = _walk(doc, tokens[:-1], pointer)
    if not isinstance(parent, (dict, list)):
        raise JsonPatchError(f"pointer {pointer!r}: parent is not a container")
    return parent


def _add(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    else:
        parent.insert(_array_index(parent, tokens[-1], pointer, allow_end=True), value)
    return doc


def _remove(doc: Any, pointer: str) -> Any:
    """Detach and return the value at ``pointer``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        return parent.pop(tokens[-1])
    return parent.pop(_array_index(parent, tokens[-1], pointer, allow_end=False))


def _replace(doc: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent(doc, tokens, pointer)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise JsonPatchError(f"pointer {pointer!r}: member {tokens[-1]!r} not found")
        parent[tokens[-1]] = value
    else:
        parent[_array_index(parent, tokens[-1], pointer, allow_end=False)] = value
    return doc


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values; unlike ``==``, booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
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
    return type(left) is type(right) and left == right


def _member(operation: dict, name: str, index: int) -> Any:
    if name not in operation:
        raise JsonPatchError(f"operation {index}: missing {name!r}")
    return operation[name]


def _apply_one(doc: Any, operation: Any, index: int) -> Any:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index}: must be an object")
    op = _member(operation, "op", index)
    path = _member(operation, "path", index)
    if not isinstance(path, str):
        raise JsonPatchError(f"operation {index}: 'path' must be a string")

    if op == "add":
        return _add(doc, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "remove":
        _remove(doc, path)
        return doc
    if op == "replace":
        return _replace(doc, path, copy.deepcopy(_member(operation, "value", index)))
    if op == "test":
        expected = _member(operation, "value", index)
        if not _json_equal(resolve_pointer(doc, path), expected):
            raise JsonPatchError(f"operation {index}: test failed at {path!r}")
        return doc
    if op in ("move", "copy"):
        source = _member(operation, "from", index)
        if not isinstance(source, str):
            raise JsonPatchError(f"operation {index}: 'from' must be a string")
        if op == "copy":
            return _add(doc, path, copy.deepcopy(resolve_pointer(doc, source)))
        source_tokens = parse_pointer(source)
        path_tokens = parse_pointer(path)
        if source_tokens == path_tokens:
            resolve_pointer(doc, source)
            return doc
        if path_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(
                f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
            )
        return _add(doc, path, _remove(doc, source))
    raise JsonPatchError(f"operation {index}: unknown op {op!r}")


def apply_patch(doc: Any, patch: Sequence[Any]) -> Any:
    """Return ``doc`` with ``patch`` applied, leaving the input untouched.

    Either every operation applies or :class:`JsonPatchError` is raised and
    no change is visible to the caller.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(doc)
    for index, operation in enumerate(patch):
        working = _apply_one(working, operation, index)
    return working
