"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  Patches are atomic: every operation works on a private
deep copy, so if any operation fails a :class:`JsonPatchError` is raised and
neither the caller's document nor any partially patched state escapes.  The
caller's document and patch are never mutated.

Pointers are validated strictly: they must be empty (the whole document) or
start with ``/``; ``~`` must be followed by ``0`` or ``1``; array indices must
be ``0`` or a decimal number without leading zeros, and ``-`` (past the end)
is accepted only as the target of ``add``, ``move`` or ``copy``.  Parents must
exist, and ``move`` refuses to place a value inside its own descendant.

Only the Python standard library is used.
"""

import copy
from typing import Any

__all__ = ["JsonPatchError", "apply_patch", "parse_pointer", "resolve_pointer"]

_REQUIRED_MEMBERS = {
    "add": ("value",),
    "remove": (),
    "replace": ("value",),
    "move": ("from",),
    "copy": ("from",),
    "test": ("value",),
}


class JsonPatchError(ValueError):
    """Raised when a pointer or patch is invalid or cannot be applied."""


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(token: str, pointer: str) -> str:
    parts = token.split("~")
    for part in parts[1:]:
        if not part or part[0] not in "01":
            raise JsonPatchError(f"pointer {pointer!r} has an invalid '~' escape")
    # Decode ~1 before ~0 so that "~01" yields "~1" rather than "/".
    return token.replace("~1", "/").replace("~0", "~")


def _array_index(array: list, token: str, pointer: str, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError(f"pointer {pointer!r} uses '-' where an element is required")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPatchError(f"pointer {pointer!r} has invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"pointer {pointer!r} index {index} is out of range")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"pointer {pointer!r} references missing member {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, pointer, allow_end=False)]
    raise JsonPatchError(f"pointer {pointer!r} traverses into a non-container value")


def _walk(document: Any, tokens: list[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` within ``document`` without copying it."""
    return _walk(document, parse_pointer(pointer), pointer)


def _json_equal(left: Any, right: Any) -> bool:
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
    return type(left) is type(right) and left == right


class _Patcher:
    def __init__(self, document: Any) -> None:
        self.document = document

    def add(self, pointer: str, value: Any) -> None:
        tokens = parse_pointer(pointer)
        if not tokens:
            self.document = value
            return
        parent = _walk(self.document, tokens[:-1], pointer)
        token = tokens[-1]
        if isinstance(parent, dict):
            parent[token] = value
        elif isinstance(parent, list):
            parent.insert(_array_index(parent, token, pointer, allow_end=True), value)
        else:
            raise JsonPatchError(f"pointer {pointer!r} parent is not a container")

    def remove(self, pointer: str) -> Any:
        tokens = parse_pointer(pointer)
        if not tokens:
            raise JsonPatchError("cannot remove the whole document")
        parent = _walk(self.document, tokens[:-1], pointer)
        token = tokens[-1]
        if isinstance(parent, dict):
            if token not in parent:
                raise JsonPatchError(f"pointer {pointer!r} references missing member {token!r}")
            return parent.pop(token)
        if isinstance(parent, list):
            return parent.pop(_array_index(parent, token, pointer, allow_end=False))
        raise JsonPatchError(f"pointer {pointer!r} parent is not a container")

    def replace(self, pointer: str, value: Any) -> None:
        tokens = parse_pointer(pointer)
        if not tokens:
            self.document = value
            return
        parent = _walk(self.document, tokens[:-1], pointer)
        token = tokens[-1]
        _child(parent, token, pointer)  # the target must already exist
        if isinstance(parent, list):
            parent[int(token)] = value
        else:
            parent[token] = value

    def move(self, source: str, pointer: str) -> None:
        source_tokens = parse_pointer(source)
        target_tokens = parse_pointer(pointer)
        if source_tokens == target_tokens:
            resolve_pointer(self.document, source)
            return
        if target_tokens[: len(source_tokens)] == source_tokens:
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
        self.add(pointer, self.remove(source))

    def copy(self, source: str, pointer: str) -> None:
        self.add(pointer, copy.deepcopy(resolve_pointer(self.document, source)))

    def test(self, pointer: str, value: Any) -> None:
        if not _json_equal(resolve_pointer(self.document, pointer), value):
            raise JsonPatchError(f"test failed at {pointer!r}")


def _validate_operation(index: int, operation: Any) -> str:
    if not isinstance(operation, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    op = operation.get("op")
    if op not in _REQUIRED_MEMBERS:
        raise JsonPatchError(f"operation {index} has unknown op {op!r}")
    for member in ("path",) + _REQUIRED_MEMBERS[op]:
        if member not in operation:
            raise JsonPatchError(f"operation {index} ({op}) is missing {member!r}")
    for member in ("path", "from"):
        if member in operation and not isinstance(operation[member], str):
            raise JsonPatchError(f"operation {index} ({op}) {member!r} must be a string")
    return op


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Return ``document`` with ``patch`` applied, leaving the input untouched.

    The patch is applied atomically: on any failure a :class:`JsonPatchError`
    is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    patcher = _Patcher(copy.deepcopy(document))
    for index, operation in enumerate(patch):
        op = _validate_operation(index, operation)
        path = operation["path"]
        try:
            if op in ("add", "replace", "test"):
                getattr(patcher, op)(path, copy.deepcopy(operation["value"]))
            elif op == "remove":
                patcher.remove(path)
            else:
                getattr(patcher, op)(operation["from"], path)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({op}) failed: {exc}") from exc
    return patcher.document
