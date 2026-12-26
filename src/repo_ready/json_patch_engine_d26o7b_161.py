"""Apply RFC 6902 JSON Patch documents addressed by RFC 6901 JSON Pointers.

:func:`apply_patch` applies a list of operations (``add``, ``remove``,
``replace``, ``move``, ``copy`` and ``test``) to a JSON document and returns
the patched result.  The caller's document is never mutated: the patch runs
against a deep copy, and if any operation fails the working copy is
discarded, so either every operation takes effect or none does.

Pointers are parsed by :func:`parse_pointer`.  ``~1`` decodes to ``/`` and
``~0`` to ``~`` (in that order, so ``~01`` is the literal ``~1``); any other
``~`` sequence is rejected.  Array indices must be ``0`` or a decimal number
without leading zeros; ``-`` (one past the last element) is accepted only as
the target of ``add``.

Failures raise :class:`JsonPointerError` for malformed or unresolvable
pointers and :class:`JsonPatchError` for malformed operations, failed
``test`` operations and illegal moves.  Both derive from :class:`ValueError`.
"""

import copy
from typing import Any, List, Sequence

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]


class JsonPatchError(ValueError):
    """A patch operation is malformed or cannot be applied."""


class JsonPointerError(JsonPatchError):
    """A JSON Pointer is malformed or does not resolve."""


def parse_pointer(pointer: str) -> List[str]:
    """Split ``pointer`` into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer {pointer!r} must be empty or start with '/'")
    tokens = []
    for raw in pointer[1:].split("/"):
        stripped = raw.replace("~0", "").replace("~1", "")
        if "~" in stripped:
            raise JsonPointerError(f"invalid escape sequence in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, array: list, pointer: str, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPointerError(f"'-' is not a valid index here in {pointer!r}")
    if not token.isdigit() or not token.isascii() or (len(token) > 1 and token[0] == "0"):
        raise JsonPointerError(f"invalid array index {token!r} in {pointer!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPointerError(f"array index {index} out of range in {pointer!r}")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise JsonPointerError(f"cannot traverse into a scalar at {pointer!r}")


def _walk(document: Any, tokens: Sequence[str], pointer: str) -> Any:
    node = document
    for token in tokens:
        node = _child(node, token, pointer)
    return node


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value ``pointer`` refers to inside ``document``."""
    return _walk(document, parse_pointer(pointer), pointer)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_equal, left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


class _Patcher:
    def __init__(self, document: Any) -> None:
        self.document = document

    def get(self, pointer: str) -> Any:
        return resolve_pointer(self.document, pointer)

    def _parent(self, pointer: str) -> tuple:
        tokens = parse_pointer(pointer)
        parent = _walk(self.document, tokens[:-1], pointer)
        if not isinstance(parent, (dict, list)):
            raise JsonPointerError(f"parent of {pointer!r} is not a container")
        return parent, tokens[-1]

    def add(self, pointer: str, value: Any) -> None:
        if pointer == "":
            self.document = value
            return
        parent, token = self._parent(pointer)
        if isinstance(parent, dict):
            parent[token] = value
        else:
            parent.insert(_array_index(token, parent, pointer, allow_end=True), value)

    def remove(self, pointer: str) -> Any:
        if pointer == "":
            raise JsonPatchError("cannot remove the document root")
        parent, token = self._parent(pointer)
        if isinstance(parent, dict):
            if token not in parent:
                raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
            return parent.pop(token)
        return parent.pop(_array_index(token, parent, pointer, allow_end=False))

    def replace(self, pointer: str, value: Any) -> None:
        if pointer == "":
            self.document = value
            return
        parent, token = self._parent(pointer)
        if isinstance(parent, dict):
            if token not in parent:
                raise JsonPointerError(f"member {token!r} not found in {pointer!r}")
            parent[token] = value
        else:
            parent[_array_index(token, parent, pointer, allow_end=False)] = value

    def move(self, source: str, pointer: str) -> None:
        source_tokens = parse_pointer(source)
        target_tokens = parse_pointer(pointer)
        if (
            len(target_tokens) > len(source_tokens)
            and target_tokens[: len(source_tokens)] == source_tokens
        ):
            raise JsonPatchError(f"cannot move {source!r} into its own descendant {pointer!r}")
        if source_tokens == target_tokens:
            self.get(source)
            return
        self.add(pointer, self.remove(source))

    def copy(self, source: str, pointer: str) -> None:
        self.add(pointer, copy.deepcopy(self.get(source)))

    def test(self, pointer: str, value: Any) -> None:
        if not _json_equal(self.get(pointer), value):
            raise JsonPatchError(f"test failed at {pointer!r}")


def _require(operation: dict, member: str) -> Any:
    if member not in operation:
        raise JsonPatchError(f"missing member {member!r}")
    return operation[member]


def _apply_operation(patcher: _Patcher, operation: Any) -> None:
    if not isinstance(operation, dict):
        raise JsonPatchError("operation must be an object")
    op = _require(operation, "op")
    path = _require(operation, "path")
    if op in ("add", "replace", "test"):
        value = copy.deepcopy(_require(operation, "value"))
        getattr(patcher, op)(path, value)
    elif op == "remove":
        patcher.remove(path)
    elif op in ("move", "copy"):
        getattr(patcher, op)(_require(operation, "from"), path)
    else:
        raise JsonPatchError(f"unknown op {op!r}")


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Return ``document`` with ``patch`` applied atomically.

    ``document`` is left untouched.  If any operation fails, the partially
    patched working copy is discarded and the error is re-raised, annotated
    with the index of the failing operation.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    patcher = _Patcher(copy.deepcopy(document))
    for index, operation in enumerate(patch):
        try:
            _apply_operation(patcher, operation)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return patcher.document
