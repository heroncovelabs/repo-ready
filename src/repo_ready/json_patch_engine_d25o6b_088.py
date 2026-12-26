"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch`` never mutates its inputs. It works on a deep copy of the
document and returns the patched copy only if every operation succeeds; any
failure raises :class:`JsonPatchError` and leaves the caller's document
untouched (atomic rollback).

Pointer rules implemented:

* ``""`` addresses the whole document; any other pointer must start with
  ``/``.
* Reference tokens unescape ``~1`` to ``/`` and then ``~0`` to ``~``. Any other
  ``~`` sequence is an error.
* Array indices must be ``0`` or a decimal number without leading zeros.
  ``-`` is only valid as the target of ``add`` (append).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

__all__ = [
    "JsonPatchError",
    "apply_patch",
    "parse_pointer",
    "unescape_token",
    "escape_token",
    "resolve_pointer",
]

_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch, or failed operation."""


def escape_token(token: str) -> str:
    """Escape a single reference token per RFC 6901 (``~`` first, then ``/``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a single reference token per RFC 6901.

    ``~1`` becomes ``/`` and ``~0`` becomes ``~``; ``~1`` is handled first so
    that ``~01`` correctly decodes to ``~1``. Any other ``~`` is an error.
    """
    out = []
    i = 0
    n = len(token)
    while i < n:
        ch = token[i]
        if ch == "~":
            if i + 1 >= n or token[i + 1] not in "01":
                raise JsonPatchError(f"invalid escape sequence in pointer token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: Any) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def _array_index(container: list[Any], token: str, *, allow_end: bool) -> int:
    """Validate a reference token as an index into ``container``."""
    if not (token.isascii() and token.isdigit()):
        raise JsonPatchError(f"invalid array index {token!r}")
    if len(token) > 1 and token[0] == "0":
        raise JsonPatchError(f"array index has leading zero: {token!r}")
    index = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range")
    return index


def _get_child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot descend into scalar with token {token!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` within ``document``.

    The returned value is a reference into ``document``; it is not copied.
    """
    node = document
    for token in parse_pointer(pointer):
        node = _get_child(node, token)
    return node


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans are never equal to numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    return a == b


def _split_parent(pointer: str) -> tuple[Any, str]:
    """Return (parent-tokens, last-token) for a non-root pointer."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root path")
    return tokens[:-1], tokens[-1]


def _resolve_parent(root: Any, parent_tokens: list[str], pointer: str) -> Any:
    node = root
    for token in parent_tokens:
        if isinstance(node, (dict, list)):
            node = _get_child(node, token)
        else:
            raise JsonPatchError(f"missing parent for {pointer!r}")
    if not isinstance(node, (dict, list)):
        raise JsonPatchError(f"parent of {pointer!r} is not a container")
    return node


def _add(root: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(root, parent_tokens, pointer)
    if isinstance(parent, dict):
        parent[last] = value
    else:
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(parent, last, allow_end=True), value)
    return root


def _remove(root: Any, pointer: str) -> tuple[Any, Any]:
    if pointer == "":
        raise JsonPatchError("cannot remove the document root")
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(root, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        return root, parent.pop(last)
    if last == "-":
        raise JsonPatchError("'-' is not a valid index for remove")
    return root, parent.pop(_array_index(parent, last, allow_end=False))


def _replace(root: Any, pointer: str, value: Any) -> Any:
    if pointer == "":
        return value
    parent_tokens, last = _split_parent(pointer)
    parent = _resolve_parent(root, parent_tokens, pointer)
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} does not exist")
        parent[last] = value
    else:
        if last == "-":
            raise JsonPatchError("'-' is not a valid index for replace")
        parent[_array_index(parent, last, allow_end=False)] = value
    return root


def _require_str(op: dict[str, Any], key: str, index: int) -> str:
    if key not in op:
        raise JsonPatchError(f"operation {index} is missing '{key}'")
    if not isinstance(op[key], str):
        raise JsonPatchError(f"operation {index} '{key}' must be a string")
    return op[key]


def _apply_one(root: Any, op: dict[str, Any], index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = _require_str(op, "op", index)
    if name not in _OPS:
        raise JsonPatchError(f"operation {index} has unknown op {name!r}")
    path = _require_str(op, "path", index)

    if name in ("add", "replace", "test"):
        if "value" not in op:
            raise JsonPatchError(f"operation {index} ({name}) is missing 'value'")
        value = copy.deepcopy(op["value"])
    if name in ("move", "copy"):
        source = _require_str(op, "from", index)

    if name == "add":
        return _add(root, path, value)
    if name == "replace":
        resolve_pointer(root, path)  # target must exist
        return _replace(root, path, value)
    if name == "remove":
        root, _ = _remove(root, path)
        return root
    if name == "test":
        actual = resolve_pointer(root, path)
        if not _json_equal(actual, value):
            raise JsonPatchError(f"test failed at {path!r}")
        return root
    if name == "copy":
        item = copy.deepcopy(resolve_pointer(root, source))
        return _add(root, path, item)
    # move
    if path != source and path.startswith(source + "/"):
        raise JsonPatchError("cannot move a location into one of its own children")
    item = resolve_pointer(root, source)
    if path == source:
        return root
    root, _ = _remove(root, source)
    return _add(root, path, item)


def apply_patch(document: Any, patch: Sequence[Any]) -> Any:
    """Apply an RFC 6902 patch and return the new document.

    The input ``document`` and ``patch`` are not modified. If any operation
    fails, :class:`JsonPatchError` is raised and no partial result is returned.
    """
    if not isinstance(patch, (list, tuple)):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op, index)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} failed: {exc}") from None
    return working
