"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` never mutates its inputs. It works on a deep copy of the
document and only returns the new document when every operation succeeded;
any failure raises ``JsonPatchError`` and the caller's document is unchanged.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Sequence

__all__ = [
    "JsonPatchError",
    "PatchTestFailed",
    "parse_pointer",
    "escape_token",
    "unescape_token",
    "resolve_pointer",
    "validate_pointer",
    "json_equal",
    "apply_patch",
]

_VALID_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")


class JsonPatchError(Exception):
    """Raised for any invalid pointer, invalid patch or failed operation."""


class PatchTestFailed(JsonPatchError):
    """Raised when a ``test`` operation does not match."""


def unescape_token(token: str) -> str:
    """Decode a single RFC 6901 reference token (``~1`` -> ``/``, ``~0`` -> ``~``)."""
    out = []
    i = 0
    while i < len(token):
        ch = token[i]
        if ch == "~":
            nxt = token[i + 1] if i + 1 < len(token) else ""
            if nxt == "0":
                out.append("~")
            elif nxt == "1":
                out.append("/")
            else:
                raise JsonPatchError(f"invalid escape sequence in token {token!r}")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def escape_token(token: str) -> str:
    """Encode a raw key as an RFC 6901 reference token."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    ``""`` refers to the whole document and yields ``[]``. Any non-empty
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def validate_pointer(pointer: str) -> None:
    """Raise ``JsonPatchError`` if ``pointer`` is not a well-formed RFC 6901 pointer."""
    parse_pointer(pointer)


def _array_index(token: str, length: int, allow_end: bool) -> int:
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {length})")
    return index


def _child(container: Any, token: str, pointer: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"key {token!r} not found at {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise JsonPatchError(f"cannot traverse into scalar at {pointer!r}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value referenced by ``pointer`` within ``document``."""
    node = document
    for token in parse_pointer(pointer):
        node = _child(node, token, pointer)
    return node


def json_equal(a: Any, b: Any) -> bool:
    """JSON equality where booleans never equal numbers (``True != 1``)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _parent_and_key(document: Any, pointer: str) -> tuple:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("operation requires a non-root pointer")
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    return parent, tokens[-1]


def _add(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, key = _parent_and_key(doc, path)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _remove(doc: Any, path: str) -> Any:
    if path == "":
        raise JsonPatchError("cannot remove the document root")
    parent, key = _parent_and_key(doc, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"key {key!r} not found at {path!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _replace(doc: Any, path: str, value: Any) -> Any:
    if path == "":
        return value
    parent, key = _parent_and_key(doc, path)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"key {key!r} not found at {path!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError(f"parent of {path!r} is not a container")
    return doc


def _test(doc: Any, path: str, value: Any) -> Any:
    actual = resolve_pointer(doc, path)
    if not json_equal(actual, value):
        raise PatchTestFailed(f"test failed at {path!r}")
    return doc


def _require(op: dict, key: str, index: int) -> Any:
    if key not in op:
        raise JsonPatchError(f"operation {index} ({op.get('op')}) missing '{key}'")
    return op[key]


def _check_str(value: Any, key: str, index: int) -> str:
    if not isinstance(value, str):
        raise JsonPatchError(f"operation {index} '{key}' must be a string")
    return value


def apply_patch(document: Any, patch: Sequence[dict]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    The input ``document`` and ``patch`` are never modified. If any operation
    fails, a ``JsonPatchError`` (or ``PatchTestFailed``) is raised and no
    partial result escapes, so the caller's state is effectively rolled back.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for index, op in enumerate(patch):
        if not isinstance(op, dict):
            raise JsonPatchError(f"operation {index} must be an object")
        name = _require(op, "op", index)
        if name not in _VALID_OPS:
            raise JsonPatchError(f"operation {index} has unknown op {name!r}")
        path = _check_str(_require(op, "path", index), "path", index)
        validate_pointer(path)

        if name in ("add", "replace", "test"):
            value = copy.deepcopy(_require(op, "value", index))
            if name == "add":
                work = _add(work, path, value)
            elif name == "replace":
                work = _replace(work, path, value)
            else:
                work = _test(work, path, value)
        elif name == "remove":
            work = _remove(work, path)
        else:  # move / copy
            source = _check_str(_require(op, "from", index), "from", index)
            validate_pointer(source)
            if name == "move":
                if path != source and path.startswith(source + "/"):
                    raise JsonPatchError(
                        f"cannot move {source!r} into its own descendant {path!r}"
                    )
                moved = resolve_pointer(work, source)
                work = _remove(work, source)
                work = _add(work, path, moved)
            else:
                copied = copy.deepcopy(resolve_pointer(work, source))
                work = _add(work, path, copied)
    return work
