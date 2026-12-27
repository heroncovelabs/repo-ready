"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer validation.

Public API:

- ``unescape_token`` / ``escape_token``: RFC 6901 token (de)escaping (``~1`` -> ``/``,
  ``~0`` -> ``~``).
- ``parse_pointer`` / ``validate_pointer``: split and validate a JSON Pointer.
- ``resolve_pointer``: read the value a pointer refers to.
- ``apply_patch``: apply an RFC 6902 patch document (a list of operations) to a
  document. The caller's input is never mutated. The patch is applied to a deep
  copy, so any failure leaves nothing changed and raises ``PatchError``
  (atomic rollback). Returns the new document.

Errors are reported as ``PointerError`` (malformed pointers) or ``PatchError``
(failed operations, including failed ``test`` operations); ``PointerError``
is a subclass of ``PatchError``.
"""

from __future__ import annotations

import copy
from typing import Any

__all__ = [
    "PatchError",
    "PointerError",
    "apply_patch",
    "escape_token",
    "parse_pointer",
    "resolve_pointer",
    "unescape_token",
    "validate_pointer",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")


class PatchError(Exception):
    """Raised when a patch operation cannot be applied."""


class PointerError(PatchError):
    """Raised when a JSON Pointer is syntactically invalid or does not resolve."""


def escape_token(token: str) -> str:
    """Escape a reference token per RFC 6901 (``~`` -> ``~0``, ``/`` -> ``~1``)."""
    return token.replace("~", "~0").replace("/", "~1")


def unescape_token(token: str) -> str:
    """Unescape a reference token per RFC 6901.

    ``~1`` is replaced by ``/`` first, then ``~0`` by ``~``, so ``~01`` becomes
    ``~1``. Any ``~`` not followed by ``0`` or ``1`` is invalid.
    """
    i = 0
    out: list[str] = []
    while i < len(token):
        ch = token[i]
        if ch == "~":
            if i + 1 >= len(token) or token[i + 1] not in "01":
                raise PointerError(f"invalid escape in reference token {token!r}")
            out.append("/" if token[i + 1] == "1" else "~")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_pointer(pointer: str) -> list[str]:
    """Return the unescaped reference tokens of a JSON Pointer.

    ``""`` (the whole document) gives ``[]``. A non-empty pointer must start with
    ``/``; otherwise ``PointerError`` is raised.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"JSON Pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"JSON Pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def validate_pointer(pointer: str) -> None:
    """Raise ``PointerError`` if ``pointer`` is not a valid RFC 6901 pointer."""
    parse_pointer(pointer)


def _is_index(token: str) -> bool:
    """True for a valid array index: ``0`` or a digit string without leading zeros."""
    return token == "0" or (token.isdigit() and token.isascii() and not token.startswith("0"))


def _array_index(token: str, length: int, *, allow_end: bool, where: str) -> int:
    if not _is_index(token):
        raise PointerError(f"invalid array index {token!r} at {where}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PointerError(f"array index {index} out of range at {where}")
    return index


def _get_child(container: Any, token: str, where: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise PointerError(f"member {token!r} not found at {where}")
        return container[token]
    if isinstance(container, list):
        index = _array_index(token, len(container), allow_end=False, where=where)
        return container[index]
    raise PointerError(f"cannot traverse into scalar at {where}")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` refers to inside ``document``."""
    node = document
    path = ""
    for token in parse_pointer(pointer):
        path += "/" + escape_token(token)
        node = _get_child(node, token, path)
    return node


def _parent_and_key(document: Any, pointer: str) -> tuple[Any, str]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PointerError("operation requires a non-root path")
    parent_pointer = "/" + "/".join(escape_token(t) for t in tokens[:-1])
    if len(tokens) == 1:
        parent_pointer = ""
    parent = resolve_pointer(document, parent_pointer)
    return parent, tokens[-1]


def _is_prefix_of(prefix: str, pointer: str) -> bool:
    """True if ``pointer`` is ``prefix`` itself or lies beneath it."""
    return pointer == prefix or pointer.startswith(prefix + "/")


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; containers compare recursively."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    return a == b


def _add(document: Any, pointer: str, value: Any) -> Any:
    tokens = parse_pointer(pointer)
    if not tokens:
        return copy.deepcopy(value)
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            index = _array_index(key, len(parent), allow_end=True, where=pointer)
            parent.insert(index, value)
    else:
        raise PointerError(f"cannot add into scalar at {pointer!r}")
    return document


def _remove(document: Any, pointer: str) -> tuple[Any, Any]:
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent, key = _parent_and_key(document, pointer)
    if isinstance(parent, dict):
        if key not in parent:
            raise PointerError(f"member {key!r} not found at {pointer!r}")
        removed = parent.pop(key)
    elif isinstance(parent, list):
        if key == "-":
            raise PointerError(f"'-' is not a valid index for remove at {pointer!r}")
        index = _array_index(key, len(parent), allow_end=False, where=pointer)
        removed = parent.pop(index)
    else:
        raise PointerError(f"cannot remove from scalar at {pointer!r}")
    return document, removed


def _replace(document: Any, pointer: str, value: Any) -> Any:
    if not parse_pointer(pointer):
        return copy.deepcopy(value)
    document, _ = _remove(document, pointer)
    return _add(document, pointer, value)


def _apply_one(document: Any, op: Any, index: int) -> Any:
    where = f"operation {index}"
    if not isinstance(op, dict):
        raise PatchError(f"{where} must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise PatchError(f"{where} has unsupported op {name!r}")
    if "path" not in op or not isinstance(op["path"], str):
        raise PatchError(f"{where} requires a string 'path'")
    path = op["path"]
    try:
        if name == "add":
            if "value" not in op:
                raise PatchError(f"{where} 'add' requires 'value'")
            return _add(document, path, copy.deepcopy(op["value"]))
        if name == "replace":
            if "value" not in op:
                raise PatchError(f"{where} 'replace' requires 'value'")
            resolve_pointer(document, path)  # target must exist
            return _replace(document, path, copy.deepcopy(op["value"]))
        if name == "remove":
            document, _ = _remove(document, path)
            return document
        if name in ("move", "copy"):
            if "from" not in op or not isinstance(op["from"], str):
                raise PatchError(f"{where} '{name}' requires a string 'from'")
            source = op["from"]
            parse_pointer(source)
            if name == "move":
                if not parse_pointer(source):
                    raise PatchError(f"{where} cannot move the document root")
                if source != path and _is_prefix_of(source, path):
                    raise PatchError(f"{where} cannot move {source!r} into its own descendant {path!r}")
                value = resolve_pointer(document, source)
                document, _ = _remove(document, source)
                return _add(document, path, value)
            value = copy.deepcopy(resolve_pointer(document, source))
            return _add(document, path, value)
        # name == "test"
        if "value" not in op:
            raise PatchError(f"{where} 'test' requires 'value'")
        actual = resolve_pointer(document, path)
        if not _json_equal(actual, op["value"]):
            raise PatchError(f"{where} test failed at {path!r}")
        return document
    except PointerError as exc:
        raise PointerError(f"{where}: {exc}") from None


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are not mutated. If any operation fails,
    ``PatchError`` (or ``PointerError``) is raised and no partial result is returned.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
