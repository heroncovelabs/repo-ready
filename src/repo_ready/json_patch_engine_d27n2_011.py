"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch(document, patch)`` never mutates its inputs. It works on a deep
copy of the document and returns the patched copy. If any operation fails the
whole patch is abandoned, so the caller either gets the fully patched document
or a ``JsonPatchError``; there is no partially applied state to roll back.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "PatchTestFailedError",
    "OPERATIONS",
    "parse_pointer",
    "escape_token",
    "unescape_token",
    "resolve_pointer",
    "apply_patch",
    "json_equal",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_ESCAPE_RE = re.compile(r"~([01])")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")
_UNESCAPE_MAP = {"0": "~", "1": "/"}


class JsonPatchError(ValueError):
    """Raised for malformed patches, invalid pointers and failed operations."""


class PatchTestFailedError(JsonPatchError):
    """Raised when a ``test`` operation does not match the target value."""


def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` and ``~0`` -> ``~``.

    Any ``~`` that is not followed by ``0`` or ``1`` is malformed.
    """
    if not isinstance(token, str):
        raise JsonPatchError("reference token must be a string")
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPatchError(f"invalid escape sequence in token {token!r}")
    return _ESCAPE_RE.sub(lambda m: _UNESCAPE_MAP[m.group(1)], token)


def escape_token(token: str) -> str:
    """Encode one raw key as a reference token (inverse of ``unescape_token``)."""
    if not isinstance(token, str):
        raise JsonPatchError("reference token must be a string")
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    ``""`` (the whole document) gives ``[]``. Every other pointer must start
    with ``/``; ``"/"`` addresses the empty-string key.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError("JSON pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"JSON pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(part) for part in pointer[1:].split("/")]


def _list_index(token: str, length: int, allow_end: bool) -> int:
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit or (not allow_end and index >= length):
        raise JsonPatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} not found")
        return container[token]
    if isinstance(container, list):
        return container[_list_index(token, len(container), allow_end=False)]
    raise JsonPatchError("cannot traverse into a scalar value")


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value addressed by ``pointer`` inside ``document``.

    The document is not modified and the returned value is the live object
    from the document; copy it if you intend to mutate it.
    """
    current = document
    for token in parse_pointer(pointer):
        current = _child(current, token)
    return current


def json_equal(a: Any, b: Any) -> bool:
    """Structural JSON equality where booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return _same_kind(a, b) and a == b


def _same_kind(a: Any, b: Any) -> bool:
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric):
        return True
    return type(a) is type(b)


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = resolve_pointer_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_list_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("cannot add into a scalar value")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = resolve_pointer_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_list_index(last, len(parent), allow_end=False)]
    else:
        raise JsonPatchError("cannot remove from a scalar value")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = resolve_pointer_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"member {last!r} not found")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_list_index(last, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError("cannot replace inside a scalar value")
    return document


def resolve_pointer_tokens(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _child(current, token)
    return current


def _require_str(op: dict, key: str, index: int) -> str:
    value = op.get(key)
    if not isinstance(value, str):
        raise JsonPatchError(f"operation {index}: {key!r} must be a string")
    return value


def _apply_one(document: Any, op: dict, index: int) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {index} must be an object")
    name = op.get("op")
    if name not in OPERATIONS:
        raise JsonPatchError(f"operation {index}: unknown op {name!r}")
    path = _require_str(op, "path", index)
    try:
        tokens = parse_pointer(path)
        if name in ("add", "replace", "test") and "value" not in op:
            raise JsonPatchError(f"operation {index}: {name!r} requires 'value'")
        if name == "add":
            return _add(document, tokens, copy.deepcopy(op["value"]))
        if name == "replace":
            return _replace(document, tokens, copy.deepcopy(op["value"]))
        if name == "remove":
            return _remove(document, tokens)
        if name == "test":
            actual = resolve_pointer_tokens(document, tokens)
            if not json_equal(actual, op["value"]):
                raise PatchTestFailedError(
                    f"operation {index}: test failed at {path!r}"
                )
            return document
        source = _require_str(op, "from", index)
        from_tokens = parse_pointer(source)
        if name == "copy":
            value = copy.deepcopy(resolve_pointer_tokens(document, from_tokens))
            return _add(document, tokens, value)
        # move
        if len(tokens) > len(from_tokens) and tokens[: len(from_tokens)] == from_tokens:
            raise JsonPatchError(
                f"operation {index}: cannot move {source!r} into its own descendant {path!r}"
            )
        value = resolve_pointer_tokens(document, from_tokens)
        document = _remove(document, from_tokens)
        return _add(document, tokens, value)
    except PatchTestFailedError:
        raise
    except JsonPatchError as exc:
        if str(exc).startswith("operation "):
            raise
        raise JsonPatchError(f"operation {index} ({name}): {exc}") from exc


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 patch and return the patched copy.

    ``document`` and ``patch`` are never mutated. Any failure raises
    ``JsonPatchError`` (``PatchTestFailedError`` for a failed ``test``) and no
    partial result is returned, so the caller's document is left untouched.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        working = _apply_one(working, op, index)
    return working
