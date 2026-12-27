"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer support.

:func:`apply_patch` applies a list of patch operations to a JSON document and
returns the patched document.  The caller's document and patch are never
mutated: the work is done on a deep copy, so any failure (including a failed
``test`` operation) leaves the input untouched and no partial result is
returned.  That is the atomic rollback guarantee.

Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0`` decodes to ``~``
(in that order), and array indices must be ``0`` or a decimal number without
leading zeros.  ``-`` is only meaningful as the target of ``add``.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "JsonPointerError",
    "PatchTestError",
    "parse_pointer",
    "resolve_pointer",
    "apply_patch",
]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_VALID_ESCAPE_RE = re.compile(r"(?:[^~]|~[01])*")


class JsonPatchError(Exception):
    """Raised when a patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer is malformed or does not resolve."""


class PatchTestError(JsonPatchError):
    """Raised when a ``test`` operation finds a value that is not equal."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPointerError("pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if not _VALID_ESCAPE_RE.fullmatch(raw):
            raise JsonPointerError(f"invalid escape sequence in {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token: str, length: int, allow_end: bool = False) -> int:
    """Return the integer index named by ``token`` within a list of ``length``."""
    if not _INDEX_RE.fullmatch(token):
        raise JsonPointerError(f"invalid array index: {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise JsonPointerError(f"array index {index} out of range")
    return index


def _step(container: Any, token: str) -> Any:
    """Return the child of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise JsonPointerError(f"missing member: {token!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container))]
    raise JsonPointerError("cannot traverse into a scalar value")


def _resolve_tokens(document: Any, tokens: list[str]) -> Any:
    current = document
    for token in tokens:
        current = _step(current, token)
    return current


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Return the value at ``pointer`` inside ``document`` (not copied)."""
    return _resolve_tokens(document, parse_pointer(pointer))


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        if last == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise JsonPointerError("cannot add into a scalar value")
    return document


def _remove(document: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _resolve_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing member: {last!r}")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent))]
    else:
        raise JsonPointerError("cannot remove from a scalar value")
    return document


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_tokens(document, tokens[:-1])
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPointerError(f"missing member: {last!r}")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent))] = value
    else:
        raise JsonPointerError("cannot replace inside a scalar value")
    return document


def _json_equal(left: Any, right: Any) -> bool:
    """Equality for JSON values where booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    return type(left) is type(right) and left == right


def _apply_one(document: Any, op: Any) -> Any:
    if not isinstance(op, dict):
        raise JsonPatchError("operation must be an object")
    name = op.get("op")
    path = op.get("path")
    if not isinstance(name, str):
        raise JsonPatchError("operation 'op' must be a string")
    if not isinstance(path, str):
        raise JsonPatchError("operation 'path' must be a string")
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"'{name}' operation requires 'value'")
    if name in ("move", "copy"):
        source = op.get("from")
        if not isinstance(source, str):
            raise JsonPatchError(f"'{name}' operation requires string 'from'")
    elif name not in ("add", "remove", "replace", "test"):
        raise JsonPatchError(f"unknown operation: {name!r}")

    tokens = parse_pointer(path)
    if name == "add":
        return _add(document, tokens, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, tokens)
    if name == "replace":
        return _replace(document, tokens, copy.deepcopy(op["value"]))
    if name == "test":
        actual = _resolve_tokens(document, tokens)
        if not _json_equal(actual, op["value"]):
            raise PatchTestError(f"test failed at {path!r}")
        return document

    source_tokens = parse_pointer(source)
    if name == "copy":
        value = copy.deepcopy(_resolve_tokens(document, source_tokens))
        return _add(document, tokens, value)

    # move
    if len(tokens) > len(source_tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise JsonPatchError("cannot move a location into its own descendant")
    if tokens == source_tokens:
        _resolve_tokens(document, source_tokens)
        return document
    value = _resolve_tokens(document, source_tokens)
    document = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list[dict]) -> Any:
    """Apply RFC 6902 ``patch`` to ``document`` and return the new document.

    The inputs are not modified.  If any operation fails, a
    :class:`JsonPatchError` (or subclass) is raised and no result is returned.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")
    working = copy.deepcopy(document)
    for index, op in enumerate(patch):
        try:
            working = _apply_one(working, op)
        except JsonPatchError as exc:
            raise type(exc)(f"operation {index}: {exc}") from exc
    return working
