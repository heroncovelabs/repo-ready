"""RFC 6902 JSON Patch applier with RFC 6901 JSON Pointer handling.

``apply_patch(document, patch)`` returns a new document with the operations of
``patch`` applied in order.  The caller's ``document`` and ``patch`` are never
mutated.  Application is atomic: every operation runs against a private deep
copy, so when any operation fails the error is raised and no partial result is
returned.

JSON Pointers (RFC 6901) are parsed by :func:`parse_pointer`.  ``~1`` unescapes
to ``/`` and ``~0`` to ``~``; the ``~1`` substitution is applied before ``~0``
so that ``~01`` correctly decodes to ``~1``.  Any other ``~`` sequence is an
error.  Array indices must be ``0`` or a decimal number without leading zeros;
``-`` is only meaningful as the end-of-array position for ``add``.

Only the standard library is used.
"""

from __future__ import annotations

import copy
import re
from typing import Any

__all__ = [
    "JsonPatchError",
    "OPERATIONS",
    "apply_patch",
    "escape_token",
    "format_pointer",
    "parse_pointer",
    "unescape_token",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class JsonPatchError(ValueError):
    """Raised for malformed pointers, malformed patches and failed operations."""


# --------------------------------------------------------------------------- #
# JSON Pointer (RFC 6901)
# --------------------------------------------------------------------------- #
def unescape_token(token: str) -> str:
    """Decode one reference token: ``~1`` -> ``/`` then ``~0`` -> ``~``."""
    if _BAD_ESCAPE_RE.search(token):
        raise JsonPatchError(f"invalid '~' escape in token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def escape_token(token: str) -> str:
    """Encode one reference token: ``~`` -> ``~0`` then ``/`` -> ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def parse_pointer(pointer: str) -> list[str]:
    """Split a JSON Pointer into unescaped reference tokens.

    ``""`` denotes the whole document and yields ``[]``.  Any other pointer must
    start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer {pointer!r} must be empty or start with '/'")
    return [unescape_token(tok) for tok in pointer[1:].split("/")]


def format_pointer(tokens: list[str]) -> str:
    """Inverse of :func:`parse_pointer`."""
    return "".join("/" + escape_token(tok) for tok in tokens)


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate a token used as an array index against an array of ``length``."""
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError("'-' index is only valid for add")
    if not _INDEX_RE.match(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {length})")
    return index


def _get_parent_and_key(doc: Any, tokens: list[str]) -> tuple[Any, str]:
    """Return the container holding the last token and that token."""
    if not tokens:
        raise JsonPatchError("the root document has no parent")
    parent = _resolve(doc, tokens[:-1])
    return parent, tokens[-1]


def _resolve(doc: Any, tokens: list[str]) -> Any:
    """Walk ``tokens`` from ``doc``; every step must exist."""
    node = doc
    for tok in tokens:
        if isinstance(node, dict):
            if tok not in node:
                raise JsonPatchError(f"missing member {tok!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_array_index(tok, len(node), allow_end=False)]
        else:
            raise JsonPatchError(f"cannot traverse into scalar at {tok!r}")
    return node


def resolve_pointer(doc: Any, pointer: str) -> Any:
    """Return the value that ``pointer`` designates inside ``doc``.

    The result is the live object, not a copy; do not mutate it.
    """
    return _resolve(doc, parse_pointer(pointer))


# --------------------------------------------------------------------------- #
# Equality for the ``test`` operation
# --------------------------------------------------------------------------- #
def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers, unlike Python's ``==``."""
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


# --------------------------------------------------------------------------- #
# Operations (mutate the working copy in place)
# --------------------------------------------------------------------------- #
def _op_add(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _get_parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise JsonPatchError("add parent is a scalar")
    return doc


def _op_remove(doc: Any, tokens: list[str]) -> Any:
    if not tokens:
        raise JsonPatchError("cannot remove the root document")
    parent, key = _get_parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"remove: missing member {key!r}")
        del parent[key]
    elif isinstance(parent, list):
        del parent[_array_index(key, len(parent), allow_end=False)]
    else:
        raise JsonPatchError("remove parent is a scalar")
    return doc


def _op_replace(doc: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent, key = _get_parent_and_key(doc, tokens)
    if isinstance(parent, dict):
        if key not in parent:
            raise JsonPatchError(f"replace: missing member {key!r}")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise JsonPatchError("replace parent is a scalar")
    return doc


def _op_test(doc: Any, tokens: list[str], value: Any) -> Any:
    actual = _resolve(doc, tokens)
    if not _json_equal(actual, value):
        raise JsonPatchError(f"test failed at {format_pointer(tokens) or '/'}")
    return doc


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _apply_one(doc: Any, op: str, path: str, operand: dict[str, Any]) -> Any:
    tokens = parse_pointer(path)

    if op == "add":
        return _op_add(doc, tokens, copy.deepcopy(operand["value"]))
    if op == "replace":
        return _op_replace(doc, tokens, copy.deepcopy(operand["value"]))
    if op == "remove":
        return _op_remove(doc, tokens)
    if op == "test":
        return _op_test(doc, tokens, operand["value"])

    # copy and move both need a source location.
    from_tokens = parse_pointer(operand["from"])
    if op == "copy":
        value = copy.deepcopy(_resolve(doc, from_tokens))
        return _op_add(doc, tokens, value)

    # op == "move"
    if _is_proper_prefix(from_tokens, tokens):
        raise JsonPatchError("move: cannot move a location into its own descendant")
    if from_tokens == tokens:
        _resolve(doc, from_tokens)  # must exist, otherwise a no-op
        return doc
    value = _resolve(doc, from_tokens)
    doc = _op_remove(doc, from_tokens)
    return _op_add(doc, tokens, value)


def _check_operation(index: int, operation: Any) -> tuple[str, str, dict[str, Any]]:
    """Validate the shape of one patch entry; return ``(op, path, operand)``."""
    where = f"operation {index}"
    if not isinstance(operation, dict):
        raise JsonPatchError(f"{where} must be an object")
    op = operation.get("op")
    if op not in OPERATIONS:
        raise JsonPatchError(f"{where} has unknown op {op!r}")
    if "path" not in operation or not isinstance(operation["path"], str):
        raise JsonPatchError(f"{where} ({op}) requires a string 'path'")
    if op in ("add", "replace", "test") and "value" not in operation:
        raise JsonPatchError(f"{where} ({op}) requires 'value'")
    if op in ("move", "copy"):
        if "from" not in operation or not isinstance(operation["from"], str):
            raise JsonPatchError(f"{where} ({op}) requires a string 'from'")
    return op, operation["path"], operation


def apply_patch(document: Any, patch: list[dict[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the resulting document.

    Neither ``document`` nor ``patch`` is modified.  If any operation fails,
    a :class:`JsonPatchError` is raised and nothing is returned, so callers
    never observe a partially applied patch.
    """
    if not isinstance(patch, list):
        raise JsonPatchError("patch must be a list of operations")

    working = copy.deepcopy(document)
    for index, operation in enumerate(patch):
        op, path, operand = _check_operation(index, operation)
        try:
            working = _apply_one(working, op, path, operand)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({op} {path!r}) failed: {exc}") from None
    return working
