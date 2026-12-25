"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

:func:`apply_patch` applies a list of patch operations to a JSON document and
returns a new document.  The caller's document and patch are never mutated:
every operation works on a deep copy, so when any operation fails the copy is
discarded and the caller still holds the original, unchanged document.

Supported operations are ``add``, ``remove``, ``replace``, ``move``, ``copy``
and ``test``.  Pointers follow RFC 6901: ``~1`` decodes to ``/`` and ``~0``
decodes to ``~``; any other ``~`` escape is malformed.  Array indices must be
canonical decimal integers (no sign, no leading zeros).  ``-`` addresses the
position after the last element and is only valid for ``add``.

Errors
------
``JsonPointerError``
    The pointer text is malformed.  It is a subclass of ``JsonPatchError``.
``JsonPatchError``
    An operation is malformed or cannot be applied: unknown ``op``, missing
    member, missing parent, bad array index, failed ``test``, or moving or
    copying a location into its own descendant.

Equality for ``test`` is JSON equality: ``true`` never equals ``1`` and
``1`` equals ``1.0``.
"""

import copy
import re

__all__ = ["JsonPatchError", "JsonPointerError", "apply_patch", "parse_pointer"]

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_OPS = frozenset({"add", "remove", "replace", "move", "copy", "test"})


class JsonPatchError(ValueError):
    """Raised when a patch document or one of its operations is invalid."""


class JsonPointerError(JsonPatchError):
    """Raised when a JSON Pointer string is malformed."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into its unescaped reference tokens.

    The empty string addresses the whole document and yields ``[]``.  A
    non-empty pointer must start with ``/``.  Raises ``JsonPointerError`` for a
    non-string, a pointer without a leading ``/``, or an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise JsonPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JsonPointerError(f"pointer must start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        tokens.append(_unescape(raw, pointer))
    return tokens


def _unescape(raw: str, pointer: str) -> str:
    """Decode ``~1`` then ``~0``, rejecting any other ``~`` sequence."""
    index = 0
    while True:
        index = raw.find("~", index)
        if index == -1:
            break
        if raw[index + 1:index + 2] not in ("0", "1"):
            raise JsonPointerError(f"invalid '~' escape in pointer {pointer!r}")
        index += 2
    return raw.replace("~1", "/").replace("~0", "~")


def _format_pointer(tokens: list[str]) -> str:
    """Escape tokens back into an RFC 6901 pointer string (for messages)."""
    return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens)


def _index(token: str, length: int, pointer: str, allow_end: bool) -> int:
    """Convert an array reference token into a valid list index.

    ``allow_end`` permits ``length`` itself (used by ``add``) and the ``-``
    token, which is mapped to ``length``.
    """
    if token == "-":
        if allow_end:
            return length
        raise JsonPatchError(f"'-' index is not allowed here: {pointer!r}")
    if not _INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r} in {pointer!r}")
    value = int(token)
    limit = length if allow_end else length - 1
    if value > limit:
        raise JsonPatchError(f"array index {value} out of range in {pointer!r}")
    return value


def _lookup_parent(doc, tokens: list[str], pointer: str):
    """Return the container addressed by all but the last token of ``tokens``."""
    node = doc
    for depth, token in enumerate(tokens[:-1]):
        node = _child(node, token, tokens[:depth + 1], pointer)
    return node


def _child(node, token: str, walked: list[str], pointer: str):
    """Return the existing member ``token`` of ``node`` (dict or list)."""
    if isinstance(node, dict):
        if token not in node:
            raise JsonPatchError(f"missing member {token!r} at {_format_pointer(walked)!r} in {pointer!r}")
        return node[token]
    if isinstance(node, list):
        return node[_index(token, len(node), pointer, allow_end=False)]
    raise JsonPatchError(f"cannot descend into scalar at {_format_pointer(walked)!r} in {pointer!r}")


def _get(doc, pointer: str):
    """Return the value addressed by ``pointer``; missing targets raise."""
    tokens = parse_pointer(pointer)
    node = doc
    for depth, token in enumerate(tokens):
        node = _child(node, token, tokens[:depth + 1], pointer)
    return node


def _json_equal(left, right) -> bool:
    """JSON equality: booleans never equal numbers; containers compare deeply."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _add(doc, pointer: str, value):
    """Apply ``add`` to ``doc`` (mutated in place); returns the new root."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _lookup_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, len(parent), pointer, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add into scalar parent of {pointer!r}")
    return doc


def _remove(doc, pointer: str):
    """Apply ``remove``; returns ``(new_root, removed_value)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise JsonPatchError("cannot remove the document root")
    parent = _lookup_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JsonPatchError(f"missing member {last!r} in {pointer!r}")
        return doc, parent.pop(last)
    if isinstance(parent, list):
        return doc, parent.pop(_index(last, len(parent), pointer, allow_end=False))
    raise JsonPatchError(f"cannot remove from scalar parent of {pointer!r}")


def _replace(doc, pointer: str, value):
    """Apply ``replace``; the target must already exist."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    _get(doc, pointer)
    parent = _lookup_parent(doc, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_index(last, len(parent), pointer, allow_end=False)] = value
    return doc


def _check_not_descendant(source: str, target: str) -> None:
    """Reject moving or copying a location into its own descendant."""
    src = parse_pointer(source)
    dst = parse_pointer(target)
    if len(dst) > len(src) and dst[:len(src)] == src:
        raise JsonPatchError(f"cannot move or copy {source!r} into its own descendant {target!r}")


def _apply_one(doc, op: dict):
    """Apply one validated operation and return the resulting root."""
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(doc, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(doc, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(doc, path)[0]
    if name == "test":
        if not _json_equal(_get(doc, path), op["value"]):
            raise JsonPatchError(f"test failed at {path!r}")
        return doc
    source = op["from"]
    if name == "copy":
        return _add(doc, path, copy.deepcopy(_get(doc, source)))
    # move
    if source == path:
        _get(doc, source)
        return doc
    _check_not_descendant(source, path)
    doc, value = _remove(doc, source)
    return _add(doc, path, value)


def _validate_op(op, position: int) -> None:
    """Check that one patch entry has the members its operation requires."""
    if not isinstance(op, dict):
        raise JsonPatchError(f"operation {position} must be an object")
    name = op.get("op")
    if not isinstance(name, str) or name not in _OPS:
        raise JsonPatchError(f"operation {position} has unknown op {name!r}")
    if not isinstance(op.get("path"), str):
        raise JsonPatchError(f"operation {position} ({name}) needs a string 'path'")
    parse_pointer(op["path"])
    if name in ("add", "replace", "test") and "value" not in op:
        raise JsonPatchError(f"operation {position} ({name}) needs a 'value'")
    if name in ("copy", "move"):
        if not isinstance(op.get("from"), str):
            raise JsonPatchError(f"operation {position} ({name}) needs a string 'from'")
        parse_pointer(op["from"])


def apply_patch(document, patch):
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``document``.

    Neither ``document`` nor ``patch`` is mutated.  Operations run in order on
    a private copy; if any operation fails, the copy is discarded, the error
    propagates, and the caller keeps the original document.

    Returns the patched document as a new object.

    Raises ``JsonPatchError`` (or its subclass ``JsonPointerError``) when the
    patch is malformed or an operation cannot be applied.
    """
    if not isinstance(patch, list):
        raise JsonPatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    for position, op in enumerate(patch):
        _validate_op(op, position)

    working = copy.deepcopy(document)
    for op in patch:
        working = _apply_one(working, op)
    return working
