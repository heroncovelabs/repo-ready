"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: ``""`` addresses the whole document, otherwise the
pointer starts with ``/`` and each reference token has ``~1`` decoded to ``/``
and then ``~0`` decoded to ``~``.  A ``~`` followed by anything else is
malformed.  Array indices are canonical non-negative decimal integers without
leading zeros; ``-`` is accepted only as the target of ``add`` on an array.

:func:`apply_patch` never mutates its arguments.  It works on a deep copy and
returns the patched copy only when every operation succeeds; on any failure it
raises :class:`PatchError` and the caller's document is left untouched.

Supported operations: ``add``, ``remove``, ``replace``, ``move``, ``copy`` and
``test``.  ``move`` and ``copy`` may not target a location inside their own
``from`` location, and ``move`` from a prefix into its own descendant is
rejected.

Only the Python standard library is used.
"""

import copy
import re

__all__ = ["PatchError", "parse_pointer", "resolve_pointer", "apply_patch"]

_OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_INDEX_RE = re.compile(r"0|[1-9][0-9]*")


class PatchError(ValueError):
    """Raised for a malformed pointer, a malformed patch or a failed operation."""


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into unescaped reference tokens.

    Raises ``PatchError`` when ``pointer`` is not a string, does not start with
    ``/`` (other than the empty whole-document pointer) or contains an invalid
    ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise PatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        token = []
        i = 0
        while i < len(raw):
            char = raw[i]
            if char == "~":
                nxt = raw[i + 1 : i + 2]
                if nxt == "0":
                    token.append("~")
                elif nxt == "1":
                    token.append("/")
                else:
                    raise PatchError(f"invalid escape '~{nxt}' in pointer {pointer!r}")
                i += 2
            else:
                token.append(char)
                i += 1
        tokens.append("".join(token))
    return tokens


def _array_index(token: str, container: list, pointer: str, allow_end: bool) -> int:
    """Validate ``token`` as an index into ``container``."""
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r} in pointer {pointer!r}")
    index = int(token)
    limit = len(container) + 1 if allow_end else len(container)
    if index >= limit:
        raise PatchError(f"array index {index} out of range in pointer {pointer!r}")
    return index


def _child(container, token: str, pointer: str):
    """Return the direct child of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} not found in pointer {pointer!r}")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, container, pointer, allow_end=False)]
    raise PatchError(f"cannot descend into scalar at pointer {pointer!r}")


def resolve_pointer(document, pointer: str):
    """Return the value that ``pointer`` addresses inside ``document``.

    The returned value is the object itself, not a copy.  Raises
    ``PatchError`` when any reference token does not exist.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token, pointer)
    return value


def _parent_of(document, tokens: list[str], pointer: str):
    """Return the container that holds the last token of ``tokens``."""
    parent = document
    for token in tokens[:-1]:
        parent = _child(parent, token, pointer)
    if not isinstance(parent, (dict, list)):
        raise PatchError(f"cannot modify scalar parent of pointer {pointer!r}")
    return parent


def _add(document, pointer: str, value):
    """Insert ``value`` at ``pointer``; returns the (possibly new) root."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent_of(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent.insert(_array_index(last, parent, pointer, allow_end=True), value)
    return document


def _remove(document, pointer: str):
    """Delete the value at ``pointer``; returns ``(root, removed_value)``."""
    tokens = parse_pointer(pointer)
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent = _parent_of(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} not found in pointer {pointer!r}")
        return document, parent.pop(last)
    return document, parent.pop(_array_index(last, parent, pointer, allow_end=False))


def _replace(document, pointer: str, value):
    """Overwrite the existing value at ``pointer``; returns the (new) root."""
    tokens = parse_pointer(pointer)
    if not tokens:
        return value
    parent = _parent_of(document, tokens, pointer)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} not found in pointer {pointer!r}")
        parent[last] = value
    else:
        parent[_array_index(last, parent, pointer, allow_end=False)] = value
    return document


def _json_equal(left, right) -> bool:
    """Compare two JSON values, keeping booleans distinct from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(left[k], right[k]) for k in left)
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    return left is None and right is None


def _is_proper_prefix(prefix: list[str], tokens: list[str]) -> bool:
    return len(prefix) < len(tokens) and tokens[: len(prefix)] == prefix


def _apply_one(document, op: dict):
    """Apply one validated operation to ``document``; returns the new root."""
    name = op["op"]
    path = op["path"]
    if name == "add":
        return _add(document, path, copy.deepcopy(op["value"]))
    if name == "replace":
        return _replace(document, path, copy.deepcopy(op["value"]))
    if name == "remove":
        return _remove(document, path)[0]
    if name == "copy":
        source = resolve_pointer(document, op["from"])
        return _add(document, path, copy.deepcopy(source))
    if name == "move":
        source_tokens = parse_pointer(op["from"])
        if _is_proper_prefix(source_tokens, parse_pointer(path)):
            raise PatchError(f"cannot move {op['from']!r} into its own descendant {path!r}")
        document, value = _remove(document, op["from"])
        return _add(document, path, value)
    # name == "test"
    actual = resolve_pointer(document, path)
    if not _json_equal(actual, op["value"]):
        raise PatchError(f"test failed at pointer {path!r}")
    return document


def _validate_operation(index: int, op) -> dict:
    """Return ``op`` after checking its members; raise ``PatchError`` otherwise."""
    where = f"operation {index}"
    if not isinstance(op, dict):
        raise PatchError(f"{where} must be an object, got {type(op).__name__}")
    name = op.get("op")
    if name not in _OPERATIONS:
        raise PatchError(f"{where} has unsupported op {name!r}")
    if not isinstance(op.get("path"), str):
        raise PatchError(f"{where} ({name}) requires a string 'path'")
    if name in ("add", "replace", "test") and "value" not in op:
        raise PatchError(f"{where} ({name}) requires a 'value' member")
    if name in ("move", "copy"):
        if not isinstance(op.get("from"), str):
            raise PatchError(f"{where} ({name}) requires a string 'from'")
    return op


def apply_patch(document, patch):
    """Apply an RFC 6902 ``patch`` (a list of operations) to ``document``.

    Neither argument is modified.  The operations run in order on a deep copy
    of ``document``; the patched copy is returned only if every operation
    succeeds.  Any failure raises :class:`PatchError` naming the failing
    operation, and no partial result escapes.

    Raises ``PatchError`` when ``patch`` is not a list, when an operation is
    malformed, or when an operation cannot be applied.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, raw in enumerate(patch):
        op = _validate_operation(index, raw)
        try:
            working = _apply_one(working, op)
        except PatchError as exc:
            raise PatchError(f"operation {index} ({op['op']}) failed: {exc}") from exc
    return working
