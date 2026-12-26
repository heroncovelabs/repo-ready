"""Apply RFC 6902 JSON Patch documents with atomic rollback.

Pointers follow RFC 6901: ``""`` addresses the whole document, otherwise a
pointer is a sequence of ``/``-prefixed reference tokens in which ``~1``
decodes to ``/`` and ``~0`` decodes to ``~``.  Any other ``~`` sequence is
malformed.  Array indices must be ``0`` or a decimal number without leading
zeros; ``-`` is accepted only by ``add`` and addresses the end of an array.

:func:`apply_patch` never mutates its inputs.  The patch is applied to a deep
copy of the document, so any failure discards the partial work and leaves the
caller's document untouched; on success the new document is returned.

Operations
----------
``add``      insert a member or array element (array insert shifts later items)
``remove``   delete an existing member or array element
``replace``  overwrite an existing value
``move``     remove ``from`` and add its value at ``path``
``copy``     add a deep copy of the value at ``from`` at ``path``
``test``     require the value at ``path`` to equal ``value`` (JSON equality,
             where ``true`` never equals ``1``)

A ``move`` whose ``from`` is a proper prefix of ``path`` is rejected, since
that would move a value into its own descendant.

Errors are raised as :class:`PatchError`, which records the index of the
failing operation in ``index`` (``None`` when the patch itself is malformed).

Only the Python standard library is used.
"""

import copy
import re
from typing import Any

__all__ = ["PatchError", "apply_patch", "parse_pointer", "unescape_token"]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class PatchError(Exception):
    """Raised when a pointer or patch is malformed or cannot be applied."""

    def __init__(self, message: str, index: int | None = None) -> None:
        super().__init__(message if index is None else f"operation {index}: {message}")
        self.index = index


def unescape_token(token: str) -> str:
    """Decode one RFC 6901 reference token (``~1`` -> ``/``, ``~0`` -> ``~``).

    Raises:
        TypeError: if ``token`` is not a ``str``.
        PatchError: if the token contains a ``~`` that is not followed by
            ``0`` or ``1``.
    """
    if not isinstance(token, str):
        raise TypeError(f"token must be a str, got {type(token).__name__}")
    result = []
    index = 0
    while index < len(token):
        char = token[index]
        if char == "~":
            if index + 1 >= len(token) or token[index + 1] not in "01":
                raise PatchError(f"invalid escape in token {token!r}")
            result.append("/" if token[index + 1] == "1" else "~")
            index += 2
        else:
            result.append(char)
            index += 1
    return "".join(result)


def parse_pointer(pointer: str) -> list[str]:
    """Split an RFC 6901 pointer into decoded reference tokens.

    ``""`` gives ``[]``; ``"/"`` gives ``[""]`` (the empty member name).

    Raises:
        TypeError: if ``pointer`` is not a ``str``.
        PatchError: if a non-empty pointer does not start with ``/`` or holds
            an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise TypeError(f"pointer must be a str, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PatchError(f"pointer must be empty or start with '/': {pointer!r}")
    return [unescape_token(token) for token in pointer[1:].split("/")]


def _array_index(token: str, length: int, *, allow_end: bool) -> int:
    """Validate ``token`` as an array index for an array of ``length`` items."""
    if not _ARRAY_INDEX.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length + 1 if allow_end else length
    if index >= limit:
        raise PatchError(f"array index {index} out of range for length {length}")
    return index


def _resolve(document: Any, tokens: list[str]) -> Any:
    """Return the value addressed by ``tokens``; raise if any step is missing."""
    current = document
    for token in tokens:
        if isinstance(current, dict):
            if token not in current:
                raise PatchError(f"member {token!r} does not exist")
            current = current[token]
        elif isinstance(current, list):
            current = current[_array_index(token, len(current), allow_end=False)]
        else:
            raise PatchError(f"cannot traverse into scalar at {token!r}")
    return current


def _add(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        if key == "-":
            parent.append(value)
        else:
            parent.insert(_array_index(key, len(parent), allow_end=True), value)
    else:
        raise PatchError("parent of added value is a scalar")
    return document


def _remove(document: Any, tokens: list[str]) -> tuple[Any, Any]:
    """Remove the target and return ``(new_document, removed_value)``."""
    if not tokens:
        raise PatchError("cannot remove the whole document")
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        removed = parent.pop(key)
    elif isinstance(parent, list):
        if key == "-":
            raise PatchError("'-' is not a valid index for remove")
        removed = parent.pop(_array_index(key, len(parent), allow_end=False))
    else:
        raise PatchError("parent of removed value is a scalar")
    return document, removed


def _replace(document: Any, tokens: list[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve(document, tokens[:-1])
    key = tokens[-1]
    if isinstance(parent, dict):
        if key not in parent:
            raise PatchError(f"member {key!r} does not exist")
        parent[key] = value
    elif isinstance(parent, list):
        parent[_array_index(key, len(parent), allow_end=False)] = value
    else:
        raise PatchError("parent of replaced value is a scalar")
    return document


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values; booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    return left == right


def _check_entry(entry: Any, index: int) -> dict:
    if not isinstance(entry, dict):
        raise PatchError("operation must be an object", index)
    op = entry.get("op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise PatchError(f"unknown or missing op {op!r}", index)
    if not isinstance(entry.get("path"), str):
        raise PatchError("path must be a string", index)
    if op in ("add", "replace", "test") and "value" not in entry:
        raise PatchError(f"{op} requires a value", index)
    if op in ("move", "copy") and not isinstance(entry.get("from"), str):
        raise PatchError(f"{op} requires a string from", index)
    return entry


def _apply_entry(document: Any, entry: dict) -> Any:
    op = entry["op"]
    tokens = parse_pointer(entry["path"])
    if op == "add":
        return _add(document, tokens, copy.deepcopy(entry["value"]))
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(entry["value"]))
    if op == "remove":
        return _remove(document, tokens)[0]
    if op == "test":
        actual = _resolve(document, tokens)
        if not json_equal(actual, entry["value"]):
            raise PatchError(f"test failed at {entry['path']!r}")
        return document
    source = parse_pointer(entry["from"])
    if op == "copy":
        value = copy.deepcopy(_resolve(document, source))
        return _add(document, tokens, value)
    # move
    if len(tokens) > len(source) and tokens[: len(source)] == source:
        raise PatchError("cannot move a value into its own descendant")
    document, value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: Any, patch: list) -> Any:
    """Apply an RFC 6902 ``patch`` to ``document`` and return the new document.

    The inputs are never modified.  If any operation fails, a
    :class:`PatchError` is raised and no partial result is returned.

    Raises:
        PatchError: for a malformed patch, bad pointer, missing path, failed
            ``test`` or any other failing operation.  ``index`` gives the
            failing operation's position.
    """
    if not isinstance(patch, list):
        raise PatchError("patch must be a list of operations")
    checked = [_check_entry(entry, index) for index, entry in enumerate(patch)]
    working = copy.deepcopy(document)
    for index, entry in enumerate(checked):
        try:
            working = _apply_entry(working, entry)
        except PatchError as exc:
            raise PatchError(str(exc), index) from None
    return working
