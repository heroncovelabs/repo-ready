"""Apply RFC 6902 JSON Patch documents with atomic rollback.

The applier works on a deep copy of the target document, so the caller's
input is never mutated.  Any failing operation raises :class:`PatchError`
and the copy is discarded; the caller therefore never observes a partially
applied patch.

JSON Pointers follow RFC 6901: tokens are separated by ``/``, ``~1`` decodes
to ``/`` and ``~0`` to ``~`` (in that order), and any other ``~`` escape is
rejected.  Array indices must be canonical decimal integers (no signs, no
leading zeros).  ``-`` is accepted only as the append position for ``add``.

Operations
----------
``add``
    Insert ``value`` at ``path``: sets an object member or inserts into an
    array before the given index (``-`` appends).  An empty path replaces the
    whole document.
``remove``
    Delete the member or element at ``path``.  The root cannot be removed.
``replace``
    Like ``remove`` followed by ``add`` at the same location, but the target
    must already exist.  An empty path replaces the whole document.
``move``
    Remove the value at ``from`` and add it at ``path``.  ``from`` must not be
    a proper prefix of ``path`` (a value cannot move into its own descendant).
``copy``
    Add a deep copy of the value at ``from`` to ``path``.
``test``
    Fail unless the value at ``path`` equals ``value``.  Equality is strict
    JSON equality: ``true`` never equals ``1`` and ``0`` never equals
    ``false``.

Only the Python standard library is used; results are deterministic.
"""

import copy
import re

__all__ = [
    "OPERATIONS",
    "PatchError",
    "PointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

OPERATIONS = frozenset({"add", "remove", "replace", "move", "copy", "test"})

_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_BAD_ESCAPE_RE = re.compile(r"~(?![01])")


class PatchError(ValueError):
    """Raised when a patch or pointer is malformed or cannot be applied."""


class PointerError(PatchError):
    """Raised when a JSON Pointer string is malformed."""


def parse_pointer(pointer):
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.  Any
    non-empty pointer must start with ``/``.  Raises :class:`PointerError` for
    a non-string pointer, a missing leading slash or an invalid ``~`` escape.
    """
    if not isinstance(pointer, str):
        raise PointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise PointerError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if _BAD_ESCAPE_RE.search(raw):
            raise PointerError(f"invalid '~' escape in pointer {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _array_index(token, length, *, allow_end):
    """Return the integer index named by ``token`` for an array of ``length``.

    With ``allow_end`` the position ``length`` is valid (insertion point) and
    ``-`` denotes that position.
    """
    if allow_end and token == "-":
        return length
    if not _INDEX_RE.fullmatch(token):
        raise PatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = length if allow_end else length - 1
    if index > limit:
        raise PatchError(f"array index {index} out of range for length {length}")
    return index


def _child(container, token):
    """Return the member or element of ``container`` named by ``token``."""
    if isinstance(container, dict):
        if token not in container:
            raise PatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(token, len(container), allow_end=False)]
    raise PatchError(f"cannot descend into scalar with token {token!r}")


def resolve_pointer(document, pointer):
    """Return the value that ``pointer`` designates inside ``document``.

    Raises :class:`PatchError` (or :class:`PointerError`) when the pointer is
    malformed or does not exist.  The document is not modified.
    """
    value = document
    for token in parse_pointer(pointer):
        value = _child(value, token)
    return value


def _json_equal(left, right):
    """Strict JSON equality: booleans never equal numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _add(document, tokens, value):
    if not tokens:
        return value
    parent = resolve_pointer(document, _join(tokens[:-1]))
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(last, len(parent), allow_end=True), value)
    else:
        raise PatchError(f"cannot add into scalar at {_join(tokens)!r}")
    return document


def _remove(document, tokens):
    if not tokens:
        raise PatchError("cannot remove the document root")
    parent = resolve_pointer(document, _join(tokens[:-1]))
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_array_index(last, len(parent), allow_end=False)]
    else:
        raise PatchError(f"cannot remove from scalar at {_join(tokens)!r}")
    return document


def _replace(document, tokens, value):
    if not tokens:
        return value
    parent = resolve_pointer(document, _join(tokens[:-1]))
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise PatchError(f"member {last!r} does not exist")
        parent[last] = value
    elif isinstance(parent, list):
        parent[_array_index(last, len(parent), allow_end=False)] = value
    else:
        raise PatchError(f"cannot replace inside scalar at {_join(tokens)!r}")
    return document


def _join(tokens):
    """Re-encode reference tokens as a JSON Pointer (for messages/lookups)."""
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def _require(entry, key):
    if key not in entry:
        raise PatchError(f"operation is missing '{key}'")
    return entry[key]


def _apply_one(document, entry):
    if not isinstance(entry, dict):
        raise PatchError("operation must be an object")
    op = _require(entry, "op")
    if not isinstance(op, str) or op not in OPERATIONS:
        raise PatchError(f"unknown operation {op!r}")
    path = _require(entry, "path")
    if not isinstance(path, str):
        raise PatchError("'path' must be a string")
    tokens = parse_pointer(path)

    if op == "add":
        return _add(document, tokens, copy.deepcopy(_require(entry, "value")))
    if op == "remove":
        return _remove(document, tokens)
    if op == "replace":
        return _replace(document, tokens, copy.deepcopy(_require(entry, "value")))
    if op == "test":
        expected = _require(entry, "value")
        if not _json_equal(resolve_pointer(document, path), expected):
            raise PatchError(f"test failed at {path!r}")
        return document

    source = _require(entry, "from")
    if not isinstance(source, str):
        raise PatchError("'from' must be a string")
    source_tokens = parse_pointer(source)
    if op == "copy":
        value = copy.deepcopy(resolve_pointer(document, source))
        return _add(document, tokens, value)

    # op == "move"
    if len(source_tokens) < len(tokens) and tokens[: len(source_tokens)] == source_tokens:
        raise PatchError(f"cannot move {source!r} into its own descendant {path!r}")
    value = resolve_pointer(document, source)
    document = _remove(document, source_tokens)
    return _add(document, tokens, value)


def apply_patch(document, patch):
    """Return a new document with the RFC 6902 operations in ``patch`` applied.

    ``patch`` must be a list of operation objects.  The input ``document`` and
    ``patch`` are never mutated.  If any operation fails, :class:`PatchError`
    is raised (its message names the zero-based operation index) and no
    result is returned, so callers never see a partially applied patch.
    """
    if not isinstance(patch, list):
        raise PatchError(f"patch must be a list of operations, got {type(patch).__name__}")
    working = copy.deepcopy(document)
    for index, entry in enumerate(patch):
        try:
            working = _apply_one(working, entry)
        except PatchError as exc:
            raise PatchError(f"operation {index} failed: {exc}") from exc
    return working
