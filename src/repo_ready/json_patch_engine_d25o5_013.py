"""Apply RFC 6902 JSON Patch documents atomically, addressed by RFC 6901 pointers.

:func:`apply_patch` works on a private copy of the document and returns it only
after every operation has succeeded.  A failing operation raises, the partly
patched copy is discarded, and the caller's document and patch are never
mutated.

Documents are made of dicts, lists and scalars.  Array indices in a pointer are
``0`` or ASCII digits without a leading zero.  The ``-`` token names the
position after the last element and is only valid as the target of ``add``,
``move`` or ``copy``.

Behaviour where the RFCs leave a choice:

* Removing the whole document (``path`` ``""``) is an error, as no document
  would remain.  ``add``, ``replace``, ``move`` and ``copy`` may replace it.
* ``move`` with ``from`` equal to ``path`` changes nothing, provided the
  location exists.
* ``test`` compares JSON values: ``1`` equals ``1.0`` but not ``true``.
* Unknown members of an operation are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import copy
import re

__all__ = [
    "JSONPatchError",
    "JSONPatchTestFailed",
    "JSONPointerError",
    "apply_patch",
    "parse_pointer",
    "resolve_pointer",
]

_OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")
_BAD_ESCAPE = re.compile(r"~(?![01])")
_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")


class JSONPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


class JSONPointerError(JSONPatchError):
    """Raised when a JSON Pointer is invalid or does not resolve."""


class JSONPatchTestFailed(JSONPatchError):
    """Raised when a ``test`` operation finds a different value."""


def parse_pointer(pointer: str) -> list[str]:
    """Split ``pointer`` into unescaped reference tokens.

    Args:
        pointer: An RFC 6901 pointer: ``""`` for the whole document, otherwise
            a string starting with ``/``.

    Returns:
        The tokens with ``~1`` decoded to ``/`` and then ``~0`` to ``~``.

    Raises:
        JSONPointerError: If ``pointer`` is not a string, does not start with
            ``/`` or contains a ``~`` not followed by ``0`` or ``1``.
    """
    if not isinstance(pointer, str):
        raise JSONPointerError(f"pointer must be a string, got {type(pointer).__name__}")
    if not pointer:
        return []
    if not pointer.startswith("/"):
        raise JSONPointerError(f"pointer must be empty or start with '/': {pointer!r}")
    if _BAD_ESCAPE.search(pointer):
        raise JSONPointerError(f"invalid '~' escape in pointer: {pointer!r}")
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def _clone(value: object) -> object:
    """Deep copy ``value``, giving every occurrence of a shared container its own copy."""
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone(item) for item in value]
    return copy.deepcopy(value)


def _array_index(token: str, length: int, *, insert: bool = False) -> int:
    """Return the index named by ``token`` in an array of ``length`` elements.

    With ``insert`` the position one past the end is allowed, also as ``-``.
    """
    if insert and token == "-":
        return length
    if not _ARRAY_INDEX.fullmatch(token):
        raise JSONPointerError(f"invalid array index: {token!r}")
    limit = length if insert else length - 1
    # Compare digit counts first: int() refuses extremely long strings.
    if len(token) > len(str(length)) or int(token) > limit:
        raise JSONPointerError(f"array index out of range: {token}")
    return int(token)


def _child_key(container: object, token: str) -> str | int:
    """Return the key or index of the existing child ``token`` of ``container``."""
    if isinstance(container, dict):
        if token not in container:
            raise JSONPointerError(f"member not found: {token!r}")
        return token
    if isinstance(container, list):
        return _array_index(token, len(container))
    raise JSONPointerError(f"cannot traverse {type(container).__name__} with token {token!r}")


def _walk(document: object, tokens: list[str]) -> object:
    """Return the value at ``tokens`` inside ``document`` (not a copy)."""
    for token in tokens:
        document = document[_child_key(document, token)]
    return document


def resolve_pointer(document: object, pointer: str) -> object:
    """Return a copy of the value that ``pointer`` names in ``document``.

    Raises:
        JSONPointerError: If the pointer is invalid or does not resolve.
    """
    return _clone(_walk(document, parse_pointer(pointer)))


def _add(document: object, tokens: list[str], value: object) -> object:
    """Add ``value`` at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    token = tokens[-1]
    if isinstance(parent, dict):
        parent[token] = value
    elif isinstance(parent, list):
        parent.insert(_array_index(token, len(parent), insert=True), value)
    else:
        raise JSONPointerError(f"cannot add to {type(parent).__name__}")
    return document


def _remove(document: object, tokens: list[str]) -> object:
    """Remove the value at ``tokens`` from ``document`` and return that value."""
    if not tokens:
        raise JSONPatchError("cannot remove the whole document")
    parent = _walk(document, tokens[:-1])
    return parent.pop(_child_key(parent, tokens[-1]))


def _replace(document: object, tokens: list[str], value: object) -> object:
    """Replace the existing value at ``tokens`` and return the resulting document."""
    if not tokens:
        return value
    parent = _walk(document, tokens[:-1])
    parent[_child_key(parent, tokens[-1])] = value
    return document


def _json_equal(left: object, right: object) -> bool:
    """Compare two values as RFC 6902 section 4.6 requires."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) or isinstance(right, dict):
        return (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_json_equal(item, right[key]) for key, item in left.items())
        )
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(map(_json_equal, left, right))
        )
    return left == right


def _member(operation: dict, name: str) -> object:
    if name not in operation:
        raise JSONPatchError(f"missing {name!r} member")
    return operation[name]


def _apply_operation(document: object, operation: object) -> object:
    """Apply one operation to ``document`` in place and return the new root."""
    if not isinstance(operation, dict):
        raise JSONPatchError(f"operation must be a dict, got {type(operation).__name__}")
    name = _member(operation, "op")
    if name not in _OPERATIONS:
        raise JSONPatchError(f"unknown op: {name!r}")
    path = _member(operation, "path")
    tokens = parse_pointer(path)

    if name == "add":
        return _add(document, tokens, _clone(_member(operation, "value")))
    if name == "remove":
        _remove(document, tokens)
        return document
    if name == "replace":
        return _replace(document, tokens, _clone(_member(operation, "value")))
    if name == "test":
        expected = _member(operation, "value")
        if not _json_equal(_walk(document, tokens), expected):
            raise JSONPatchTestFailed(f"test failed at {path!r}")
        return document

    source = parse_pointer(_member(operation, "from"))
    if name == "copy":
        return _add(document, tokens, _clone(_walk(document, source)))
    if len(source) < len(tokens) and tokens[: len(source)] == source:
        raise JSONPatchError(f"cannot move {operation['from']!r} into its own child {path!r}")
    if source == tokens:
        _walk(document, source)
        return document
    value = _remove(document, source)
    return _add(document, tokens, value)


def apply_patch(document: object, patch: list) -> object:
    """Apply ``patch`` to a copy of ``document``, all operations or none.

    Args:
        document: The JSON value to patch; it is never mutated.
        patch: A list of RFC 6902 operation dicts, applied in order.

    Returns:
        The patched document, sharing no containers with the arguments.

    Raises:
        JSONPatchTestFailed: If a ``test`` operation does not match.
        JSONPointerError: If a pointer is invalid or does not resolve, including
            bad array indices and missing parents.
        JSONPatchError: For any other malformed or inapplicable patch.  It is
            the base class of the two errors above.  Messages for a failing
            operation start with its zero-based position.
    """
    if not isinstance(patch, list):
        raise JSONPatchError(f"patch must be a list, got {type(patch).__name__}")
    result = _clone(document)
    for position, operation in enumerate(patch):
        try:
            result = _apply_operation(result, operation)
        except JSONPatchError as exc:
            raise type(exc)(f"operation {position}: {exc}") from exc
    return result
