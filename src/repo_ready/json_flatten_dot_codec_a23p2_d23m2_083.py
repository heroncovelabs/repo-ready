"""Losslessly flatten nested JSON containers into dotted path keys and back.

:func:`flatten` turns a dict or list into a single-level dict mapping path
strings to leaf values, and :func:`unflatten` reverses it, so that
``unflatten(flatten(value)) == value`` for every JSON dict or list.

Key format
----------
* Path segments are joined with ``.``.
* A list index is written as a canonical decimal number (``0``, ``1``, ...,
  never ``01``).  ``{"a": [true]}`` flattens to ``{"a.0": True}``.
* Inside a dict key, ``\\`` is written as ``\\\\`` and ``.`` as ``\\.``.
* A dict key that looks like a list index is prefixed with one backslash, so
  ``{"a": {"0": 1}}`` flattens to ``{"a.\\0": 1}`` and stays a dict.
* The empty dict key is an empty segment: ``{"": {"": 1}}`` becomes
  ``{".": 1}``.
* Leaves are ``None``, booleans, numbers, strings and *empty* dicts or lists.
* An empty root dict flattens to ``{}``; an empty root list flattens to
  ``{"\\": []}`` (a lone backslash, which no other path can produce).

Every path has exactly one spelling; :func:`unflatten` rejects any other, so
two different flat keys can never silently address the same location.

Collisions
----------
:class:`KeyCollisionError` is raised when flat keys cannot coexist: a path is
both a leaf and a container (``a`` and ``a.b``), or one container is addressed
both as a list and as a dict (``a.0`` and ``a.b``).  List indices must be
contiguous from ``0``; gaps raise :class:`ValueError` rather than being filled.

Both functions are iterative, so nesting depth is not limited by the Python
recursion limit.  Only the Python standard library is used; results are fully
deterministic and inputs are never modified.
"""

import math
import re

__all__ = ["KeyCollisionError", "flatten", "unflatten"]

_EMPTY_LIST_KEY = "\\"
_INDEX = re.compile(r"0|[1-9][0-9]*")
# One token of a flat key: an escape pair, a separator, or any other character.
_TOKEN = re.compile(r"\\.|\.|[^\\.]|\\", re.DOTALL)


class KeyCollisionError(ValueError):
    """Raised when flat keys describe incompatible structures."""


class _Branch(dict):
    """A container being rebuilt, keyed by ``str`` names or ``int`` indices."""


def _escape(name: str) -> str:
    if _INDEX.fullmatch(name):
        return "\\" + name
    return name.replace("\\", "\\\\").replace(".", "\\.")


def _check_scalar(value: object) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number is not valid JSON: {value!r}")
    if value is not None and not isinstance(value, (bool, int, float, str)):
        raise TypeError(f"not a JSON value: {type(value).__name__}")


def flatten(value: dict | list) -> dict:
    """Flatten a JSON dict or list into a dict of dotted path keys.

    Entries appear in depth-first document order.

    Raises:
        TypeError: the root is not a dict or list, a dict key is not a string,
            or a value is not a JSON type (tuples are rejected).
        ValueError: a float is ``NaN`` or infinite, or a container contains
            itself.
    """
    if not isinstance(value, (dict, list)):
        raise TypeError(f"root must be a dict or list, got {type(value).__name__}")
    if not value:
        return {_EMPTY_LIST_KEY: []} if isinstance(value, list) else {}

    result: dict = {}
    active: set[int] = set()  # ids of the containers on the current path
    # (path segments, item, leaving); ``leaving`` marks the end of a container.
    stack: list[tuple[tuple[str, ...], object, bool]] = [((), value, False)]
    while stack:
        path, item, leaving = stack.pop()
        if leaving:
            active.remove(id(item))
            continue
        if isinstance(item, (dict, list)) and item:
            if id(item) in active:
                raise ValueError("circular reference")
            active.add(id(item))
            stack.append((path, item, True))
            if isinstance(item, dict):
                children = []
                for name, child in item.items():
                    if not isinstance(name, str):
                        raise TypeError(f"dict keys must be str, got {type(name).__name__}")
                    children.append((path + (_escape(name),), child, False))
            else:
                children = [(path + (str(i),), child, False) for i, child in enumerate(item)]
            stack.extend(reversed(children))
            continue
        if isinstance(item, dict):
            item = {}
        elif isinstance(item, list):
            item = []
        else:
            _check_scalar(item)
        result[".".join(path)] = item
    return result


def _decode_segment(raw: list[str], key: str) -> str | int:
    """Decode the tokens of one path segment into a dict name or list index."""
    text = "".join(raw)
    if _INDEX.fullmatch(text):
        return int(text)
    if text.startswith("\\") and _INDEX.fullmatch(text, 1):
        return text[1:]
    chars = []
    for token in raw:
        if token.startswith("\\"):
            if token not in ("\\\\", "\\."):
                raise ValueError(f"invalid escape in key {key!r}")
            token = token[1]
        chars.append(token)
    return "".join(chars)


def _split(key: str) -> list[str | int]:
    segments = []
    raw: list[str] = []
    for token in _TOKEN.findall(key):
        if token == ".":
            segments.append(_decode_segment(raw, key))
            raw = []
        else:
            raw.append(token)
    segments.append(_decode_segment(raw, key))
    return segments


def _insert(root: _Branch, key: str, value: object) -> None:
    """Place ``value`` in the tree at the path named by ``key``."""
    segments = _split(key)
    node = root
    for position, segment in enumerate(segments):
        if node and isinstance(segment, int) != isinstance(next(iter(node)), int):
            raise KeyCollisionError(f"key {key!r} mixes list indices and dict keys")
        if position == len(segments) - 1:
            break
        if segment not in node:
            node[segment] = _Branch()
        node = node[segment]
        if not isinstance(node, _Branch):
            raise KeyCollisionError(f"key {key!r} descends into a leaf value")
    if segments[-1] in node:
        raise KeyCollisionError(f"key {key!r} is both a leaf and a container")
    node[segments[-1]] = value


def _build(root: _Branch) -> dict | list:
    """Convert a tree of branches into plain dicts and lists, bottom up."""
    branches: list[tuple[_Branch | None, str | int | None, _Branch]] = [(None, None, root)]
    for _, _, branch in branches:  # the list grows while it is walked
        branches.extend(
            (branch, name, child) for name, child in branch.items() if isinstance(child, _Branch)
        )

    built: dict | list = {}
    for parent, name, branch in reversed(branches):
        if branch and isinstance(next(iter(branch)), int):
            # Indices are unique and non-negative, so this detects any gap.
            if max(branch) != len(branch) - 1:
                raise ValueError("list indices must be contiguous from 0")
            built = [branch[i] for i in range(len(branch))]
        else:
            built = dict(branch)
        if parent is not None:
            parent[name] = built
    return built


def unflatten(flat: dict) -> dict | list:
    """Rebuild the nested dict or list described by ``flat``.

    The result does not depend on the order of ``flat``'s entries, apart from
    the insertion order of the rebuilt dicts.

    Raises:
        TypeError: ``flat`` is not a dict, a key is not a string, or a value
            is not a JSON type.
        KeyCollisionError: keys describe incompatible structures.
        ValueError: a key has an invalid escape, list indices have a gap, a
            value is a non-empty container, or a float is not finite.
    """
    if not isinstance(flat, dict):
        raise TypeError(f"flat must be a dict, got {type(flat).__name__}")

    root = _Branch()
    for key, value in flat.items():
        if not isinstance(key, str):
            raise TypeError(f"flat keys must be str, got {type(key).__name__}")
        if isinstance(value, (dict, list)):
            if value:
                raise ValueError(f"value for key {key!r} is a non-empty container")
            value = {} if isinstance(value, dict) else []
        else:
            _check_scalar(value)

        if key == _EMPTY_LIST_KEY:
            if value != []:
                raise ValueError("the root empty-list marker must map to []")
            if len(flat) != 1:
                raise KeyCollisionError("the root empty-list marker excludes other keys")
            return []
        _insert(root, key, value)
    return _build(root)
