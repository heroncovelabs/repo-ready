"""RFC 6902 JSON Patch applier with atomic rollback and RFC 6901 pointers.

``apply_patch`` never mutates its input.  The patch is applied to a deep copy
of the document; if any operation fails, the copy is discarded and a
:class:`JSONPatchError` is raised, so the caller never observes a partially
applied patch.  On success the new document is returned.

JSON Pointers (RFC 6901) are parsed by :func:`parse_pointer`, which unescapes
``~1`` to ``/`` and ``~0`` to ``~`` (in that order) and rejects any other
``~`` sequence.  Array indices must be canonical non-negative integers
without leading zeros; ``-`` is only valid as the end-of-array position of
``add``.  Standard library only.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Mapping, Sequence

__all__ = [
    "JSONPatchError",
    "OPERATIONS",
    "apply_patch",
    "parse_pointer",
    "pointer_escape",
    "pointer_unescape",
]

OPERATIONS = ("add", "remove", "replace", "move", "copy", "test")

_INDEX_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_BAD_TILDE_RE = re.compile(r"~(?![01])")


class JSONPatchError(ValueError):
    """Raised for malformed pointers, malformed patches, or failed operations."""


def pointer_escape(token: str) -> str:
    """Escape a reference token: ``~`` becomes ``~0`` and ``/`` becomes ``~1``."""
    return token.replace("~", "~0").replace("/", "~1")


def pointer_unescape(token: str) -> str:
    """Unescape a reference token, rejecting invalid ``~`` sequences."""
    if _BAD_TILDE_RE.search(token) or token.endswith("~"):
        raise JSONPatchError(f"invalid '~' escape in pointer token {token!r}")
    return token.replace("~1", "/").replace("~0", "~")


def parse_pointer(pointer: str) -> List[str]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens.

    The empty string denotes the whole document and yields ``[]``.  Any other
    pointer must start with ``/``.
    """
    if not isinstance(pointer, str):
        raise JSONPatchError("JSON Pointer must be a string")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise JSONPatchError(f"JSON Pointer must start with '/': {pointer!r}")
    return [pointer_unescape(tok) for tok in pointer[1:].split("/")]


def _index(token: str, container: Sequence[Any], allow_end: bool) -> int:
    """Validate an array index token and return it as an int."""
    if allow_end and token == "-":
        return len(container)
    if not _INDEX_RE.match(token):
        raise JSONPatchError(f"invalid array index {token!r}")
    idx = int(token)
    limit = len(container) if allow_end else len(container) - 1
    if idx > limit:
        raise JSONPatchError(f"array index {idx} out of range")
    return idx


def _resolve_parent(doc: Any, tokens: List[str]) -> Any:
    """Walk all but the last token and return the parent container."""
    node = doc
    for tok in tokens[:-1]:
        if isinstance(node, dict):
            if tok not in node:
                raise JSONPatchError(f"missing parent member {tok!r}")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_index(tok, node, allow_end=False)]
        else:
            raise JSONPatchError(f"cannot traverse scalar at {tok!r}")
    return node


def _get(doc: Any, tokens: List[str]) -> Any:
    """Return the value at ``tokens`` or raise if it does not exist."""
    node = doc
    for tok in tokens:
        if isinstance(node, dict):
            if tok not in node:
                raise JSONPatchError(f"path member {tok!r} does not exist")
            node = node[tok]
        elif isinstance(node, list):
            node = node[_index(tok, node, allow_end=False)]
        else:
            raise JSONPatchError(f"cannot traverse scalar at {tok!r}")
    return node


def _add(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    elif isinstance(parent, list):
        parent.insert(_index(last, parent, allow_end=True), value)
    else:
        raise JSONPatchError("cannot add into a scalar")
    return doc


def _remove(doc: Any, tokens: List[str]) -> Any:
    if not tokens:
        raise JSONPatchError("cannot remove the document root")
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        if last not in parent:
            raise JSONPatchError(f"remove target {last!r} does not exist")
        del parent[last]
    elif isinstance(parent, list):
        del parent[_index(last, parent, allow_end=False)]
    else:
        raise JSONPatchError("cannot remove from a scalar")
    return doc


def _replace(doc: Any, tokens: List[str], value: Any) -> Any:
    if not tokens:
        return value
    _get(doc, tokens)  # target must exist
    parent = _resolve_parent(doc, tokens)
    last = tokens[-1]
    if isinstance(parent, dict):
        parent[last] = value
    else:
        parent[_index(last, parent, allow_end=False)] = value
    return doc


def _json_equal(a: Any, b: Any) -> bool:
    """Equality under JSON semantics: booleans never equal numbers."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (dict, list)) or isinstance(b, (dict, list)):
        return False
    return a == b


def _check_value_op(op: Mapping[str, Any], key: str, idx: int) -> Any:
    if key not in op:
        raise JSONPatchError(f"operation {idx} ({op.get('op')}) is missing {key!r}")
    return op[key]


def apply_patch(document: Any, patch: Sequence[Mapping[str, Any]]) -> Any:
    """Apply an RFC 6902 patch and return the patched document.

    The input ``document`` and ``patch`` are never mutated.  If any operation
    fails, :class:`JSONPatchError` is raised and no result is returned, so
    callers never see a partially applied patch.
    """
    if not isinstance(patch, (list, tuple)):
        raise JSONPatchError("patch must be a list of operations")
    work = copy.deepcopy(document)
    for i, op in enumerate(patch):
        if not isinstance(op, Mapping):
            raise JSONPatchError(f"operation {i} is not an object")
        name = op.get("op")
        if name not in OPERATIONS:
            raise JSONPatchError(f"operation {i} has unknown op {name!r}")
        if "path" not in op:
            raise JSONPatchError(f"operation {i} is missing 'path'")
        tokens = parse_pointer(op["path"])

        if name == "add":
            work = _add(work, tokens, copy.deepcopy(_check_value_op(op, "value", i)))
        elif name == "remove":
            work = _remove(work, tokens)
        elif name == "replace":
            work = _replace(work, tokens, copy.deepcopy(_check_value_op(op, "value", i)))
        elif name == "test":
            expected = _check_value_op(op, "value", i)
            actual = _get(work, tokens)
            if not _json_equal(actual, expected):
                raise JSONPatchError(f"test operation {i} failed at {op['path']!r}")
        else:  # move / copy
            src_tokens = parse_pointer(_check_value_op(op, "from", i))
            if name == "move":
                if tokens[:len(src_tokens)] == src_tokens and len(tokens) > len(src_tokens):
                    raise JSONPatchError(
                        f"operation {i}: cannot move {op['from']!r} into its own descendant"
                    )
                if tokens == src_tokens:
                    _get(work, src_tokens)  # must exist; otherwise a no-op
                    continue
                value = _get(work, src_tokens)
                work = _remove(work, src_tokens)
                work = _add(work, tokens, value)
            else:
                value = copy.deepcopy(_get(work, src_tokens))
                work = _add(work, tokens, value)
    return work
