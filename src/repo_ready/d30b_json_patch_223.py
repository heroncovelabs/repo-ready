"""RFC 6902 JSON Patch subset (add, remove, replace, test), variant d30b-223.

Operations are validated up front and then applied in order to a deep copy of
the target document, so a failing operation leaves the caller's document
untouched (atomic rollback). Validation is strict: unknown operation members,
malformed JSON Pointers (RFC 6901) and non-JSON values are all rejected.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SUPPORTED_OPS = ("add", "remove", "replace", "test")

_ARRAY_INDEX_RE = re.compile(r"0|[1-9][0-9]*")
_VALUE_OPS = frozenset({"add", "replace", "test"})
_MISSING: Any = object()


class JsonPatchError(ValueError):
    """Raised when a patch is malformed or cannot be applied."""


@dataclass(frozen=True)
class PatchOperation:
    """A single validated patch operation."""

    op: str
    path: tuple[str, ...]
    value: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or self.op not in SUPPORTED_OPS:
            raise JsonPatchError(f"unsupported op {self.op!r}")
        if not isinstance(self.path, tuple) or not all(isinstance(t, str) for t in self.path):
            raise JsonPatchError("path must be a tuple of string tokens")
        if self.op == "remove":
            if not self.path:
                raise JsonPatchError("cannot remove the document root")
            if self.value is not None:
                raise JsonPatchError("remove does not take a value")
        validate_json_value(self.value, f"{self.op} value")

    @property
    def pointer(self) -> str:
        return format_pointer(self.path)


def parse_pointer(pointer: str) -> tuple[str, ...]:
    """Split an RFC 6901 JSON Pointer into unescaped reference tokens."""
    if not isinstance(pointer, str):
        raise JsonPatchError(f"pointer must be a string, got {type(pointer).__name__}")
    if pointer == "":
        return ()
    if not pointer.startswith("/"):
        raise JsonPatchError(f"pointer must be empty or start with '/': {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        if re.search(r"~(?![01])", raw):
            raise JsonPatchError(f"invalid '~' escape in pointer: {pointer!r}")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tuple(tokens)


def format_pointer(tokens: Sequence[str]) -> str:
    """Build an RFC 6901 JSON Pointer from reference tokens."""
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def validate_json_value(value: Any, where: str = "value") -> None:
    """Reject anything that is not representable as JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise JsonPatchError(f"{where} must be a finite number, got {value!r}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            validate_json_value(item, f"{where}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise JsonPatchError(f"{where} has non-string key {key!r}")
            validate_json_value(item, f"{where}[{key!r}]")
        return
    raise JsonPatchError(f"{where} is not a JSON value: {type(value).__name__}")


def parse_operation(raw: Any, index: int = 0) -> PatchOperation:
    """Validate one raw operation mapping and convert it to a PatchOperation."""
    label = f"operation {index}"
    if not isinstance(raw, Mapping):
        raise JsonPatchError(f"{label} must be an object, got {type(raw).__name__}")
    op = raw.get("op", _MISSING)
    if op is _MISSING:
        raise JsonPatchError(f"{label} is missing 'op'")
    if not isinstance(op, str) or op not in SUPPORTED_OPS:
        raise JsonPatchError(f"{label} has unsupported op {op!r}")
    allowed = {"op", "path", "value"} if op in _VALUE_OPS else {"op", "path"}
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise JsonPatchError(f"{label} ({op}) has unexpected members: {', '.join(unknown)}")
    if "path" not in raw:
        raise JsonPatchError(f"{label} is missing 'path'")
    if op in _VALUE_OPS and "value" not in raw:
        raise JsonPatchError(f"{label} ({op}) is missing 'value'")
    try:
        path = parse_pointer(raw["path"])
        return PatchOperation(op, path, copy.deepcopy(raw.get("value")))
    except JsonPatchError as exc:
        raise JsonPatchError(f"{label}: {exc}") from None


def parse_patch(raw: Any) -> list[PatchOperation]:
    """Validate a whole patch document (a JSON array of operations)."""
    if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
        raise JsonPatchError(f"patch must be a list of operations, got {type(raw).__name__}")
    return [parse_operation(item, index) for index, item in enumerate(raw)]


def json_equal(left: Any, right: Any) -> bool:
    """Compare two JSON values with JSON semantics (``true`` is not ``1``)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(json_equal, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def apply_patch(document: Any, patch: Any) -> Any:
    """Apply ``patch`` to ``document`` and return the patched copy.

    ``patch`` may be raw operation mappings or PatchOperation instances. The
    input document is never mutated; on any error JsonPatchError is raised and
    no partial result is exposed.
    """
    validate_json_value(document, "document")
    operations = (
        list(patch)
        if isinstance(patch, (list, tuple)) and all(isinstance(op, PatchOperation) for op in patch)
        else parse_patch(patch)
    )
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _apply_operation(result, operation)
        except JsonPatchError as exc:
            raise JsonPatchError(f"operation {index} ({operation.op} {operation.pointer!r}): {exc}") from None
    return result


def _apply_operation(document: Any, operation: PatchOperation) -> Any:
    op, path = operation.op, operation.path
    if not path:
        if op == "test":
            _check_equal(document, operation.value)
            return document
        return copy.deepcopy(operation.value)
    parent = _resolve(document, path[:-1])
    token = path[-1]
    if op == "add":
        _add(parent, token, copy.deepcopy(operation.value))
    elif op == "remove":
        _remove(parent, token)
    elif op == "replace":
        _remove(parent, token)
        _add(parent, token, copy.deepcopy(operation.value))
    else:
        _check_equal(_get(parent, token), operation.value)
    return document


def _check_equal(actual: Any, expected: Any) -> None:
    if not json_equal(actual, expected):
        raise JsonPatchError(f"test failed: expected {expected!r}, found {actual!r}")


def _resolve(document: Any, tokens: Sequence[str]) -> Any:
    current = document
    for token in tokens:
        current = _get(current, token)
    return current


def _get(container: Any, token: str) -> Any:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        return container[token]
    if isinstance(container, list):
        return container[_array_index(container, token, allow_end=False)]
    raise JsonPatchError(f"cannot reference {token!r} inside a {type(container).__name__}")


def _add(container: Any, token: str, value: Any) -> None:
    if isinstance(container, dict):
        container[token] = value
    elif isinstance(container, list):
        container.insert(_array_index(container, token, allow_end=True), value)
    else:
        raise JsonPatchError(f"cannot add {token!r} to a {type(container).__name__}")


def _remove(container: Any, token: str) -> None:
    if isinstance(container, dict):
        if token not in container:
            raise JsonPatchError(f"member {token!r} does not exist")
        del container[token]
    elif isinstance(container, list):
        del container[_array_index(container, token, allow_end=False)]
    else:
        raise JsonPatchError(f"cannot remove {token!r} from a {type(container).__name__}")


def _array_index(array: list[Any], token: str, *, allow_end: bool) -> int:
    if token == "-":
        if allow_end:
            return len(array)
        raise JsonPatchError("'-' is only valid when adding to an array")
    if not _ARRAY_INDEX_RE.fullmatch(token):
        raise JsonPatchError(f"invalid array index {token!r}")
    index = int(token)
    limit = len(array) if allow_end else len(array) - 1
    if index > limit:
        raise JsonPatchError(f"array index {index} out of range (length {len(array)})")
    return index
