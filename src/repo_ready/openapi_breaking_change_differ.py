"""Diff two OpenAPI documents and report the breaking changes between them.

Pure standard library.  :func:`diffOpenApiBreakingChanges` compares the
``paths`` of an OpenAPI 3 (or Swagger 2) document before and after a change
and returns one :class:`OpenApiChange` per breaking change:

``path_removed``
    A path that ``before`` declares and ``after`` does not.  Its operations
    and parameters are not reported separately.
``operation_removed``
    An HTTP method that a kept path declared before and no longer declares.
``required_parameter_added``
    A parameter that a kept operation requires now and did not require
    before: either a new required parameter or an optional one that became
    required.

Each document is a mapping, as returned by :func:`json.loads`, or the JSON
text itself.  Paths are matched by their exact key, so renaming a template
parameter (``/users/{id}`` to ``/users/{user_id}``) is a removed path.

An operation's parameters are the path-level ``parameters`` overridden by
the operation's own, identified by name and location (``in``).  A parameter
is required when its ``required`` field is ``true``; path parameters are
always required.  Local ``$ref`` pointers such as
``#/components/parameters/Limit`` are resolved.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
kind in :data:`CHANGE_KINDS` order, then parameter location and name, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "diffOpenApiBreakingChanges",
]

#: Kinds of breaking change, in the order they are reported for one operation.
CHANGE_KINDS = ("path_removed", "operation_removed", "required_parameter_added")
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One breaking change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for ``path_removed``.
    ``parameter`` and ``location`` are the parameter's name and ``in`` value
    for ``required_parameter_added`` and ``None`` otherwise.
    """

    kind: str
    path: str
    method: str | None
    parameter: str | None
    location: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _parameters(
    document: Mapping, declared: object, label: str
) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], bool] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _operations(
    document: Mapping, item: Mapping, label: str
) -> dict[str, dict[tuple[str, str], bool]]:
    """Map each method of path ``item`` to its effective parameters."""
    shared = _parameters(document, item.get("parameters"), label)
    operations: dict[str, dict[tuple[str, str], bool]] = {}
    for method in HTTP_METHODS:
        operation = item.get(method)
        if operation is None:
            continue
        if not isinstance(operation, Mapping):
            raise ValueError(f"{label}: operation {method} must be an object")
        own = _parameters(document, operation.get("parameters"), f"{label} {method}")
        operations[method] = {**shared, **own}
    return operations


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        _KIND_ORDER[change.kind],
        change.location or "",
        change.parameter or "",
    )


def diffOpenApiBreakingChanges(before: object, after: object) -> list[OpenApiChange]:
    """Return the breaking changes from OpenAPI document ``before`` to ``after``.

    Args:
        before: The previous document, as a mapping or JSON text.
        after: The new document, as a mapping or JSON text.

    Returns:
        The breaking changes, sorted by path, method, kind and parameter.
        An empty list means ``after`` is compatible with ``before``.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, its ``paths``, a path
            item, an operation or a parameter is malformed, or a ``$ref``
            is not local or cannot be resolved.
    """
    old_document = _load(before, "before")
    new_document = _load(after, "after")
    old_paths = _paths(old_document, "before")
    new_paths = _paths(new_document, "after")
    changes: list[OpenApiChange] = []

    for path, old_item in old_paths.items():
        if path not in new_paths:
            changes.append(
                OpenApiChange("path_removed", path, None, None, None, f"path {path} was removed")
            )
            continue
        old_operations = _operations(old_document, old_item, f"before {path}")
        new_operations = _operations(new_document, new_paths[path], f"after {path}")
        for method, old_parameters in old_operations.items():
            route = f"{method.upper()} {path}"
            if method not in new_operations:
                changes.append(
                    OpenApiChange(
                        "operation_removed", path, method, None, None,
                        f"operation {route} was removed",
                    )
                )
                continue
            for (location, name), required in new_operations[method].items():
                if required and not old_parameters.get((location, name), False):
                    changes.append(
                        OpenApiChange(
                            "required_parameter_added", path, method, name, location,
                            f"operation {route} now requires {location} parameter {name!r}",
                        )
                    )

    return sorted(changes, key=_sort_key)
