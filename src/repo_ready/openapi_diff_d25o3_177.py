"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` across a subset of the specification:

* paths and their HTTP methods,
* operation parameters (path-level merged with operation-level, keyed by
  ``in`` and ``name``; path parameters are always required),
* request body schemas, per media type declared by both documents,
* response status codes and their schemas, per media type declared by both.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers (``#/components/schemas/User``) are
resolved, and recursive schemas are visited once per ``$ref`` pair.

Each difference becomes a :class:`ChangeRecord` whose ``kind`` is one of
:data:`CHANGE_KINDS` and whose ``severity`` is fixed by that kind (see
:data:`SEVERITIES`).  Removed endpoints, newly required parameters and
request fields, narrowed enums, changed types, removed response status codes
and removed response properties are breaking; additions of endpoints,
optional parameters, optional request fields, response properties and enum
values are non-breaking.

Records are sorted by path, method in :data:`HTTP_METHODS` order, location,
then kind in :data:`CHANGE_KINDS` order, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING",
    "SEVERITIES",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Severity of every change kind; the key order is the report order.
SEVERITIES: dict[str, str] = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "method_removed": BREAKING,
    "method_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "parameter_became_required": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "request_body_became_required": BREAKING,
    "required_request_field_added": BREAKING,
    "request_field_became_required": BREAKING,
    "optional_request_field_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "type_changed": BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
}

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = tuple(SEVERITIES)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``parameters[query:limit]``,
    ``requestBody[application/json].user.email`` or
    ``responses[200][application/json].items[].id``; it is ``""`` for path
    and method changes.
    """

    kind: str
    severity: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


def _resolve(document: Mapping, node: object, label: str) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the first ref."""
    first: str | None = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        first = first or ref
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node, first


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def record(
        self, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(
            ChangeRecord(kind, SEVERITIES[kind], path, method, location, message)
        )

    def run(self) -> list[ChangeRecord]:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.record("path_removed", path, None, "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.record("path_added", path, None, "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.diff_path(
                path,
                _mapping(old_paths[path], f"base path {path}"),
                _mapping(new_paths[path], f"candidate path {path}"),
            )
        return sorted(self.changes, key=_sort_key)

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.record("method_removed", path, method, "", f"operation {route} was removed")
            elif old_op is None and new_op is not None:
                self.record("method_added", path, method, "", f"operation {route} was added")
            elif old_op is not None:
                old_op = _mapping(old_op, f"base {route}")
                new_op = _mapping(new_op, f"candidate {route}")
                self.diff_parameters(
                    path, method,
                    _parameters(self.base, old_item, old_op, f"base {route}"),
                    _parameters(self.candidate, new_item, new_op, f"candidate {route}"),
                )
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def diff_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for location, name in sorted(old.keys() | new.keys()):
            where = f"parameters[{location}:{name}]"
            label = f"{location} parameter {name!r}"
            if (location, name) not in new:
                self.record("parameter_removed", path, method, where, f"{route} dropped {label}")
            elif (location, name) not in old:
                if new[(location, name)]:
                    kind, message = "required_parameter_added", f"{route} now requires new {label}"
                else:
                    kind, message = "optional_parameter_added", f"{route} accepts new optional {label}"
                self.record(kind, path, method, where, message)
            elif new[(location, name)] and not old[(location, name)]:
                self.record(
                    "parameter_became_required", path, method, where,
                    f"{route} now requires existing {label}",
                )

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody"), route)[0], route)
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody"), route)[0], route)
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.record(
                "request_body_became_required", path, method, "requestBody",
                f"{route} now requires a request body",
            )
        self.diff_content(
            path, method, "requestBody", "request",
            _mapping(old_body.get("content"), f"base {route} requestBody content"),
            _mapping(new_body.get("content"), f"candidate {route} requestBody content"),
        )

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old = {str(code): r for code, r in _mapping(old_op.get("responses"), route).items()}
        new = {str(code): r for code, r in _mapping(new_op.get("responses"), route).items()}
        for status in sorted(old.keys() | new.keys()):
            where = f"responses[{status}]"
            if status not in new:
                self.record(
                    "response_status_removed", path, method, where,
                    f"{route} no longer returns status {status}",
                )
            elif status not in old:
                self.record(
                    "response_status_added", path, method, where,
                    f"{route} may now return status {status}",
                )
            else:
                old_response = _mapping(_resolve(self.base, old[status], route)[0], route)
                new_response = _mapping(_resolve(self.candidate, new[status], route)[0], route)
                self.diff_content(
                    path, method, where, "response",
                    _mapping(old_response.get("content"), f"base {route} {where} content"),
                    _mapping(new_response.get("content"), f"candidate {route} {where} content"),
                )

    def diff_content(
        self, path: str, method: str, prefix: str, side: str, old: Mapping, new: Mapping
    ) -> None:
        for media in sorted(old.keys() & new.keys()):
            old_media = _mapping(old[media], f"base {prefix}[{media}]")
            new_media = _mapping(new[media], f"candidate {prefix}[{media}]")
            if "schema" in old_media and "schema" in new_media:
                self.diff_schema(
                    path, method, f"{prefix}[{media}]", side,
                    old_media["schema"], new_media["schema"], frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        side: str,
        old_node: object,
        new_node: object,
        visiting: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _resolve(self.base, old_node, f"base {where}")
        new, new_ref = _resolve(self.candidate, new_node, f"candidate {where}")
        if old_ref or new_ref:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}
        old = _mapping(old, f"base schema {where}")
        new = _mapping(new, f"candidate schema {where}")
        route = f"{method.upper()} {path}"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.record(
                "type_changed", path, method, where,
                f"{route} {where} changed type from {old['type']!r} to {new['type']!r}",
            )
            return
        self.diff_enum(path, method, where, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"), f"base {where} properties")
        new_props = _mapping(new.get("properties"), f"candidate {where} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{where}.{name}"
            if name not in new_props:
                kind = "request_field_removed" if side == "request" else "response_property_removed"
                self.record(kind, path, method, child, f"{route} {side} lost field {child}")
            elif name not in old_props:
                if side == "response":
                    kind = "response_property_added"
                elif name in new_required:
                    kind = "required_request_field_added"
                else:
                    kind = "optional_request_field_added"
                self.record(kind, path, method, child, f"{route} {side} gained field {child}")
            else:
                if side == "request" and name in new_required and name not in old_required:
                    self.record(
                        "request_field_became_required", path, method, child,
                        f"{route} request now requires field {child}",
                    )
                self.diff_schema(
                    path, method, child, side, old_props[name], new_props[name], visiting
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{where}[]", side, old["items"], new["items"], visiting
            )

    def diff_enum(
        self, path: str, method: str, where: str, old: object, new: object
    ) -> None:
        route = f"{method.upper()} {path}"
        if old is None and new is None:
            return
        if not all(values is None or isinstance(values, list) for values in (old, new)):
            raise ValueError(f"{route} {where}: 'enum' must be an array")
        if new is None:
            self.record(
                "enum_widened", path, method, where, f"{route} {where} is no longer an enum"
            )
            return
        if old is None:
            self.record(
                "enum_narrowed", path, method, where,
                f"{route} {where} is now restricted to {_values(new)}",
            )
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.record(
                "enum_narrowed", path, method, where,
                f"{route} {where} no longer allows {_values(removed)}",
            )
        if added:
            self.record(
                "enum_widened", path, method, where,
                f"{route} {where} now also allows {_values(added)}",
            )


def _values(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(location, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        if declared is None:
            continue
        if not isinstance(declared, list):
            raise ValueError(f"{label}: 'parameters' must be an array")
        for entry in declared:
            parameter = _mapping(_resolve(document, entry, label)[0], f"{label} parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        _KIND_ORDER[change.kind],
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The sorted change records and ``has_breaking_changes``, which is true
        when any record is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a path item, operation, parameter, schema or enum is
            malformed, or a ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    changes = tuple(_Differ(base, candidate).run())
    return OpenApiDiff(changes, any(change.breaking for change in changes))
