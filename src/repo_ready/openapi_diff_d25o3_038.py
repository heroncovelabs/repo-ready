"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` document, both given as dicts (as returned by
:func:`json.loads`), and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per difference plus a ``has_breaking_changes`` verdict
for use as a CI gate.

The compared subset is:

* ``paths`` and their HTTP methods;
* operation parameters, identified by location (``in``) and name, with
  path-level parameters overridden by operation-level ones; path parameters
  are always required;
* request body schemas, per media type;
* response status codes and their body schemas, per media type.

Schemas are compared recursively through ``properties`` and array ``items``,
following local ``$ref`` pointers such as ``#/components/schemas/User``.

Breaking changes are those that can fail an existing client: a removed path
or method, a newly required parameter or request field, a narrowed ``enum``,
a changed ``type``, a removed response status code or response property.
Additions of optional parameters, optional request fields, response
properties, status codes, paths and methods are non-breaking, as are
removals of request inputs (the server simply stops reading them).

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that can break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "parameter_became_required",
        "required_request_field_added",
        "request_field_became_required",
        "enum_narrowed",
        "type_changed",
        "response_status_removed",
        "response_property_removed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element within the operation,
    for example ``"parameter query:limit"``,
    ``"request application/json: address.zip"`` or
    ``"response 200 application/json: items[].id"``; it is ``""`` for path
    and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.kind in BREAKING_KINDS


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _at(location: str, field: str) -> str:
    return f"{location}: {field}" if field else location


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, message))

    def resolve(self, document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node`` to the object they name."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"circular $ref {ref!r}")
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"unresolved $ref {ref!r}")
                node = node[token]
        return _mapping(node, "referenced value")

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in old_paths.keys() - new_paths.keys():
            self.emit(path, "", "", "path_removed", f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.emit(path, "", "", "path_added", f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            self.diff_path(
                path,
                _mapping(old_paths[path], f"base path {path}"),
                _mapping(new_paths[path], f"candidate path {path}"),
            )

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.emit(path, method, "", "operation_removed", f"operation {route} was removed")
            elif old_op is None:
                self.emit(path, method, "", "operation_added", f"operation {route} was added")
            else:
                old_op = _mapping(old_op, f"base operation {route}")
                new_op = _mapping(new_op, f"candidate operation {route}")
                self.diff_parameters(path, method, old_item, old_op, new_item, new_op)
                self.diff_request(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(location, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)

        def required(key: tuple[str, str], parameter: Mapping) -> bool:
            return key[0] == "path" or parameter.get("required") is True

        for key in old_params.keys() | new_params.keys():
            location = f"parameter {key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new_params:
                self.emit(path, method, location, "parameter_removed", f"{label} was removed")
                continue
            new_required = required(key, new_params[key])
            if key not in old_params:
                if new_required:
                    kind, message = "required_parameter_added", f"required {label} was added"
                else:
                    kind, message = "optional_parameter_added", f"optional {label} was added"
                self.emit(path, method, location, kind, message)
                continue
            if new_required and not required(key, old_params[key]):
                self.emit(
                    path, method, location, "parameter_became_required", f"{label} became required"
                )
            self.diff_schema(
                path, method, location, "request", "",
                old_params[key].get("schema"), new_params[key].get("schema"), set(),
            )

    def content(self, document: Mapping, holder: object) -> dict[str, object]:
        """Map each media type of a request body or response to its schema."""
        body = self.resolve(document, holder or {})
        content = _mapping(body.get("content"), "'content'")
        return {
            media_type: _mapping(media, f"media type {media_type}").get("schema")
            for media_type, media in content.items()
        }

    def diff_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_content = self.content(self.base, old_op.get("requestBody"))
        new_content = self.content(self.candidate, new_op.get("requestBody"))
        for media_type in old_content.keys() | new_content.keys():
            self.diff_schema(
                path, method, f"request {media_type}", "request", "",
                old_content.get(media_type), new_content.get(media_type), set(),
            )

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {
            str(status): response
            for status, response in _mapping(old_op.get("responses"), "'responses'").items()
        }
        new_responses = {
            str(status): response
            for status, response in _mapping(new_op.get("responses"), "'responses'").items()
        }
        for status in old_responses.keys() - new_responses.keys():
            self.emit(
                path, method, f"response {status}", "response_status_removed",
                f"response status {status} was removed",
            )
        for status in new_responses.keys() - old_responses.keys():
            self.emit(
                path, method, f"response {status}", "response_status_added",
                f"response status {status} was added",
            )
        for status in old_responses.keys() & new_responses.keys():
            old_content = self.content(self.base, old_responses[status])
            new_content = self.content(self.candidate, new_responses[status])
            for media_type in old_content.keys() | new_content.keys():
                self.diff_schema(
                    path, method, f"response {status} {media_type}", "response", "",
                    old_content.get(media_type), new_content.get(media_type), set(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        side: str,
        field: str,
        old_raw: object,
        new_raw: object,
        active: set[tuple[int, int]],
    ) -> None:
        """Compare two schemas; ``side`` is ``"request"`` or ``"response"``.

        ``active`` holds the schema pairs being compared further up the
        recursion, so self-referencing schemas terminate.
        """
        old = self.resolve(self.base, old_raw or {})
        new = self.resolve(self.candidate, new_raw or {})
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}
        where = _at(location, field)
        subject = f"{side} field {field!r}" if field else f"{side} schema"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.emit(
                path, method, where, "type_changed",
                f"{subject} type changed from {old_type!r} to {new_type!r}",
            )

        self.diff_enum(path, method, where, subject, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"), "'properties'")
        new_props = _mapping(new.get("properties"), "'properties'")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = _join(field, name)
            child_where = _at(location, child)
            if name not in new_props:
                kind = "request_field_removed" if side == "request" else "response_property_removed"
                self.emit(path, method, child_where, kind, f"{side} field {child!r} was removed")
            elif name not in old_props:
                if side == "response":
                    kind, label = "response_property_added", f"{side} field {child!r}"
                elif name in new_required:
                    kind, label = "required_request_field_added", f"required {side} field {child!r}"
                else:
                    kind, label = "optional_request_field_added", f"optional {side} field {child!r}"
                self.emit(path, method, child_where, kind, f"{label} was added")
            else:
                if side == "request" and name in new_required and name not in old_required:
                    self.emit(
                        path, method, child_where, "request_field_became_required",
                        f"{side} field {child!r} became required",
                    )
                self.diff_schema(
                    path, method, location, side, child,
                    old_props[name], new_props[name], active,
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, location, side, f"{field}[]",
                old["items"], new["items"], active,
            )

    def diff_enum(
        self, path: str, method: str, where: str, subject: str, old_enum: object, new_enum: object
    ) -> None:
        if new_enum is None:
            return
        if old_enum is None:
            self.emit(
                path, method, where, "enum_narrowed",
                f"{subject} is now restricted to {json.dumps(new_enum)}",
            )
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.emit(
                path, method, where, "enum_narrowed",
                f"{subject} no longer allows {json.dumps(removed)}",
            )
        if added:
            self.emit(
                path, method, where, "enum_widened",
                f"{subject} now also allows {json.dumps(added)}",
            )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a dict.
        candidate: The proposed document, as a dict.

    Returns:
        The changes sorted by path, method, location and kind; its
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed or a ``$ref`` is
            not local, circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
