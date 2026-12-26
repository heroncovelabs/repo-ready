"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` document (plain dicts, as returned by :func:`json.loads`) and
returns an :class:`OpenApiDiff` holding one :class:`ApiChange` per difference
plus a ``has_breaking_changes`` gate verdict.

The supported subset of the specification is:

* ``paths`` and their HTTP methods: a removed path or method is breaking, an
  added one is not.
* Operation ``parameters`` (path-level merged with operation-level, keyed by
  ``in`` and ``name``): a new required parameter, or an optional one that
  became required, is breaking; a new optional parameter is not.
* ``requestBody`` schemas: a new required field, an optional field that
  became required, or a body that became required is breaking; a new
  optional field or a removed field is not.
* ``responses``: a removed status code or a removed response property is
  breaking; an added status code or property is not.

Schemas are compared recursively through ``properties`` and array ``items``,
following local ``$ref`` pointers.  In any schema, an ``enum`` that lost
values is breaking, one that gained values is not, and a changed ``type`` is
breaking.

Changes are sorted by path, method, location, kind and message, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names where in the operation the change sits, for
    example ``request.application/json.address.zip`` or
    ``response.200.application/json.items[].id``; it is ``""`` for path and
    method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes from ``base`` to ``candidate``, in deterministic order."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _as_mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            raise ValueError(f"unsupported or circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _as_mapping(node)


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in values}


def _sort_key(change: ApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def run(self) -> OpenApiDiff:
        old_paths = _as_mapping(self.base.get("paths"))
        new_paths = _as_mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.emit(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.emit(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path(path, _as_mapping(old_paths[path]), _as_mapping(new_paths[path]))
        return OpenApiDiff(tuple(sorted(self.changes, key=_sort_key)))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.emit(path, method, "", "method_removed", True, f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.emit(path, method, "", "method_added", False, f"{route} was added")
            elif old_op is not None:
                old_op, new_op = _as_mapping(old_op), _as_mapping(new_op)
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.compare_request(path, method, old_op, new_op)
                self.compare_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _resolve(document, entry)
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        for (location, name), required in sorted(new.items()):
            where = f"parameters.{location}.{name}"
            if (location, name) not in old:
                if required:
                    self.emit(path, method, where, "required_parameter_added", True,
                              f"new required {location} parameter {name!r}")
                else:
                    self.emit(path, method, where, "optional_parameter_added", False,
                              f"new optional {location} parameter {name!r}")
            elif required and not old[(location, name)]:
                self.emit(path, method, where, "parameter_became_required", True,
                          f"{location} parameter {name!r} became required")
        for location, name in sorted(old.keys() - new.keys()):
            self.emit(path, method, f"parameters.{location}.{name}", "parameter_removed", False,
                      f"{location} parameter {name!r} was removed")

    def compare_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _resolve(self.base, old_op.get("requestBody"))
        new_body = _resolve(self.candidate, new_op.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.emit(path, method, _REQUEST, "request_body_became_required", True,
                      "request body became required")
        self.compare_content(path, method, _REQUEST, _REQUEST, old_body, new_body)

    def compare_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _as_mapping(old_op.get("responses"))
        new_responses = _as_mapping(new_op.get("responses"))
        old_codes = {str(code): response for code, response in old_responses.items()}
        new_codes = {str(code): response for code, response in new_responses.items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            where = f"{_RESPONSE}.{code}"
            if code not in new_codes:
                self.emit(path, method, where, "response_status_removed", True,
                          f"response status {code} was removed")
            elif code not in old_codes:
                self.emit(path, method, where, "response_status_added", False,
                          f"response status {code} was added")
            else:
                self.compare_content(
                    path, method, where, _RESPONSE,
                    _resolve(self.base, old_codes[code]),
                    _resolve(self.candidate, new_codes[code]),
                )

    def compare_content(
        self, path: str, method: str, where: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _as_mapping(old.get("content"))
        new_content = _as_mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                path, method, f"{where}.{media_type}", direction,
                _as_mapping(old_content[media_type]).get("schema"),
                _as_mapping(new_content[media_type]).get("schema"),
                set(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_node: object,
        new_node: object,
        seen: set[tuple[int, int]],
    ) -> None:
        old, new = _resolve(self.base, old_node), _resolve(self.candidate, new_node)
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.emit(path, method, where, "type_changed", True,
                      f"type changed from {old_type!r} to {new_type!r}")

        old_enum, new_enum = _enum_values(old), _enum_values(new)
        if old_enum is not None and new_enum is not None:
            removed = sorted(old_enum.keys() - new_enum.keys())
            added = sorted(new_enum.keys() - old_enum.keys())
            if removed:
                self.emit(path, method, where, "enum_narrowed", True,
                          f"enum values removed: {', '.join(removed)}")
            if added:
                self.emit(path, method, where, "enum_widened", False,
                          f"enum values added: {', '.join(added)}")

        old_props = _as_mapping(old.get("properties"))
        new_props = _as_mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                if direction == _RESPONSE:
                    self.emit(path, method, field, "response_property_removed", True,
                              f"response property {name!r} was removed")
                else:
                    self.emit(path, method, field, "request_field_removed", False,
                              f"request field {name!r} was removed")
            elif name not in old_props:
                if direction == _RESPONSE:
                    self.emit(path, method, field, "response_property_added", False,
                              f"response property {name!r} was added")
                elif name in new_required:
                    self.emit(path, method, field, "required_request_field_added", True,
                              f"new required request field {name!r}")
                else:
                    self.emit(path, method, field, "optional_request_field_added", False,
                              f"new optional request field {name!r}")
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.emit(path, method, field, "request_field_became_required", True,
                              f"request field {name!r} became required")
                self.compare_schema(
                    path, method, field, direction, old_props[name], new_props[name], seen
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, f"{where}[]", direction, old["items"], new["items"], seen
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
