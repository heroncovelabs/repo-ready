"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiff`
holding sorted :class:`ChangeRecord` entries and a ``has_breaking_changes``
gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (operations);
* operation parameters, merged with path-level parameters and keyed by
  ``in`` and ``name``;
* ``requestBody``: whether it is required, its media types and their schemas;
* ``responses``: status codes, their media types and their schemas.

Schemas are walked through ``properties``, ``required``, ``enum``, ``type``
and ``items``.  Local ``$ref`` pointers (``#/components/...``) are resolved
against the document they appear in; recursive references are visited once.

A change is *breaking* when a client written against the base document may
stop working against the candidate.  Request-side schemas (parameters and
request bodies) break when they accept less: a newly required field or
parameter, a narrowed enum, a changed type.  Response-side schemas break when
they promise less or return something unexpected: a removed property, a
widened enum, a changed type.  Removed paths, operations, parameters, media
types and response status codes are breaking; additions of optional
elements are not.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "request_media_type_removed",
        "request_required_field_added",
        "request_field_became_required",
        "request_enum_narrowed",
        "type_changed",
        "response_status_removed",
        "response_media_type_removed",
        "response_property_removed",
        "response_enum_widened",
    }
)


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``path`` is the URL template (``/pets/{id}``) and ``method`` the upper-case
    HTTP method, empty for path-level changes.  ``location`` points inside the
    operation, such as ``parameters.query.limit``,
    ``requestBody.application/json.owner.name`` or
    ``responses.200.application/json.items[].id``.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records produced by :func:`diff_openapi`."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(node: object, document: Mapping) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref seen."""
    ref = None
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in visited:
            return {}, ref
        visited.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return node, ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add("path_removed", path, "", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", path, "", "", f"path {path} was added")
            else:
                self.compare_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = method.upper()
            if method in old_item and method not in new_item:
                self.add("operation_removed", path, label, "", f"{label} {path} was removed")
            elif method in new_item and method not in old_item:
                self.add("operation_added", path, label, "", f"{label} {path} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(
                    path, label,
                    self.parameters(old_item, old_op, self.base),
                    self.parameters(new_item, new_op, self.candidate),
                )
                self.compare_request_body(path, label, old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(path, label, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(item: Mapping, operation: Mapping, document: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters, the latter winning."""
        merged: dict[tuple[str, str], Mapping] = {}
        for parameter in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _mapping(_resolve(parameter, document)[0])
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            if key not in new_params:
                self.add("parameter_removed", path, method, location, f"parameter {location} was removed")
                continue
            now_required = _is_required(new_params[key])
            if key not in old_params:
                kind = "required_parameter_added" if now_required else "optional_parameter_added"
                state = "required" if now_required else "optional"
                self.add(kind, path, method, location, f"{state} parameter {location} was added")
                continue
            was_required = _is_required(old_params[key])
            if now_required and not was_required:
                self.add("parameter_became_required", path, method, location, f"parameter {location} is now required")
            elif was_required and not now_required:
                self.add("parameter_became_optional", path, method, location, f"parameter {location} is now optional")
            self.compare_schema(
                old_params[key].get("schema"), new_params[key].get("schema"),
                path, method, location, "request", frozenset(),
            )

    def compare_request_body(self, path: str, method: str, old_body: object, new_body: object) -> None:
        old_body = _mapping(_resolve(old_body, self.base)[0])
        new_body = _mapping(_resolve(new_body, self.candidate)[0])
        was_required, now_required = bool(old_body.get("required")), bool(new_body.get("required"))
        if now_required and not was_required:
            self.add("request_body_became_required", path, method, "requestBody", "request body is now required")
        elif was_required and not now_required:
            self.add("request_body_became_optional", path, method, "requestBody", "request body is now optional")
        self.compare_content(
            path, method, "requestBody", "request",
            _mapping(old_body.get("content")), _mapping(new_body.get("content")),
        )

    def compare_responses(self, path: str, method: str, old_responses: Mapping, new_responses: Mapping) -> None:
        old_by_status = {str(status): response for status, response in old_responses.items()}
        new_by_status = {str(status): response for status, response in new_responses.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            location = f"responses.{status}"
            if status not in new_by_status:
                self.add("response_status_removed", path, method, location, f"response status {status} was removed")
            elif status not in old_by_status:
                self.add("response_status_added", path, method, location, f"response status {status} was added")
            else:
                old_response = _mapping(_resolve(old_by_status[status], self.base)[0])
                new_response = _mapping(_resolve(new_by_status[status], self.candidate)[0])
                self.compare_content(
                    path, method, location, "response",
                    _mapping(old_response.get("content")), _mapping(new_response.get("content")),
                )

    def compare_content(
        self, path: str, method: str, location: str, direction: str, old_content: Mapping, new_content: Mapping
    ) -> None:
        for media_type in sorted(old_content.keys() | new_content.keys()):
            media_location = f"{location}.{media_type}"
            if media_type not in new_content:
                self.add(
                    f"{direction}_media_type_removed", path, method, media_location,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in old_content:
                self.add(
                    f"{direction}_media_type_added", path, method, media_location,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.compare_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    path, method, media_location, direction, frozenset(),
                )

    def compare_schema(
        self,
        old_schema: object,
        new_schema: object,
        path: str,
        method: str,
        location: str,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_schema, old_ref = _resolve(old_schema, self.base)
        new_schema, new_ref = _resolve(new_schema, self.candidate)
        if not isinstance(old_schema, Mapping) or not isinstance(new_schema, Mapping):
            return
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", path, method, location, f"{location} type changed from {old_type} to {new_type}")
        self.compare_enum(old_schema.get("enum"), new_schema.get("enum"), path, method, location, direction)
        self.compare_properties(old_schema, new_schema, path, method, location, direction, seen)
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                old_schema["items"], new_schema["items"], path, method, f"{location}[]", direction, seen
            )

    def compare_enum(
        self, old_enum: object, new_enum: object, path: str, method: str, location: str, direction: str
    ) -> None:
        if old_enum is None and new_enum is None:
            return
        # A missing enum accepts every value.
        old_values = None if old_enum is None else {_canonical(value) for value in old_enum}
        new_values = None if new_enum is None else {_canonical(value) for value in new_enum}
        narrowed = old_values is None or bool(new_values is not None and old_values - new_values)
        widened = new_values is None or bool(old_values is not None and new_values - old_values)
        if narrowed:
            dropped = "values outside the new enum" if old_values is None else ", ".join(sorted(old_values - new_values))
            self.add(f"{direction}_enum_narrowed", path, method, location, f"{location} enum dropped {dropped}")
        if widened:
            added = "values outside the old enum" if new_values is None else ", ".join(sorted(new_values - old_values))
            self.add(f"{direction}_enum_widened", path, method, location, f"{location} enum added {added}")

    def compare_properties(
        self,
        old_schema: Mapping,
        new_schema: Mapping,
        path: str,
        method: str,
        location: str,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old_props = _mapping(old_schema.get("properties"))
        new_props = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if direction == "response":
                if name not in new_props:
                    self.add("response_property_removed", path, method, field, f"response property {field} was removed")
                elif name not in old_props:
                    self.add("response_property_added", path, method, field, f"response property {field} was added")
            elif name not in new_props:
                self.add("request_field_removed", path, method, field, f"request field {field} was removed")
            elif name not in old_props:
                if name in new_required:
                    self.add("request_required_field_added", path, method, field, f"required request field {field} was added")
                else:
                    self.add("request_optional_field_added", path, method, field, f"optional request field {field} was added")
            elif name in new_required and name not in old_required:
                self.add("request_field_became_required", path, method, field, f"request field {field} is now required")
            elif name in old_required and name not in new_required:
                self.add("request_field_became_optional", path, method, field, f"request field {field} is now optional")
            if name in old_props and name in new_props:
                self.compare_schema(old_props[name], new_props[name], path, method, field, direction, seen)


def _is_required(parameter: Mapping) -> bool:
    return bool(parameter.get("required")) or parameter.get("in") == "path"


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The current OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location, kind and message, so the result depends only on the
        documents' contents.  ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes)))
