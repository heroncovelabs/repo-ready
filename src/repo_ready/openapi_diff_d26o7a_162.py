"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents (mappings, as returned by :func:`json.loads`, or their JSON text)
and returns a :class:`ComparisonReport` whose ``changes`` are sorted
:class:`ChangeRecord` values.  ``has_breaking_changes`` is the gate verdict.

Subset compared:

* paths, and the HTTP operations under them (:data:`HTTP_METHODS`);
* parameters, identified by ``(in, name)``; path-level parameters are
  merged under the operation's own, and path parameters are always required;
* request bodies: presence, ``required`` and media types with their schemas;
* responses: status codes and their media types with their schemas;
* schemas, through ``type``, ``enum``, ``required``, ``properties`` and
  ``items`` (nested objects and arrays are compared recursively).

Local ``$ref`` pointers (``#/...``) are resolved.  Other schema keywords such
as ``allOf``, ``oneOf`` and ``additionalProperties`` are not compared.

Each change kind in :data:`CHANGE_KINDS` is breaking or not.  A schema node
is compared under one of three sides:

``parameter``
    A parameter's own schema.  Its properties are compared as request fields.
``request_field``
    A field a client sends.  Adding it required, making an optional field
    required, changing its type, or narrowing its enum breaks clients; adding
    it optional, removing it, making it optional, or widening its enum does
    not.
``response_property``
    A field a server returns.  Removing it, making a required one optional,
    changing its type, or narrowing its enum breaks clients; adding one, or
    making an optional one required, does not.

Narrowing an enum is breaking on requests and responses alike.  Removing an
enum altogether widens the values and is not breaking.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "ComparisonReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind, mapped to whether it is breaking for API clients.
CHANGE_KINDS: dict[str, bool] = {
    "path_added": False,
    "path_removed": True,
    "operation_added": False,
    "operation_removed": True,
    "parameter_removed": False,
    "parameter_added_optional": False,
    "parameter_added_required": True,
    "parameter_made_optional": False,
    "parameter_made_required": True,
    "parameter_type_changed": True,
    "parameter_enum_narrowed": True,
    "parameter_enum_widened": False,
    "request_body_added_optional": False,
    "request_body_added_required": True,
    "request_body_removed": False,
    "request_body_made_optional": False,
    "request_body_made_required": True,
    "request_media_type_added": False,
    "request_media_type_removed": True,
    "request_field_added_optional": False,
    "request_field_added_required": True,
    "request_field_removed": False,
    "request_field_made_optional": False,
    "request_field_made_required": True,
    "request_field_type_changed": True,
    "request_field_enum_narrowed": True,
    "request_field_enum_widened": False,
    "response_status_added": False,
    "response_status_removed": True,
    "response_media_type_added": False,
    "response_media_type_removed": True,
    "response_property_added_optional": False,
    "response_property_added_required": False,
    "response_property_removed": True,
    "response_property_made_optional": True,
    "response_property_made_required": False,
    "response_property_type_changed": True,
    "response_property_enum_narrowed": True,
    "response_property_enum_widened": False,
}


@dataclass(frozen=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``method`` is the lower-case HTTP method and ``status`` the response
    status code; each is ``None`` when the change is above that level.
    ``location`` is the parameter's ``in`` value, or ``"body"`` for request
    and response bodies, with ``name`` the parameter name or media type.
    ``field`` is the dotted path of a property inside a schema (``[]`` marks
    array items), empty for the schema root.  ``breaking`` is taken from
    :data:`CHANGE_KINDS`.
    """

    kind: str
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    field: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonReport:
    """The changes between two documents, sorted deterministically."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change breaks API clients."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Where:
    path: str
    method: str | None = None
    status: str | None = None
    location: str | None = None
    name: str | None = None


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _resolve(document: Mapping, node: object) -> object:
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
    return node


def _mapping(value: object, what: str) -> Mapping:
    """Return ``value`` if it is an object, an empty mapping if absent."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be an object")
    return value


def _names(value: object, what: str) -> set[str]:
    if value is None:
        return set()
    if not isinstance(value, list):
        raise ValueError(f"{what} must be an array")
    return {item for item in value if isinstance(item, str)}


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emit(self, where: _Where, kind: str, message: str, field: str = "") -> None:
        self.changes.append(
            ChangeRecord(
                kind=kind,
                path=where.path,
                method=where.method,
                status=where.status,
                location=where.location,
                name=where.name,
                field=field,
                breaking=CHANGE_KINDS[kind],
                message=message,
            )
        )

    # -- paths and operations -------------------------------------------------

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "before 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "after 'paths'")
        for path in sorted(old_paths):
            where = _Where(path)
            if path not in new_paths:
                self.emit(where, "path_removed", f"path {path} was removed")
                continue
            old_item = _resolve(self.base, old_paths[path])
            new_item = _resolve(self.candidate, new_paths[path])
            old_item = _mapping(old_item, f"before path {path}")
            new_item = _mapping(new_item, f"after path {path}")
            self._compare_path(path, old_item, new_item)
        for path in sorted(new_paths):
            if path not in old_paths:
                self.emit(_Where(path), "path_added", f"path {path} was added")

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op = self._operation(self.base, old_item, method, path)
            new_op = self._operation(self.candidate, new_item, method, path)
            where = _Where(path, method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if old_op is None:
                self.emit(where, "operation_added", f"operation {route} was added")
            elif new_op is None:
                self.emit(where, "operation_removed", f"operation {route} was removed")
            else:
                self._compare_operation(where, old_op, new_op)

    def _operation(self, document: Mapping, item: Mapping, method: str, path: str) -> dict | None:
        """Return the parts of one operation this comparator reads, or ``None``."""
        operation = item.get(method)
        if operation is None:
            return None
        operation = _mapping(_resolve(document, operation), f"{method} {path}")
        shared = self._parameters(document, item.get("parameters"), path)
        own = self._parameters(document, operation.get("parameters"), path)
        body = _resolve(document, operation.get("requestBody"))
        if body is not None:
            body = _mapping(body, f"requestBody of {method} {path}")
        responses = _mapping(operation.get("responses"), f"responses of {method} {path}")
        return {
            "parameters": {**shared, **own},
            "request_body": body,
            "responses": {
                str(status): _mapping(_resolve(document, response), f"response {status}")
                for status, response in responses.items()
            },
        }

    def _parameters(self, document: Mapping, declared: object, path: str) -> dict:
        """Map each ``(in, name)`` to ``(required, schema)``."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"parameters of {path} must be an array")
        result: dict[tuple[str, str], tuple[bool, object]] = {}
        for entry in declared:
            parameter = _resolve(document, entry)
            if not isinstance(parameter, Mapping):
                raise ValueError(f"parameter of {path} must be an object")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter of {path} needs string 'name' and 'in'")
            required = location == "path" or parameter.get("required") is True
            result[(location, name)] = (required, parameter.get("schema"))
        return result

    def _compare_operation(self, where: _Where, old_op: dict, new_op: dict) -> None:
        self._compare_parameters(where, old_op["parameters"], new_op["parameters"])
        self._compare_request_body(where, old_op["request_body"], new_op["request_body"])
        self._compare_responses(where, old_op["responses"], new_op["responses"])

    # -- parameters -----------------------------------------------------------

    def _compare_parameters(self, where: _Where, old: dict, new: dict) -> None:
        for location, name in sorted(old):
            target = _Where(where.path, where.method, None, location, name)
            label = f"parameter {name!r} in {location}"
            if (location, name) not in new:
                self.emit(target, "parameter_removed", f"{label} was removed")
                continue
            old_required, old_schema = old[(location, name)]
            new_required, new_schema = new[(location, name)]
            if not old_required and new_required:
                self.emit(target, "parameter_made_required", f"{label} is now required")
            elif old_required and not new_required:
                self.emit(target, "parameter_made_optional", f"{label} is now optional")
            if old_schema is not None and new_schema is not None:
                self._schema(target, "parameter", "", old_schema, new_schema, set())
        for location, name in sorted(new):
            if (location, name) in old:
                continue
            target = _Where(where.path, where.method, None, location, name)
            required = new[(location, name)][0]
            kind = "parameter_added_required" if required else "parameter_added_optional"
            word = "required" if required else "optional"
            self.emit(target, kind, f"{word} parameter {name!r} in {location} was added")

    # -- request bodies -------------------------------------------------------

    def _compare_request_body(self, where: _Where, old: Mapping | None, new: Mapping | None) -> None:
        if old is None and new is None:
            return
        if old is None:
            required = new.get("required") is True
            kind = "request_body_added_required" if required else "request_body_added_optional"
            self.emit(where, kind, "request body was added")
            return
        if new is None:
            self.emit(where, "request_body_removed", "request body was removed")
            return
        old_required = old.get("required") is True
        new_required = new.get("required") is True
        if not old_required and new_required:
            self.emit(where, "request_body_made_required", "request body is now required")
        elif old_required and not new_required:
            self.emit(where, "request_body_made_optional", "request body is now optional")
        self._media_types(where, "request", "request_field", old, new)

    # -- responses ------------------------------------------------------------

    def _compare_responses(self, where: _Where, old: dict, new: dict) -> None:
        for status in sorted(old):
            target = _Where(where.path, where.method, status)
            if status not in new:
                self.emit(target, "response_status_removed", f"response {status} was removed")
            else:
                self._media_types(target, "response", "response_property", old[status], new[status])
        for status in sorted(new):
            if status not in old:
                target = _Where(where.path, where.method, status)
                self.emit(target, "response_status_added", f"response {status} was added")

    # -- media types and schemas ----------------------------------------------

    def _media_types(
        self, where: _Where, prefix: str, side: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"), f"{prefix} content")
        new_content = _mapping(new.get("content"), f"{prefix} content")
        for media in sorted(old_content):
            target = _Where(where.path, where.method, where.status, "body", media)
            if media not in new_content:
                self.emit(
                    target, f"{prefix}_media_type_removed", f"{prefix} media type {media} was removed"
                )
                continue
            old_schema = _mapping(old_content[media], f"{media} media type").get("schema")
            new_schema = _mapping(new_content[media], f"{media} media type").get("schema")
            if old_schema is not None and new_schema is not None:
                self._schema(target, side, "", old_schema, new_schema, set())
        for media in sorted(new_content):
            if media not in old_content:
                target = _Where(where.path, where.method, where.status, "body", media)
                self.emit(
                    target, f"{prefix}_media_type_added", f"{prefix} media type {media} was added"
                )

    def _schema(
        self, where: _Where, side: str, field: str, old_node: object, new_node: object,
        active: set[tuple[int, int]],
    ) -> None:
        """Compare two schema nodes; ``side`` says how their fields are used."""
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in active:  # recursive schema already being compared
            return
        active.add(pair)
        try:
            self._schema_body(where, side, field, old, new, active)
        finally:
            active.discard(pair)

    def _schema_body(
        self, where: _Where, side: str, field: str, old: Mapping, new: Mapping,
        active: set[tuple[int, int]],
    ) -> None:
        label = field or "value"
        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.emit(
                where, f"{side}_type_changed",
                f"{label} type changed from {old['type']} to {new['type']}", field,
            )
        self._enum(where, side, field, old, new)

        child_side = "request_field" if side == "parameter" else side
        old_props = _mapping(old.get("properties"), "properties")
        new_props = _mapping(new.get("properties"), "properties")
        old_required = _names(old.get("required"), "required")
        new_required = _names(new.get("required"), "required")
        for name in sorted(old_props):
            child = _join(field, name)
            if name not in new_props:
                self.emit(where, f"{child_side}_removed", f"field {child} was removed", child)
                continue
            if name not in old_required and name in new_required:
                self.emit(where, f"{child_side}_made_required", f"field {child} is now required", child)
            elif name in old_required and name not in new_required:
                self.emit(where, f"{child_side}_made_optional", f"field {child} is now optional", child)
            self._schema(where, child_side, child, old_props[name], new_props[name], active)
        for name in sorted(new_props):
            if name in old_props:
                continue
            child = _join(field, name)
            if name in new_required:
                self.emit(where, f"{child_side}_added_required", f"required field {child} was added", child)
            else:
                self.emit(where, f"{child_side}_added_optional", f"optional field {child} was added", child)

        if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
            self._schema(where, child_side, f"{field}[]", old["items"], new["items"], active)

    def _enum(self, where: _Where, side: str, field: str, old: Mapping, new: Mapping) -> None:
        old_values = _enum_values(old)
        new_values = _enum_values(new)
        if old_values is None and new_values is None:
            return
        label = field or "value"
        if new_values is None:
            self.emit(where, f"{side}_enum_widened", f"enum was removed from {label}", field)
            return
        if old_values is None:
            self.emit(where, f"{side}_enum_narrowed", f"enum was added to {label}", field)
            return
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self.emit(
                where, f"{side}_enum_narrowed",
                f"enum values {_render(removed)} were removed from {label}", field,
            )
        if added:
            self.emit(
                where, f"{side}_enum_widened",
                f"enum values {_render(added)} were added to {label}", field,
            )


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError("enum must be an array")
    return values


def _render(values: list) -> str:
    return ", ".join(json.dumps(value) for value in values)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.status or "",
        change.location or "",
        change.name or "",
        change.field,
        change.kind,
    )


def compare_openapi(base: object, candidate: object) -> ComparisonReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        A :class:`ComparisonReport` with every change sorted by path, method,
        status, location, name, field and kind.  ``has_breaking_changes`` is
        ``True`` when any change breaks clients.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, is malformed in the
            compared subset, or has a ``$ref`` that is not local or does not
            resolve.
    """
    differ = _Differ(_load(base, "base"), _load(candidate, "candidate"))
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return ComparisonReport(changes)
