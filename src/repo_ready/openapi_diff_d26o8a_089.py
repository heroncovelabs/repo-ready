"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a supported subset of
the base and candidate documents:

* ``paths`` and their HTTP methods;
* operation parameters (path-level merged with operation-level, matched by
  ``in`` and ``name``), including their schemas;
* request bodies and the schema fields of each media type both sides declare;
* response status codes and the schema properties of each media type both
  sides declare.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per pair of nodes.  Absent sections count as empty.

Classification follows the client's point of view.  Removed endpoints,
methods, parameters, request fields, response status codes and response
properties are breaking, as are newly required parameters, request bodies and
request fields, and changed schema types.  Enums are direction aware: a
narrowed enum is breaking for input (parameters, request bodies) because
previously valid values are rejected, while a widened enum is breaking for
responses because clients may receive values they do not know.  Additions of
optional inputs and of response data are non-breaking.  :data:`CHANGE_KINDS`
maps every kind to whether it is breaking.

Change records are sorted by path, method (in :data:`HTTP_METHODS` order,
path-level records first), location and kind, so the result depends only on
the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Every change kind mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "method_removed": True,
    "method_added": False,
    "parameter_removed": True,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_made_required": True,
    "parameter_made_optional": False,
    "request_body_removed": True,
    "required_request_body_added": True,
    "optional_request_body_added": False,
    "request_body_made_required": True,
    "request_body_made_optional": False,
    "request_field_removed": True,
    "required_request_field_added": True,
    "optional_request_field_added": False,
    "request_field_made_required": True,
    "request_field_made_optional": False,
    "request_enum_narrowed": True,
    "request_enum_widened": False,
    "response_status_removed": True,
    "response_status_added": False,
    "response_property_removed": True,
    "response_property_added": False,
    "response_enum_narrowed": False,
    "response_enum_widened": True,
    "type_changed": True,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element inside the operation, such as
    ``parameters.query.limit``, ``requestBody[application/json].address.zip``
    or ``responses.200[application/json].items[].id``; it is empty for
    endpoint and method changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records between two documents."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether any change is breaking: the gate verdict."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node``; unresolvable refs yield ``{}``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return node


def _sort_key(change: ApiChange) -> tuple:
    method_order = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_order, change.location, change.kind)


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(ApiChange(kind, CHANGE_KINDS[kind], path, method, location, message))

    def compare(self) -> list[ApiChange]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add("endpoint_removed", path, None, "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("endpoint_added", path, None, "", f"path {path} was added")
            else:
                self._compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add("method_removed", path, method, "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add("method_added", path, method, "", f"operation {route} was added")
            elif method in old_item:
                old_op = _mapping(old_item[method])
                new_op = _mapping(new_item[method])
                self._compare_parameters(
                    path, method,
                    self._parameters(self.base, old_item, old_op),
                    self._parameters(self.candidate, new_item, new_op),
                )
                self._compare_request_body(
                    path, method,
                    _mapping(_resolve(self.base, old_op.get("requestBody"))),
                    _mapping(_resolve(self.candidate, new_op.get("requestBody"))),
                )
                self._compare_responses(
                    path, method,
                    _mapping(old_op.get("responses")),
                    _mapping(new_op.get("responses")),
                )

    @staticmethod
    def _parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def _compare_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old_params.keys() | new_params.keys()):
            location, name = key
            pointer = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r} of {route}"
            if key not in new_params:
                self.add("parameter_removed", path, method, pointer, f"{label} was removed")
                continue
            new_required = location == "path" or new_params[key].get("required") is True
            if key not in old_params:
                kind = "required_parameter_added" if new_required else "optional_parameter_added"
                self.add(kind, path, method, pointer, f"{label} was added")
                continue
            old_required = location == "path" or old_params[key].get("required") is True
            if new_required and not old_required:
                self.add("parameter_made_required", path, method, pointer, f"{label} is now required")
            elif old_required and not new_required:
                self.add("parameter_made_optional", path, method, pointer, f"{label} is now optional")
            self._compare_schema(
                path, method, pointer,
                old_params[key].get("schema"), new_params[key].get("schema"),
                "request", frozenset(),
            )

    def _compare_request_body(
        self, path: str, method: str, old_body: Mapping, new_body: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        new_required = new_body.get("required") is True
        if old_body and not new_body:
            self.add("request_body_removed", path, method, "requestBody",
                     f"request body of {route} was removed")
            return
        if new_body and not old_body:
            kind = "required_request_body_added" if new_required else "optional_request_body_added"
            self.add(kind, path, method, "requestBody", f"request body of {route} was added")
            return
        old_required = old_body.get("required") is True
        if new_required and not old_required:
            self.add("request_body_made_required", path, method, "requestBody",
                     f"request body of {route} is now required")
        elif old_required and not new_required:
            self.add("request_body_made_optional", path, method, "requestBody",
                     f"request body of {route} is now optional")
        self._compare_content(path, method, "requestBody", old_body, new_body, "request")

    def _compare_responses(
        self, path: str, method: str, old_responses: Mapping, new_responses: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_by_status = {str(status): response for status, response in old_responses.items()}
        new_by_status = {str(status): response for status, response in new_responses.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            pointer = f"responses.{status}"
            if status not in new_by_status:
                self.add("response_status_removed", path, method, pointer,
                         f"response {status} of {route} was removed")
            elif status not in old_by_status:
                self.add("response_status_added", path, method, pointer,
                         f"response {status} of {route} was added")
            else:
                self._compare_content(
                    path, method, pointer,
                    _mapping(_resolve(self.base, old_by_status[status])),
                    _mapping(_resolve(self.candidate, new_by_status[status])),
                    "response",
                )

    def _compare_content(
        self, path: str, method: str, pointer: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self._compare_schema(
                path, method, f"{pointer}[{media_type}]",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                direction, frozenset(),
            )

    def _compare_schema(
        self,
        path: str,
        method: str,
        pointer: str,
        old_schema: object,
        new_schema: object,
        direction: str,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_schema)
        new = _resolve(self.candidate, new_schema)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}
        route = f"{method.upper()} {path}"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", path, method, pointer,
                     f"{pointer} of {route} changed type from {old_type!r} to {new_type!r}")
            return

        self._compare_enum(path, method, pointer, old.get("enum"), new.get("enum"), direction)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{pointer}.{name}"
            if direction == "request":
                if name not in new_props:
                    self.add("request_field_removed", path, method, field,
                             f"request field {field} of {route} was removed")
                elif name not in old_props:
                    kind = ("required_request_field_added" if name in new_required
                            else "optional_request_field_added")
                    self.add(kind, path, method, field,
                             f"request field {field} of {route} was added")
                elif name in new_required and name not in old_required:
                    self.add("request_field_made_required", path, method, field,
                             f"request field {field} of {route} is now required")
                elif name in old_required and name not in new_required:
                    self.add("request_field_made_optional", path, method, field,
                             f"request field {field} of {route} is now optional")
            elif name not in new_props:
                self.add("response_property_removed", path, method, field,
                         f"response property {field} of {route} was removed")
            elif name not in old_props:
                self.add("response_property_added", path, method, field,
                         f"response property {field} of {route} was added")
            if name in old_props and name in new_props:
                self._compare_schema(
                    path, method, field, old_props[name], new_props[name], direction, seen
                )

        if "items" in old and "items" in new:
            self._compare_schema(
                path, method, f"{pointer}[]", old["items"], new["items"], direction, seen
            )

    def _compare_enum(
        self, path: str, method: str, pointer: str, old_enum: object, new_enum: object,
        direction: str,
    ) -> None:
        old_values = old_enum if isinstance(old_enum, list) else None
        new_values = new_enum if isinstance(new_enum, list) else None
        if old_values is None and new_values is None:
            return
        # A missing enum allows every value, so adding one narrows and dropping one widens.
        narrowed = new_values is not None and (
            old_values is None or any(value not in new_values for value in old_values)
        )
        widened = old_values is not None and (
            new_values is None or any(value not in old_values for value in new_values)
        )
        route = f"{method.upper()} {path}"
        if narrowed:
            self.add(f"{direction}_enum_narrowed", path, method, pointer,
                     f"enum of {pointer} of {route} was narrowed")
        if widened:
            self.add(f"{direction}_enum_widened", path, method, pointer,
                     f"enum of {pointer} of {route} was widened")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` against ``candidate``.

    Args:
        base: The current document, as parsed from JSON or YAML.
        candidate: The proposed document.

    Returns:
        The change records, sorted by path, method, location and kind, with
        ``has_breaking_changes`` set when any record is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Comparator(base, candidate).compare()))
