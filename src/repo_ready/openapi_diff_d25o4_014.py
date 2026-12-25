"""Classify the changes between two OpenAPI 3.x documents.

Pure standard library.  :func:`compare_openapi` compares a ``base`` and a
``candidate`` document (both mappings) and returns every detected change as
breaking or non-breaking:

=============================  ========
kind                           breaking
=============================  ========
``endpoint_removed``           yes
``endpoint_added``             no
``required_parameter_added``   yes
``optional_parameter_added``   no
``parameter_removed``          yes
``request_body_required``      yes
``request_body_added``         no
``required_field_added``       yes
``optional_field_added``       no
``request_field_removed``      yes
``response_field_removed``     yes
``response_field_added``       no
``enum_narrowed``              yes
``enum_widened``               no
``media_type_removed``         yes
``media_type_added``           no
``response_removed``           yes
``response_added``             no
=============================  ========

An endpoint is one HTTP method of one path, matched by the exact path key.  A
parameter or request body that is new and required, or that was optional and
became required, is breaking.  An enum is narrowed when a value is no longer
allowed, including when an enum is added to an unrestricted schema.

The supported schema subset is ``properties``, ``required``, ``items``,
``enum``, ``allOf``, ``readOnly`` (ignored in requests), ``writeOnly`` (ignored
in responses) and local ``$ref`` pointers.  Other keywords, such as ``type``,
``oneOf`` and ``anyOf``, are not compared.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "ComparisonResult", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_BREAKING = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_removed": True,
    "request_body_required": True,
    "request_body_added": False,
    "required_field_added": True,
    "optional_field_added": False,
    "request_field_removed": True,
    "response_field_removed": True,
    "response_field_added": False,
    "enum_narrowed": True,
    "enum_widened": False,
    "media_type_removed": True,
    "media_type_added": False,
    "response_removed": True,
    "response_added": False,
}


@dataclass(frozen=True)
class ApiChange:
    """One change between two OpenAPI documents.

    ``location`` is empty for endpoint changes.  Otherwise it is a dotted
    pointer such as ``request.application/json.user.name``,
    ``response.200.application/json.[].id`` or ``parameter.query.limit``,
    where ``[]`` stands for array items.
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
class ComparisonResult:
    """Sorted changes and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object, label: str) -> Mapping:
    """Return ``value`` as a mapping, treating ``None`` as empty."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _array(value: object, label: str) -> list:
    """Return ``value`` as a list, treating ``None`` as empty."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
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
    return _mapping(node, label)


def _parts(document: Mapping, nodes: list) -> list[Mapping]:
    """Expand ``$ref`` and ``allOf`` into the schema objects that all apply."""
    pending = list(nodes)
    parts: list[Mapping] = []
    seen: set[int] = set()
    while pending:
        node = pending.pop(0)
        if isinstance(node, bool):
            continue
        schema = _resolve(document, node, "schema")
        if id(schema) not in seen:
            seen.add(id(schema))
            parts.append(schema)
            pending.extend(_array(schema.get("allOf"), "allOf"))
    return parts


def _properties(parts: list[Mapping]) -> dict[str, list]:
    properties: dict[str, list] = {}
    for part in parts:
        for name, schema in _mapping(part.get("properties"), "properties").items():
            properties.setdefault(name, []).append(schema)
    return properties


def _required(parts: list[Mapping]) -> set[str]:
    return {name for part in parts for name in _array(part.get("required"), "required")}


def _enum(parts: list[Mapping]) -> set[str] | None:
    """Return the allowed values as JSON text, or ``None`` when unrestricted."""
    allowed: set[str] | None = None
    for part in parts:
        if "enum" in part:
            values = {json.dumps(v, sort_keys=True) for v in _array(part["enum"], "enum")}
            allowed = values if allowed is None else allowed & values
    return allowed


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: set[ApiChange] = set()

    def add(self, path: str, method: str, location: str, kind: str, detail: str = "") -> None:
        subject = f"{method.upper()} {path}" + (f" {location}" if location else "")
        message = f"{subject}: {kind.replace('_', ' ')}{detail}"
        self.changes.add(ApiChange(path, method, location, kind, _BREAKING[kind], message))

    def schema(
        self,
        route: tuple[str, str],
        location: str,
        old_nodes: list,
        new_nodes: list,
        request: bool,
        active: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas, descending into properties and array items."""
        old_parts = _parts(self.base, old_nodes)
        new_parts = _parts(self.candidate, new_nodes)
        key = (frozenset(map(id, old_parts)), frozenset(map(id, new_parts)))
        if key in active:  # recursive schema already being compared
            return
        active = active | {key}

        old_enum, new_enum = _enum(old_parts), _enum(new_parts)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            removed = sorted((old_enum or set()) - new_enum)
            detail = f" (removed {', '.join(removed)})" if removed else " (enum added)"
            self.add(*route, location, "enum_narrowed", detail)
        elif old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add(*route, location, "enum_widened")

        hidden = "readOnly" if request else "writeOnly"
        old_all, new_all = _properties(old_parts), _properties(new_parts)
        old_props, new_props = (
            {
                name: nodes
                for name, nodes in properties.items()
                if not any(part.get(hidden) is True for part in _parts(document, nodes))
            }
            for document, properties in ((self.base, old_all), (self.candidate, new_all))
        )

        newly_required: set[str] = set()
        if request:
            # A readOnly field was never required of clients, whatever ``required`` says.
            old_required = _required(old_parts) - (set(old_all) - set(old_props))
            new_required = _required(new_parts) - (set(new_all) - set(new_props))
            newly_required = new_required - old_required
            for name in newly_required:
                self.add(*route, f"{location}.{name}", "required_field_added")

        for name in set(old_props) - set(new_props):
            kind = "request_field_removed" if request else "response_field_removed"
            self.add(*route, f"{location}.{name}", kind)
        for name in set(new_props) - set(old_props) - newly_required:
            kind = "optional_field_added" if request else "response_field_added"
            self.add(*route, f"{location}.{name}", kind)
        for name in sorted(set(old_props) & set(new_props)):
            self.schema(
                route, f"{location}.{name}", old_props[name], new_props[name], request, active
            )

        old_items = [part["items"] for part in old_parts if "items" in part]
        new_items = [part["items"] for part in new_parts if "items" in part]
        if old_items or new_items:
            self.schema(route, f"{location}.[]", old_items, new_items, request, active)

    def content(
        self,
        route: tuple[str, str],
        location: str,
        old: Mapping,
        new: Mapping,
        request: bool,
    ) -> None:
        """Compare the media types of a request body or response."""
        old_content = _mapping(old.get("content"), "content")
        new_content = _mapping(new.get("content"), "content")
        for media in set(old_content) - set(new_content):
            self.add(*route, f"{location}.{media}", "media_type_removed")
        for media in set(new_content) - set(old_content):
            self.add(*route, f"{location}.{media}", "media_type_added")
        for media in sorted(set(old_content) & set(new_content)):
            old_schema = _mapping(old_content[media], media).get("schema", {})
            new_schema = _mapping(new_content[media], media).get("schema", {})
            self.schema(
                route,
                f"{location}.{media}",
                [{} if old_schema is None else old_schema],
                [{} if new_schema is None else new_schema],
                request,
            )

    def parameters(self, route: tuple[str, str], old: dict, new: dict) -> None:
        for location, name in set(old) - set(new):
            self.add(*route, f"parameter.{location}.{name}", "parameter_removed")
        for key,(required, schema) in new.items():
            location = f"parameter.{key[0]}.{key[1]}"
            was_required = key in old and old[key][0]
            if required and not was_required:
                self.add(*route, location, "required_parameter_added")
            elif key not in old:
                self.add(*route, location, "optional_parameter_added")
            if key in old:
                self.schema(route, location, [old[key][1]], [schema], True)

    def request_body(self, route: tuple[str, str], old: Mapping, new: Mapping) -> None:
        old_body = _resolve(self.base, old.get("requestBody"), "requestBody")
        new_body = _resolve(self.candidate, new.get("requestBody"), "requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(*route, "request", "request_body_required")
        elif new_body and not old_body:
            self.add(*route, "request", "request_body_added")
        if old_body:
            self.content(route, "request", old_body, new_body, True)

    def responses(self, route: tuple[str, str], old: Mapping, new: Mapping) -> None:
        old_codes, new_codes = (
            {
                str(code): response
                for code, response in _mapping(node.get("responses"), "responses").items()
                if not str(code).startswith("x-")
            }
            for node in (old, new)
        )
        for code in set(old_codes) - set(new_codes):
            self.add(*route, f"response.{code}", "response_removed")
        for code in set(new_codes) - set(old_codes):
            self.add(*route, f"response.{code}", "response_added")
        for code in sorted(set(old_codes) & set(new_codes)):
            self.content(
                route,
                f"response.{code}",
                _resolve(self.base, old_codes[code], f"response {code}"),
                _resolve(self.candidate, new_codes[code], f"response {code}"),
                False,
            )


def _parameter_map(document: Mapping, declared: object) -> dict:
    """Map ``(location, name)`` to ``(required, schema)``."""
    result = {}
    for entry in _array(declared, "parameters"):
        parameter = _resolve(document, entry, "parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
        required = location == "path" or parameter.get("required") is True
        schema = parameter.get("schema")
        result[(location, name)] = (required, {} if schema is None else schema)
    return result


def _endpoints(document: Mapping) -> dict[tuple[str, str], tuple[Mapping, dict]]:
    """Map ``(path, method)`` to the operation and its effective parameters."""
    endpoints = {}
    for path, node in _mapping(document.get("paths"), "paths").items():
        if str(path).startswith("x-"):
            continue
        item = _resolve(document, node, f"path {path}")
        shared = _parameter_map(document, item.get("parameters"))
        for method in HTTP_METHODS:
            if method in item:
                operation = _mapping(item[method], f"{method} {path}")
                own = _parameter_map(document, operation.get("parameters"))
                endpoints[(path, method)] = (operation, {**shared, **own})
    return endpoints


def compare_openapi(base: Mapping, candidate: Mapping) -> ComparisonResult:
    """Compare two OpenAPI 3.x documents.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes, sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, with ``has_breaking_changes`` set when any change
        is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")

    comparison = _Comparison(base, candidate)
    old, new = _endpoints(base), _endpoints(candidate)
    for path, method in set(old) - set(new):
        comparison.add(path, method, "", "endpoint_removed")
    for path, method in set(new) - set(old):
        comparison.add(path, method, "", "endpoint_added")
    for route in sorted(set(old) & set(new)):
        (old_operation, old_parameters), (new_operation, new_parameters) = old[route], new[route]
        comparison.parameters(route, old_parameters, new_parameters)
        comparison.request_body(route, old_operation, new_operation)
        comparison.responses(route, old_operation, new_operation)

    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (c.path, HTTP_METHODS.index(c.method), c.location, c.kind, c.message),
        )
    )
    return ComparisonResult(changes, any(change.breaking for change in changes))
