"""Compare a subset of two OpenAPI 3.x documents and classify the changes.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document and returns an :class:`OpenApiDiff` of sorted change records plus the
``has_breaking_changes`` gate verdict.

Breaking changes:

``endpoint_removed``
    A path and HTTP method that only the base declares.
``required_parameter_added``
    A parameter that is new and required, or changed from optional to required.
``request_body_required``
    A request body that is required now and was not before.
``request_field_required``
    A request field that is newly required.
``enum_narrowed``
    An ``enum`` that lost values, or was added to an existing schema, in a
    parameter, request body or response.
``response_property_removed``
    A response property that only the base declares.
``response_status_removed``
    A response status code that only the base declares.

Non-breaking changes are ``endpoint_added``, ``optional_parameter_added``,
``optional_request_field_added``, ``response_property_added`` and
``response_status_added``.

The compared schema subset is ``properties``, ``required``, ``enum``,
``items``, ``additionalProperties`` and ``allOf``, following local ``$ref``
pointers.  Other keywords (including ``oneOf`` and ``anyOf``) are ignored.
OpenAPI 3.1 boolean schemas are accepted and declare none of these keywords.
Paths, status codes and media types are matched by their exact key.

A change's ``location`` names what changed, for example ``parameter query
limit``, ``request application/json $.user.name`` or ``response 200
application/json $.items[].id`` (``[]`` is an array item and ``{}`` an
additional property).  Changes are sorted by path, method in
:data:`HTTP_METHODS` order, location, kind and message.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_NON_BREAKING_KINDS = frozenset(
    {
        "endpoint_added",
        "optional_parameter_added",
        "optional_request_field_added",
        "response_property_added",
        "response_status_added",
    }
)

#: Stands for a schema that a document does not declare (compared by identity).
_MISSING: Mapping = {}
#: A schema that exists but constrains none of the compared keywords.
_UNCONSTRAINED: Mapping = {}


@dataclass(frozen=True)
class OpenApiChange:
    """One change between two OpenAPI documents."""

    kind: str
    breaking: bool
    path: str
    method: str
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as absent."""
    if node is None:
        return _MISSING
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Return the object ``node`` is, or refers to."""
    return _mapping(_follow(document, node, label), label)


def _resolve_schema(document: Mapping, node: object, label: str) -> Mapping:
    """Like :func:`_resolve`, also accepting an OpenAPI 3.1 boolean schema."""
    target = _follow(document, node, label)
    # ``true`` and ``false`` declare none of the compared keywords.
    return _UNCONSTRAINED if isinstance(target, bool) else _mapping(target, label)


def _follow(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to what they name."""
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


@dataclass
class _Schema:
    """The compared parts of a schema, with its ``allOf`` members merged in."""

    properties: dict[str, list[object]]
    required: set[str]
    enum: dict[str, object] | None
    items: list[object]
    additional: list[object]


def _flatten(document: Mapping, nodes: list[object], label: str) -> _Schema:
    """Merge ``nodes``, all of which a value must satisfy, into one view."""
    merged = _Schema({}, set(), None, [], [])
    pending = list(nodes)
    seen: set[int] = set()
    while pending:
        schema = _resolve_schema(document, pending.pop(0), label)
        if id(schema) in seen:
            continue
        seen.add(id(schema))
        for name, child in _mapping(schema.get("properties"), f"{label}: 'properties'").items():
            merged.properties.setdefault(name, []).append(child)
        for name in _array(schema.get("required"), f"{label}: 'required'"):
            if not isinstance(name, str):
                raise ValueError(f"{label}: 'required' entries must be strings")
            merged.required.add(name)
        if "enum" in schema:
            values = {
                json.dumps(value, sort_keys=True, default=str): value
                for value in _array(schema["enum"], f"{label}: 'enum'")
            }
            if merged.enum is not None:
                values = {key: value for key, value in values.items() if key in merged.enum}
            merged.enum = values
        if isinstance(schema.get("items"), (Mapping, bool)):
            merged.items.append(schema["items"])
        if isinstance(schema.get("additionalProperties"), (Mapping, bool)):
            merged.additional.append(schema["additionalProperties"])
        pending.extend(_array(schema.get("allOf"), f"{label}: 'allOf'"))
    return merged


def _read_only(document: Mapping, nodes: list[object], label: str) -> bool:
    return any(
        _resolve_schema(document, node, label).get("readOnly") is True for node in nodes
    )


class _Comparison:
    """Collect the changes between a base and a candidate document."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, kind: str, path: str, method: str, location: str, detail: str) -> None:
        message = f"{method.upper()} {path}: {detail}"
        self.changes.append(
            OpenApiChange(kind, kind not in _NON_BREAKING_KINDS, path, method, location, message)
        )

    def schema(
        self,
        old_nodes: list[object],
        new_nodes: list[object],
        route: tuple[str, str],
        direction: str,
        location: str,
        optional_body: bool = False,
        active: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas; ``direction`` is parameter, request or response."""
        # A recursive schema reaches the same pair of nodes again; stop there.
        key = (
            tuple(id(_resolve_schema(self.base, node, location)) for node in old_nodes),
            tuple(id(_resolve_schema(self.candidate, node, location)) for node in new_nodes),
        )
        if key in active:
            return
        active = active | {key}
        old = _flatten(self.base, old_nodes, f"base {location}")
        new = _flatten(self.candidate, new_nodes, f"candidate {location}")
        # A ``false`` schema allowed no value, so nothing can narrow it.
        existed = any(node is not _MISSING for node in old_nodes) and not any(
            _follow(self.base, node, location) is False for node in old_nodes
        )

        if new.enum is not None and existed:
            if old.enum is None:
                self.add("enum_narrowed", *route, location, f"enum added at {location}")
            else:
                removed = [old.enum[value] for value in sorted(set(old.enum) - set(new.enum))]
                if removed:
                    detail = f"enum at {location} no longer allows {removed!r}"
                    self.add("enum_narrowed", *route, location, detail)

        if direction == "request":
            self.request_fields(old, new, route, location, optional_body)
        elif direction == "response":
            for name in old.properties.keys() - new.properties.keys():
                field = f"{location}.{name}"
                self.add("response_property_removed", *route, field, f"{field} was removed")
            for name in new.properties.keys() - old.properties.keys():
                field = f"{location}.{name}"
                self.add("response_property_added", *route, field, f"{field} was added")

        children = [
            (f"{location}.{name}", old.properties[name], new.properties[name])
            for name in sorted(old.properties.keys() & new.properties.keys())
        ]
        for suffix, old_child, new_child in (
            ("[]", old.items, new.items),
            ("{}", old.additional, new.additional),
        ):
            # ``false`` allowed no item or extra property, so nothing can break.
            if any(_follow(self.base, node, location) is False for node in old_child):
                continue
            # A newly declared schema constrains values an existing one allowed.
            # A dropped one still removes every response property in it.
            if new_child or (old_child and direction == "response"):
                undeclared = _UNCONSTRAINED if existed else _MISSING
                children.append(
                    (location + suffix, old_child or [undeclared], new_child or [_MISSING])
                )
        for field, old_child, new_child in children:
            self.schema(
                old_child, new_child, route, direction, field, optional_body, active
            )

    def request_fields(
        self,
        old: _Schema,
        new: _Schema,
        route: tuple[str, str],
        location: str,
        optional_body: bool,
    ) -> None:
        """Report newly required and newly added optional request fields.

        ``optional_body`` marks a body that is new and optional: no existing
        client sends it, so none of its fields is newly required.
        """
        added = new.properties.keys() - old.properties.keys()
        for name in sorted(added | new.required):
            field = f"{location}.{name}"
            # ``required`` does not apply to read-only fields in requests.
            required = (
                not optional_body
                and name in new.required
                and not _read_only(self.candidate, new.properties.get(name, []), field)
            )
            was_required = name in old.required and not _read_only(
                self.base, old.properties.get(name, []), field
            )
            if required and not was_required:
                self.add("request_field_required", *route, field, f"{field} is now required")
            elif name in added and not required:
                detail = f"optional {field} was added"
                self.add("optional_request_field_added", *route, field, detail)

    def parameters(
        self, document: Mapping, declared: object, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map each declared parameter's ``(location, name)`` to its object."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in _array(declared, f"{label}: 'parameters'"):
            parameter = _resolve(document, entry, label)
            name, where = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(where, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
            result[(where, name)] = parameter
        return result

    def operation_parameters(
        self, old: dict, new: dict, route: tuple[str, str]
    ) -> None:
        for (where, name), parameter in new.items():
            location = f"parameter {where} {name}"
            previous = old.get((where, name))
            required = where == "path" or parameter.get("required") is True
            was_required = previous is not None and (
                where == "path" or previous.get("required") is True
            )
            if required and not was_required:
                detail = f"{location} is now required"
                self.add("required_parameter_added", *route, location, detail)
            elif previous is None:
                detail = f"optional {location} was added"
                self.add("optional_parameter_added", *route, location, detail)
            if previous is not None:
                self.schema(
                    [previous.get("schema", _MISSING)],
                    [parameter.get("schema", _MISSING)],
                    route,
                    "parameter",
                    location,
                )

    def request_body(self, old: object, new: object, route: tuple[str, str]) -> None:
        old_body = _resolve(self.base, old, "base requestBody")
        new_body = _resolve(self.candidate, new, "candidate requestBody")
        required = new_body.get("required") is True
        if required and old_body.get("required") is not True:
            self.add(
                "request_body_required", *route, "request", "request body is now required"
            )
        old_content = _mapping(old_body.get("content"), "base request 'content'")
        new_content = _mapping(new_body.get("content"), "candidate request 'content'")
        for media, entry in new_content.items():
            # A media type added to an existing body is one clients need not use.
            if old_body is not _MISSING and media not in old_content:
                continue
            old_media = _mapping(old_content.get(media), f"base request {media}")
            new_media = _mapping(entry, f"candidate request {media}")
            self.schema(
                [old_media.get("schema", _MISSING)],
                [new_media.get("schema", _MISSING)],
                route,
                "request",
                f"request {media} $",
                optional_body=old_body is _MISSING and not required,
            )

    def responses(self, old: object, new: object, route: tuple[str, str]) -> None:
        old_codes = _status_codes(old, "base responses")
        new_codes = _status_codes(new, "candidate responses")
        for code in old_codes.keys() - new_codes.keys():
            detail = f"response status {code} was removed"
            self.add("response_status_removed", *route, f"response {code}", detail)
        for code in new_codes.keys() - old_codes.keys():
            detail = f"response status {code} was added"
            self.add("response_status_added", *route, f"response {code}", detail)
        for code in sorted(old_codes.keys() & new_codes.keys()):
            old_response = _resolve(self.base, old_codes[code], f"base response {code}")
            new_response = _resolve(self.candidate, new_codes[code], f"candidate response {code}")
            old_content = _mapping(old_response.get("content"), "base response 'content'")
            new_content = _mapping(new_response.get("content"), "candidate response 'content'")
            for media, entry in old_content.items():
                old_media = _mapping(entry, f"base response {media}")
                new_media = _mapping(new_content.get(media), f"candidate response {media}")
                self.schema(
                    [old_media.get("schema", _MISSING)],
                    [new_media.get("schema", _MISSING)],
                    route,
                    "response",
                    f"response {code} {media} $",
                )

    def operations(
        self, document: Mapping, item: object, label: str
    ) -> dict[str, tuple[Mapping, dict]]:
        """Map each method of a path item to its operation and parameters."""
        item = _resolve(document, item, label)
        shared = self.parameters(document, item.get("parameters"), label)
        result: dict[str, tuple[Mapping, dict]] = {}
        for method in HTTP_METHODS:
            if item.get(method) is None:
                continue
            operation = _mapping(item[method], f"{label}: operation {method}")
            own = self.parameters(document, operation.get("parameters"), f"{label} {method}")
            result[method] = (operation, {**shared, **own})
        return result

    def run(self) -> None:
        old_paths = _paths(self.base, "base")
        new_paths = _paths(self.candidate, "candidate")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old = self.operations(self.base, old_paths.get(path), f"base {path}")
            new = self.operations(self.candidate, new_paths.get(path), f"candidate {path}")
            for method in HTTP_METHODS:
                route = (path, method)
                if method in old and method not in new:
                    self.add("endpoint_removed", *route, "endpoint", "endpoint was removed")
                elif method in new and method not in old:
                    self.add("endpoint_added", *route, "endpoint", "endpoint was added")
                elif method in old:
                    old_operation, old_parameters = old[method]
                    new_operation, new_parameters = new[method]
                    self.operation_parameters(old_parameters, new_parameters, route)
                    self.request_body(
                        old_operation.get("requestBody"),
                        new_operation.get("requestBody"),
                        route,
                    )
                    self.responses(
                        old_operation.get("responses"), new_operation.get("responses"), route
                    )


def _status_codes(responses: object, label: str) -> dict[str, object]:
    return {
        str(code): response
        for code, response in _mapping(responses, label).items()
        if not str(code).startswith("x-")
    }


def _paths(document: Mapping, label: str) -> dict[str, object]:
    paths = _mapping(document.get("paths"), f"{label}: 'paths'")
    return {
        str(path): item for path, item in paths.items() if not str(path).startswith("x-")
    }


def _check_document(document: object, label: str) -> None:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    if "swagger" in document or not str(document.get("openapi", "3.")).startswith("3."):
        raise ValueError(f"{label} must be an OpenAPI 3.x document")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document declares a version other than 3.x, a
            compared part of it is malformed, or a ``$ref`` is not local,
            circular or cannot be resolved.
    """
    _check_document(base, "base")
    _check_document(candidate, "candidate")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda change: (
                change.path,
                _METHOD_ORDER[change.method],
                change.location,
                change.kind,
                change.message,
            ),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
