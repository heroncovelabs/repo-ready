"""Compare a subset of two OpenAPI 3.x documents and classify the API changes.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (as dicts) and returns an :class:`OpenApiDiff` holding sorted
:class:`ApiChange` records and the ``has_breaking_changes`` gate verdict.

Breaking kinds:

``endpoint_removed``
    An operation (path and HTTP method) is gone.
``required_parameter_added``
    A parameter is newly required (new, or optional before).
``required_request_body_added``
    The request body is newly required.
``required_request_field_added``
    A request schema field is newly required (new, or optional before).
``enum_narrowed``
    An enum lost values, or a parameter or request value gained an enum.
``response_status_removed``
    A response status code is gone.
``response_property_removed``
    A response schema property is gone.

Non-breaking kinds: ``endpoint_added``, ``optional_parameter_added``,
``optional_request_body_added``, ``optional_request_field_added``,
``response_status_added`` and ``response_property_added``.

Schemas are compared through ``properties``, ``required``, ``items``,
object-valued ``additionalProperties``, ``allOf`` and local ``$ref``.  Nested
fields are named like ``user.tags[].name``; ``{*}`` stands for an
``additionalProperties`` value.  ``oneOf``, ``anyOf``, type changes and other
keywords are outside the subset.  Request bodies and responses are matched by
exact media type and paths by exact key.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of a path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "required_parameter_added",
        "required_request_body_added",
        "required_request_field_added",
        "enum_narrowed",
        "response_status_removed",
        "response_property_removed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One change between two OpenAPI documents.

    ``location`` is empty for endpoint changes, a parameter's ``in`` value,
    ``request:<media type>``, ``requestBody``, ``response:<status>`` or
    ``response:<status>:<media type>``.  ``name`` is the parameter or field
    name, empty when the change concerns the location itself.
    """

    path: str
    method: str
    location: str
    name: str
    kind: str
    severity: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _object(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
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
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    node = _object(node, label)
    while "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = _object(target, f"{label}: $ref {ref!r}")
    return node


def _value_key(value: object) -> str:
    """A comparable form of a JSON value that keeps ``1`` and ``true`` apart."""
    return json.dumps(value, sort_keys=True, default=repr)


@dataclass
class _Schema:
    """The compared parts of a schema, with ``allOf`` merged in."""

    properties: dict[str, list]
    required: set[str]
    items: list
    extra: list
    enum: set[str] | None
    closed: bool  # ``additionalProperties`` is ``false``


def _flatten(document: Mapping, node: object, label: str) -> _Schema:
    result = _Schema({}, set(), [], [], None, False)
    pending = [node]
    seen: set[int] = set()
    while pending:
        schema = _resolve(document, pending.pop(), label)
        if id(schema) in seen:
            continue
        seen.add(id(schema))
        pending.extend(_array(schema.get("allOf"), f"{label}: 'allOf'"))
        for name, child in _object(schema.get("properties"), f"{label}: 'properties'").items():
            result.properties.setdefault(name, []).append(child)
        result.required.update(_array(schema.get("required"), f"{label}: 'required'"))
        if "items" in schema:
            result.items.append(schema["items"])
        if isinstance(schema.get("additionalProperties"), Mapping):
            result.extra.append(schema["additionalProperties"])
        elif schema.get("additionalProperties") is False:
            result.closed = True
        if "enum" in schema:
            values = {_value_key(v) for v in _array(schema["enum"], f"{label}: 'enum'")}
            result.enum = values if result.enum is None else result.enum & values
    return result


def _combine(nodes: list) -> object:
    """Turn the schemas collected for one field back into a single schema."""
    if len(nodes) <= 1:
        return nodes[0] if nodes else {}
    return {"allOf": nodes}


class _Comparison:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: set[ApiChange] = set()

    def add(self, route: tuple[str, str], kind: str, location: str = "", name: str = "") -> None:
        severity = BREAKING if kind in _BREAKING_KINDS else NON_BREAKING
        self.changes.add(ApiChange(*route, location, name, kind, severity))

    def schema(
        self,
        route: tuple[str, str],
        location: str,
        old_node: object,
        new_node: object,
        name: str = "",
        *,
        request: bool,
        existed: bool = True,
        stack: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas.

        ``existed`` is false when the base accepted no value here at all, so
        that an enum in the candidate cannot narrow anything.
        """
        key = (_value_key(old_node), _value_key(new_node), existed)
        if key in stack:  # recursive schema: this pair is already being compared
            return
        stack = stack | {key}
        label = f"{route[1].upper()} {route[0]} {location}"
        old = _flatten(self.base, old_node, f"base {label}")
        new = _flatten(self.candidate, new_node, f"candidate {label}")

        if new.enum is not None:
            if old.enum is not None:
                narrowed = bool(old.enum - new.enum)
            else:
                narrowed = request and existed
            if narrowed:
                self.add(route, "enum_narrowed", location, name)

        prefix = f"{name}." if name else ""
        if request:
            for field in new.required - old.required:
                self.add(route, "required_request_field_added", location, prefix + field)
            for field in new.properties.keys() - old.properties.keys() - new.required:
                self.add(route, "optional_request_field_added", location, prefix + field)
        else:
            for field in old.properties.keys() - new.properties.keys():
                self.add(route, "response_property_removed", location, prefix + field)
            for field in new.properties.keys() - old.properties.keys():
                self.add(route, "response_property_added", location, prefix + field)

        children = [
            (prefix + field, old.properties[field], new.properties[field])
            for field in old.properties.keys() & new.properties.keys()
        ]
        children.append((f"{name}[]", old.items, new.items))
        children.append((f"{prefix}{{*}}", old.extra, new.extra))
        for child_name, old_children, new_children in children:
            if old_children or new_children:
                self.schema(
                    route,
                    location,
                    _combine(old_children),
                    _combine(new_children),
                    child_name,
                    request=request,
                    # Omitted ``items`` or ``additionalProperties`` accepted
                    # any value, unless additional properties were forbidden.
                    existed=existed
                    and not (old.closed and not old_children and child_name.endswith("{*}")),
                    stack=stack,
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], tuple[str, bool, object]]:
        """Map ``(location, key)`` to ``(name, required, schema)``; operation entries win.

        The key is the name, lower-cased for headers (case-insensitive in HTTP).
        """
        result: dict[tuple[str, str], tuple[str, bool, object]] = {}
        for owner in (item, operation):
            for entry in _array(owner.get("parameters"), f"{label}: 'parameters'"):
                parameter = _resolve(document, entry, f"{label}: parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                schema = parameter.get("schema")
                if schema is None:
                    for media in _object(parameter.get("content"), f"{label}: 'content'").values():
                        schema = _object(media, f"{label}: media type").get("schema")
                required = location == "path" or parameter.get("required") is True
                key = name.lower() if location == "header" else name
                result[(location, key)] = (name, required, schema)
        return result

    def request_body(self, route: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        label = f"{route[1].upper()} {route[0]} requestBody"
        if new_op.get("requestBody") is None:
            return
        new = _resolve(self.candidate, new_op["requestBody"], f"candidate {label}")
        had_body = old_op.get("requestBody") is not None
        old = _resolve(self.base, old_op.get("requestBody"), f"base {label}")
        required = new.get("required") is True
        if required and old.get("required") is not True:
            self.add(route, "required_request_body_added", "requestBody")
        elif not had_body:
            self.add(route, "optional_request_body_added", "requestBody")
        if not had_body and not required:
            return
        old_content = _object(old.get("content"), f"base {label} content")
        new_content = _object(new.get("content"), f"candidate {label} content")
        for media_type, media in new_content.items():
            if had_body and media_type not in old_content:
                continue
            old_media = _object(old_content.get(media_type), f"base {label} {media_type}")
            new_media = _object(media, f"candidate {label} {media_type}")
            self.schema(
                route,
                f"request:{media_type}",
                old_media.get("schema"),
                new_media.get("schema"),
                request=True,
                existed=had_body,
            )

    def responses(self, route: tuple[str, str], old_op: Mapping, new_op: Mapping) -> None:
        label = f"{route[1].upper()} {route[0]} responses"
        old_all, new_all = (
            {
                str(status): response
                for status, response in _object(op.get("responses"), label).items()
                if not str(status).startswith("x-")
            }
            for op in (old_op, new_op)
        )
        for status in new_all.keys() - old_all.keys():
            self.add(route, "response_status_added", f"response:{status}")
        for status, old_node in old_all.items():
            if status not in new_all:
                self.add(route, "response_status_removed", f"response:{status}")
                continue
            old = _resolve(self.base, old_node, f"base {label} {status}")
            new = _resolve(self.candidate, new_all[status], f"candidate {label} {status}")
            old_content = _object(old.get("content"), f"base {label} content")
            new_content = _object(new.get("content"), f"candidate {label} content")
            for media_type, media in old_content.items():
                old_media = _object(media, f"base {label} {media_type}")
                new_media = _object(new_content.get(media_type), f"candidate {label} {media_type}")
                self.schema(
                    route,
                    f"response:{status}:{media_type}",
                    old_media.get("schema"),
                    new_media.get("schema"),
                    request=False,
                )

    def operation(
        self,
        route: tuple[str, str],
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        label = f"{route[1].upper()} {route[0]}"
        old = self.parameters(self.base, old_item, old_op, f"base {label}")
        new = self.parameters(self.candidate, new_item, new_op, f"candidate {label}")
        for (location, key), (name, required, schema) in new.items():
            previous = old.get((location, key))
            if required and (previous is None or not previous[1]):
                self.add(route, "required_parameter_added", location, name)
            elif previous is None:
                self.add(route, "optional_parameter_added", location, name)
            if previous is not None:
                self.schema(route, location, previous[2], schema, name, request=True)
        self.request_body(route, old_op, new_op)
        self.responses(route, old_op, new_op)


def _operations(document: Mapping, label: str) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
    """Map each ``(path, method)`` to its path item and operation."""
    result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
    for path, node in _object(document.get("paths"), f"{label}: 'paths'").items():
        if str(path).startswith("x-"):
            continue
        item = _resolve(document, node, f"{label}: path {path}")
        for method in HTTP_METHODS:
            if method in item:
                operation = _object(item[method], f"{label}: {method.upper()} {path}")
                result[(path, method)] = (item, operation)
    return result


def _sort_key(change: ApiChange) -> tuple:
    method = HTTP_METHODS.index(change.method)
    return (change.path, method, change.location, change.name, change.kind)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location, name and kind, with the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    old = _operations(base, "base")
    new = _operations(candidate, "candidate")
    comparison = _Comparison(base, candidate)
    for route in new.keys() - old.keys():
        comparison.add(route, "endpoint_added")
    for route, (old_item, old_op) in old.items():
        if route not in new:
            comparison.add(route, "endpoint_removed")
            continue
        comparison.operation(route, old_item, old_op, *new[route])
    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.severity == BREAKING for change in changes))
