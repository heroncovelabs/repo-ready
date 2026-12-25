"""Compare a subset of two OpenAPI 3.x documents and classify the API changes.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as mappings and returns an :class:`OpenApiDiff` holding
sorted :class:`ChangeRecord` entries and the ``has_breaking_changes`` verdict.

Breaking kinds:

``endpoint_removed``
    An operation (path and HTTP method) that the candidate no longer declares.
``required_parameter_added``
    A new required parameter, or an optional one that became required.
``request_body_required``
    A request body that is required now and was absent or optional before.
``request_field_required``
    A new required request field, or an existing one that became required.
``enum_narrowed``
    An ``enum`` that lost values, or was introduced on an unrestricted schema,
    in a parameter, request or response.
``response_property_removed``
    A property that a response schema no longer declares.
``response_status_removed``
    A response status code that is no longer declared.
``media_type_removed``
    A request or response media type that is no longer offered.

Non-breaking kinds: ``endpoint_added``, ``parameter_added``,
``parameter_removed``, ``request_body_added``, ``request_body_removed``,
``request_field_added``, ``request_field_removed``, ``enum_widened``,
``response_property_added``, ``response_status_added`` and
``media_type_added``.

Schemas are compared recursively through ``properties``, ``items``,
``additionalProperties`` and ``allOf``, following local ``$ref`` pointers.
Schema keywords next to a ``$ref`` apply together with its target, except in
OpenAPI 3.0 documents, which ignore them.  In requests, ``readOnly``
properties are never required and their contents are not compared.
Specification extensions (``x-*``) in ``paths`` and ``responses`` are skipped.
Type changes, ``oneOf`` and ``anyOf`` are outside the compared subset.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in sort order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``location`` names the changed element inside the operation, for example
    ``parameter[query:limit]`` or ``response[200][application/json].items[].id``.
    It is empty for changes to the endpoint itself.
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
    """Sorted changes and the gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating ``None`` as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, label: str) -> list:
    """Return ``node`` as a list, treating ``None`` as empty."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array, got {type(node).__name__}")
    return node


def _without_extensions(node: Mapping) -> dict[str, object]:
    """Drop ``x-*`` keys and convert the rest to text (YAML may yield integers)."""
    return {str(k): v for k, v in node.items() if not str(k).startswith("x-")}


def _target(document: Mapping, ref: str, label: str) -> object:
    """Return the object that the local pointer ``ref`` names."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{label}: unresolved $ref {ref!r}")
        node = node[token]
    return node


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
        node = _target(document, ref, label)
    return _mapping(node, label)


def _enum_key(value: object) -> str:
    """Canonical JSON for an enum value, so ``true`` and ``1`` stay distinct."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value, sort_keys=True)


#: Schema keywords whose presence makes a schema object part of what is compared.
_COMPARED_KEYWORDS = frozenset(
    {"properties", "required", "enum", "items", "additionalProperties"}
)


@dataclass(frozen=True)
class _Schema:
    """The combined view of a schema and everything it includes via ``allOf``."""

    identity: frozenset[int]
    properties: dict[str, list[object]]
    required: set[str]
    enum: set[str] | None
    items: list[object]
    additional: list[object]
    read_only: bool


def _flatten(document: Mapping, schemas: list[object], label: str) -> _Schema:
    pending = list(schemas)
    seen: set[int] = set()
    identity: set[int] = set()
    properties: dict[str, list[object]] = {}
    required: set[str] = set()
    enum: set[str] | None = None
    items: list[object] = []
    additional: list[object] = []
    read_only = False
    ignores_siblings = str(document.get("openapi", "")).startswith("3.0")
    while pending:
        raw = pending.pop(0)
        if isinstance(raw, bool):  # OpenAPI 3.1 boolean schema: nothing to compare.
            continue
        schema = _mapping(raw, label)
        if id(schema) in seen:
            continue
        seen.add(id(schema))
        if "$ref" in schema:
            _resolve(document, schema, label)  # Reject bad or circular chains.
            pending.append(_target(document, schema["$ref"], label))
            if ignores_siblings:
                continue
        # Bare ``$ref`` and ``allOf`` wrappers are left out of the identity, so
        # that a recursive schema is recognised however it is referenced.
        if not _COMPARED_KEYWORDS.isdisjoint(schema):
            identity.add(id(schema))
        read_only = read_only or schema.get("readOnly") is True
        pending.extend(_array(schema.get("allOf"), f"{label}: 'allOf'"))
        for name, child in _mapping(schema.get("properties"), f"{label}: 'properties'").items():
            properties.setdefault(name, []).append(child)
        required.update(_array(schema.get("required"), f"{label}: 'required'"))
        if "enum" in schema:
            values = {_enum_key(v) for v in _array(schema["enum"], f"{label}: 'enum'")}
            enum = values if enum is None else enum & values
        if "items" in schema:
            items.append(schema["items"])
        if isinstance(schema.get("additionalProperties"), Mapping):
            additional.append(schema["additionalProperties"])
    return _Schema(frozenset(identity), properties, required, enum, items, additional, read_only)


def _client_required(document: Mapping, schema: _Schema, label: str) -> set[str]:
    """Required names that a request must send: ``readOnly`` ones are exempt."""
    return {
        name
        for name in schema.required
        if not _flatten(document, schema.properties.get(name, []), label).read_only
    }


class _Comparator:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, breaking: bool, detail: str) -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject = f"{subject} {location}"
        self.changes.append(
            ChangeRecord(
                self.path, self.method, location, kind, breaking, f"{subject}: {detail}"
            )
        )

    def operations(self, document: Mapping, label: str) -> dict[tuple[str, str], tuple]:
        """Map ``(path, method)`` to ``(path item, operation)``."""
        result: dict[tuple[str, str], tuple] = {}
        paths = _without_extensions(_mapping(document.get("paths"), f"{label}: 'paths'"))
        for path, raw_item in paths.items():
            item = _resolve(document, raw_item, f"{label} {path}")
            for method in HTTP_METHODS:
                if item.get(method) is not None:
                    operation = _mapping(item[method], f"{label} {method} {path}")
                    result[(path, method)] = (item, operation)
        return result

    def run(self) -> None:
        old = self.operations(self.base, "base")
        new = self.operations(self.candidate, "candidate")
        order = lambda key: (key[0], HTTP_METHODS.index(key[1]))  # noqa: E731
        for key in sorted(old.keys() | new.keys(), key=order):
            self.path, self.method = key
            if key not in new:
                self.add("endpoint_removed", "", True, "endpoint was removed")
            elif key not in old:
                self.add("endpoint_added", "", False, "endpoint was added")
            else:
                self.parameters(old[key], new[key])
                self.request_body(old[key][1], new[key][1])
                self.responses(old[key][1], new[key][1])

    def effective_parameters(
        self, document: Mapping, entry: tuple, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's own."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in entry:
            for raw in _array(owner.get("parameters"), f"{label}: 'parameters'"):
                parameter = _resolve(document, raw, label)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def parameters(self, old_entry: tuple, new_entry: tuple) -> None:
        old = self.effective_parameters(self.base, old_entry, f"base {self.path}")
        new = self.effective_parameters(self.candidate, new_entry, f"candidate {self.path}")
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter[{key[0]}:{key[1]}]"
            if key not in new:
                self.add("parameter_removed", location, False, "parameter was removed")
                continue
            required = key[0] == "path" or new[key].get("required") is True
            was_required = key in old and (
                key[0] == "path" or old[key].get("required") is True
            )
            if required and not was_required:
                self.add("required_parameter_added", location, True, "parameter is now required")
            elif key not in old:
                self.add("parameter_added", location, False, "optional parameter was added")
            if key in old:
                self.schema(
                    [old[key].get("schema", {})],
                    [new[key].get("schema", {})],
                    location,
                    False,
                    frozenset(),
                )

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        label = f"{self.method} {self.path}: requestBody"
        old = _resolve(self.base, old_operation.get("requestBody"), f"base {label}")
        new = _resolve(self.candidate, new_operation.get("requestBody"), f"candidate {label}")
        became_required = new.get("required") is True and old.get("required") is not True
        if became_required:
            self.add("request_body_required", "request", True, "request body is now required")
        if not old:
            if new and not became_required:
                self.add("request_body_added", "request", False, "optional request body was added")
        elif not new:
            self.add("request_body_removed", "request", False, "request body was removed")
        else:
            self.content(old, new, "request", False)

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        label = f"{self.method} {self.path}: responses"
        old = _without_extensions(_mapping(old_operation.get("responses"), label))
        new = _without_extensions(_mapping(new_operation.get("responses"), label))
        for status in sorted(old.keys() | new.keys()):
            location = f"response[{status}]"
            if status not in new:
                self.add("response_status_removed", location, True, "status code was removed")
            elif status not in old:
                self.add("response_status_added", location, False, "status code was added")
            else:
                self.content(
                    _resolve(self.base, old[status], f"base {label}"),
                    _resolve(self.candidate, new[status], f"candidate {label}"),
                    location,
                    True,
                )

    def content(self, old_owner: Mapping, new_owner: Mapping, prefix: str, response: bool) -> None:
        label = f"{self.method} {self.path}: {prefix} content"
        old = _mapping(old_owner.get("content"), f"base {label}")
        new = _mapping(new_owner.get("content"), f"candidate {label}")
        for media in sorted(old.keys() | new.keys()):
            location = f"{prefix}[{media}]"
            if media not in new:
                self.add("media_type_removed", location, True, "media type was removed")
            elif media not in old:
                self.add("media_type_added", location, False, "media type was added")
            else:
                self.schema(
                    [_mapping(old[media], f"base {label}").get("schema", {})],
                    [_mapping(new[media], f"candidate {label}").get("schema", {})],
                    location,
                    response,
                    frozenset(),
                )

    def schema(
        self,
        old_schemas: list[object],
        new_schemas: list[object],
        location: str,
        response: bool,
        active: frozenset,
    ) -> None:
        """Compare two schemas; ``active`` holds the ancestors, to stop recursion."""
        label = f"{self.method} {self.path} {location}"
        old = _flatten(self.base, old_schemas, f"base {label}")
        new = _flatten(self.candidate, new_schemas, f"candidate {label}")
        key = (old.identity, new.identity)
        if key in active:
            return
        active = active | {key}
        self.enum(old.enum, new.enum, location)
        new_required: set[str] = set()
        if not response:
            old_required = _client_required(self.base, old, f"base {label}")
            new_required = _client_required(self.candidate, new, f"candidate {label}")
            for name in sorted(new_required - old_required):
                self.add(
                    "request_field_required", f"{location}.{name}", True, "field is now required"
                )
        for name in sorted(old.properties.keys() | new.properties.keys()):
            child = f"{location}.{name}"
            if name not in new.properties:
                if response:
                    self.add("response_property_removed", child, True, "property was removed")
                else:
                    self.add("request_field_removed", child, False, "field was removed")
            elif name not in old.properties:
                if response:
                    self.add("response_property_added", child, False, "property was added")
                elif name not in new_required:  # Required ones are reported above.
                    self.add("request_field_added", child, False, "optional field was added")
            elif response or not _flatten(
                self.candidate, new.properties[name], f"candidate {label}"
            ).read_only:
                self.schema(
                    old.properties[name], new.properties[name], child, response, active
                )
        if old.items or new.items:
            self.schema(old.items, new.items, f"{location}[]", response, active)
        if old.additional or new.additional:
            self.schema(old.additional, new.additional, f"{location}{{*}}", response, active)

    def enum(self, old: set[str] | None, new: set[str] | None, location: str) -> None:
        if old == new:
            return
        if new is None:
            self.add("enum_widened", location, False, "enum restriction was removed")
            return
        if old is None:
            allowed = ", ".join(sorted(new))
            self.add("enum_narrowed", location, True, f"enum restriction added: {allowed}")
            return
        if old - new:
            removed = ", ".join(sorted(old - new))
            self.add("enum_narrowed", location, True, f"enum values removed: {removed}")
        if new - old:
            added = ", ".join(sorted(new - old))
            self.add("enum_widened", location, False, f"enum values added: {added}")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, with ``has_breaking_changes`` set when any of them
        is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.run()
    changes = tuple(
        sorted(
            comparator.changes,
            key=lambda c: (
                c.path,
                HTTP_METHODS.index(c.method),
                c.location,
                c.kind,
                c.message,
            ),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
