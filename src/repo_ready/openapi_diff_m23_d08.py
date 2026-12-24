"""Compare a subset of two OpenAPI 3.x documents for API compatibility.

Pure standard library.  :func:`compare_openapi_specs` compares a ``base`` and a
``candidate`` document and returns every detected change, breaking or not.

Breaking changes:

* a removed endpoint (path and HTTP method), response status code, media
  type or response property;
* a new required parameter, request body or request field, or an optional one
  that became required;
* a narrowed ``enum`` (including one added where there was none) or a changed
  ``type``.

Non-breaking changes: added endpoints, status codes, media types, response
properties and optional parameters, bodies and request fields; requirements
relaxed to optional; widened enums; and removed parameters, request bodies and
request fields.

Schemas are compared through ``properties``, ``required``, ``items``,
``allOf``, ``enum``, ``type`` and local ``$ref`` pointers.  ``oneOf``,
``anyOf``, ``additionalProperties`` and changes to which response properties
are required are not compared.  ``readOnly`` properties are ignored in requests
and ``writeOnly`` ones in responses.  A newly added or removed element is
reported once; its contents are not reported separately.  Paths are matched by
their exact key.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffResult",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` names the changed
    element, for example ``response.200.application/json.items[].id``, and is
    empty for a whole endpoint.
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
class OpenApiDiffResult:
    """The sorted changes and the gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, label: str) -> Mapping:
    """Return ``node`` as a mapping, treating an absent value as empty."""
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
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = _lookup(document, ref, label)
    return _mapping(node, label)


def _lookup(document: Mapping, ref: str, label: str) -> object:
    """Return what the local pointer ``ref`` names, without following it further."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{label}: unresolved $ref {ref!r}")
        node = node[token]
    return node


def _keyed(node: object, label: str) -> dict[str, object]:
    """Map the string form of each non-extension key of ``node`` to its value."""
    return {
        str(key): value
        for key, value in _mapping(node, label).items()
        if not str(key).startswith("x-")
    }


def _parts(document: Mapping, schemas: list, label: str) -> list[Mapping]:
    """Flatten ``schemas``, their ``$ref`` targets and ``allOf`` members.

    Keywords next to ``$ref`` apply alongside the target, except in OpenAPI 3.0
    documents, which ignore them.
    """
    siblings_apply = not str(document.get("openapi", "")).startswith("3.0")
    pending = list(schemas)
    parts: list[Mapping] = []
    seen: set[int] = set()
    while pending:
        schema = pending.pop(0)
        if isinstance(schema, bool):  # OpenAPI 3.1 boolean schema
            continue
        # Following the whole chain first rejects bad and circular references.
        target = _resolve(document, schema, f"{label} schema")
        part = _mapping(schema, f"{label} schema") if siblings_apply else target
        if id(part) not in seen:
            seen.add(id(part))
            parts.append(part)
            pending.extend(_array(part.get("allOf"), f"{label} 'allOf'"))
            if "$ref" in part:
                pending.append(_lookup(document, part["$ref"], f"{label} schema"))
    return parts


def _enum(parts: list[Mapping], label: str) -> set[str] | None:
    """Return the allowed values as JSON text, or ``None`` when unrestricted."""
    allowed: set[str] | None = None
    for part in parts:
        if "enum" in part:
            values = {
                json.dumps(value, sort_keys=True, default=repr)
                for value in _array(part["enum"], f"{label} 'enum'")
            }
            allowed = values if allowed is None else allowed & values
    return allowed


def _types(parts: list[Mapping]) -> set[str]:
    types: set[str] = set()
    for part in parts:
        declared = part.get("type")
        if isinstance(declared, list):
            types.update(str(item) for item in declared)
        elif declared is not None:
            types.add(str(declared))
    return types


def _fields(
    document: Mapping, parts: list[Mapping], request: bool, label: str
) -> tuple[dict[str, list], set[str]]:
    """Return the property schemas and required names that apply one direction."""
    properties: dict[str, list] = {}
    required: set[str] = set()
    for part in parts:
        for name, schema in _mapping(part.get("properties"), f"{label} 'properties'").items():
            properties.setdefault(str(name), []).append(schema)
        required.update(str(name) for name in _array(part.get("required"), f"{label} 'required'"))
    hidden_flag = "readOnly" if request else "writeOnly"
    for name in list(properties):
        if any(p.get(hidden_flag) is True for p in _parts(document, properties[name], label)):
            del properties[name]
            required.discard(name)
    return properties, required


class _Comparison:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, breaking: bool) -> None:
        route = f"{self.method.upper()} {self.path}"
        subject = f"{route} {location}" if location else route
        self.changes.append(
            ChangeRecord(
                self.path, self.method, location, kind, breaking,
                f"{subject}: {kind.replace('_', ' ')}",
            )
        )

    def schema(
        self,
        old: list,
        new: list,
        location: str,
        request: bool,
        stack: frozenset = frozenset(),
    ) -> None:
        """Compare the schemas at ``location``; ``stack`` stops recursive refs."""
        old_parts = _parts(self.base, old, f"base {location}")
        new_parts = _parts(self.candidate, new, f"candidate {location}")
        key = (frozenset(map(id, old_parts)), frozenset(map(id, new_parts)))
        if key in stack:
            return
        stack = stack | {key}

        old_types, new_types = _types(old_parts), _types(new_parts)
        if old_types and new_types and old_types != new_types:
            self.add("type_changed", location, True)

        old_enum = _enum(old_parts, f"base {location}")
        new_enum = _enum(new_parts, f"candidate {location}")
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            self.add("enum_narrowed", location, True)
        if old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add("enum_widened", location, False)

        old_fields, old_required = _fields(self.base, old_parts, request, f"base {location}")
        new_fields, new_required = _fields(
            self.candidate, new_parts, request, f"candidate {location}"
        )
        side = "request" if request else "response"
        if request:
            for name in sorted(new_required - old_required):
                self.add("request_field_required", f"{location}.{name}", True)
            for name in sorted(old_required - new_required):
                if name in new_fields:
                    self.add("request_field_optional", f"{location}.{name}", False)
        for name in sorted(new_fields.keys() - old_fields.keys()):
            # A new required request field is already reported as breaking.
            if not (request and name in new_required):
                self.add(f"{side}_field_added", f"{location}.{name}", False)
        for name in sorted(old_fields.keys() - new_fields.keys()):
            self.add(f"{side}_field_removed", f"{location}.{name}", not request)
        for name in sorted(old_fields.keys() & new_fields.keys()):
            self.schema(
                old_fields[name], new_fields[name], f"{location}.{name}", request, stack
            )

        old_items = [part["items"] for part in old_parts if "items" in part]
        new_items = [part["items"] for part in new_parts if "items" in part]
        # A side without ``items`` is unconstrained, so it compares as empty.
        if old_items or new_items:
            self.schema(old_items, new_items, f"{location}[]", request, stack)

    def content(self, old: Mapping, new: Mapping, location: str, request: bool) -> None:
        side = "request" if request else "response"
        old_content = _keyed(old.get("content"), f"base {location} 'content'")
        new_content = _keyed(new.get("content"), f"candidate {location} 'content'")
        for media in sorted(old_content.keys() | new_content.keys()):
            where = f"{location}.{media}"
            if media not in new_content:
                self.add(f"{side}_media_type_removed", where, True)
            elif media not in old_content:
                self.add(f"{side}_media_type_added", where, False)
            else:
                old_media = _mapping(old_content[media], f"base {where}")
                new_media = _mapping(new_content[media], f"candidate {where}")
                self.schema(
                    [old_media.get("schema", {})], [new_media.get("schema", {})],
                    where, request,
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter of an operation.

        Header names are case-insensitive, so they are keyed in lower case.
        """
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            for entry in _array(owner.get("parameters"), f"{label} 'parameters'"):
                parameter = _resolve(document, entry, f"{label} parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(place, name.lower() if place == "header" else name)] = parameter
        return result

    def compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            place = key[0]
            # Report the name as declared, preferring the candidate's spelling.
            location = f"parameter.{place}.{new.get(key, old.get(key))['name']}"
            if key not in new:
                self.add("parameter_removed", location, False)
                continue
            required = place == "path" or new[key].get("required") is True
            if key not in old:
                kind = "required" if required else "optional"
                self.add(f"{kind}_parameter_added", location, required)
                continue
            was_required = place == "path" or old[key].get("required") is True
            if required and not was_required:
                self.add("parameter_became_required", location, True)
            elif was_required and not required:
                self.add("parameter_became_optional", location, False)
            self.schema(
                [old[key].get("schema", {})], [new[key].get("schema", {})], location, True
            )

    def request_body(self, old: Mapping, new: Mapping) -> None:
        old_node, new_node = old.get("requestBody"), new.get("requestBody")
        if old_node is None and new_node is None:
            return
        old_body = _resolve(self.base, old_node, "base requestBody")
        new_body = _resolve(self.candidate, new_node, "candidate requestBody")
        required = new_body.get("required") is True
        if old_node is None:
            kind = "required" if required else "optional"
            self.add(f"{kind}_request_body_added", "request", required)
        elif new_node is None:
            self.add("request_body_removed", "request", False)
        else:
            was_required = old_body.get("required") is True
            if required and not was_required:
                self.add("request_body_became_required", "request", True)
            elif was_required and not required:
                self.add("request_body_became_optional", "request", False)
            self.content(old_body, new_body, "request", True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        old_responses = _keyed(old.get("responses"), "base 'responses'")
        new_responses = _keyed(new.get("responses"), "candidate 'responses'")
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"response.{status}"
            if status not in new_responses:
                self.add("response_status_removed", location, True)
            elif status not in old_responses:
                self.add("response_status_added", location, False)
            else:
                self.content(
                    _resolve(self.base, old_responses[status], f"base {location}"),
                    _resolve(self.candidate, new_responses[status], f"candidate {location}"),
                    location,
                    False,
                )

    def run(self) -> None:
        old_paths = _keyed(self.base.get("paths"), "base 'paths'")
        new_paths = _keyed(self.candidate.get("paths"), "candidate 'paths'")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = _resolve(self.base, old_paths.get(path), f"base {path}")
            new_item = _resolve(self.candidate, new_paths.get(path), f"candidate {path}")
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                old = old_item.get(method)
                new = new_item.get(method)
                if old is None and new is None:
                    continue
                old_operation = _mapping(old, f"base {method} {path}")
                new_operation = _mapping(new, f"candidate {method} {path}")
                if new is None:
                    self.add("endpoint_removed", "", True)
                elif old is None:
                    self.add("endpoint_added", "", False)
                else:
                    self.compare_parameters(
                        self.parameters(self.base, old_item, old_operation, f"base {path}"),
                        self.parameters(
                            self.candidate, new_item, new_operation, f"candidate {path}"
                        ),
                    )
                    self.request_body(old_operation, new_operation)
                    self.responses(old_operation, new_operation)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        HTTP_METHODS.index(change.method),
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffResult:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted changes and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is circular, not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(sorted(comparison.changes, key=_sort_key))
    return OpenApiDiffResult(changes, any(change.breaking for change in changes))
