"""Classify the changes between two OpenAPI 3.x documents as breaking or not.

Pure standard library.  :func:`compare_openapi` compares a ``base`` and a
``candidate`` document, each a mapping, and returns the change records plus a
``has_breaking_changes`` verdict.

Breaking kinds:

``endpoint_removed``
    An operation (path and HTTP method) is gone.
``required_parameter_added`` / ``parameter_became_required``
    A new required parameter, or an optional one that became required.
``required_request_body_added`` / ``request_body_became_required``
    The same for the request body as a whole.
``required_request_field_added`` / ``request_field_became_required``
    The same for a field of a request schema.
``enum_narrowed``
    An enum lost values, or one was introduced where there was none.
``type_changed``
    Both schemas declare a ``type`` and the declarations differ.
``response_removed``
    A response status code is gone.
``response_property_removed``
    A property of a response schema is gone.
``media_type_removed``
    A request or response no longer offers a media type.

Non-breaking kinds: ``endpoint_added``, ``optional_parameter_added``,
``parameter_removed``, ``optional_request_body_added``,
``request_body_removed``, ``optional_request_field_added``,
``request_field_removed``, ``enum_widened``, ``response_added``,
``response_property_added`` and ``media_type_added``.

Supported subset: path-level and operation parameters, ``requestBody``,
``responses``, and in schemas ``type``, ``enum``, ``properties``,
``required``, ``items``, ``additionalProperties`` and ``allOf``.  Local
``$ref`` pointers are resolved and recursive schemas are followed once.  Other
keywords (including ``oneOf`` and ``anyOf``) are not compared.  Paths are
matched by their exact key and header parameter names ignoring case.

Keywords beside a schema's ``$ref`` apply together with the referenced schema,
except in documents declaring OpenAPI 3.0, which ignores them.  A ``readOnly``
property is not sent in requests: its ``required`` entry is disregarded there,
and its schema is not compared for requests.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One change to an operation.

    ``location`` is empty for a whole endpoint.  Otherwise it names the changed
    element, for example ``parameter.query.limit``,
    ``request[application/json].user.tags[]`` or
    ``response.200[application/json].id``.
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
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]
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
        raise ValueError(f"{label} must be an object")
    return node


def _array(node: object, label: str) -> list:
    """Return ``node`` as a list, treating ``None`` as empty."""
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{label} must be an array")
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
        node = _pointer(document, ref, label)
    return _mapping(node, label)


def _pointer(document: Mapping, ref: str, label: str) -> object:
    """Return the object that the local pointer ``ref`` names."""
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"{label}: unresolved $ref {ref!r}")
        node = node[token]
    return node


@dataclass
class _Schema:
    """The constraints of one schema position, with ``allOf`` merged."""

    ids: frozenset[int]
    types: frozenset[str]
    enum: dict[str, object] | None
    properties: dict[str, list[object]]
    required: set[str]
    items: list[object]
    extra: list[object]
    read_only: bool = False


def _schema(document: Mapping, nodes: list[object]) -> _Schema:
    """Merge the schemas in ``nodes``, all of which apply to the same value."""
    result = _Schema(frozenset(), frozenset(), None, {}, set(), [], [])
    ref_siblings = not str(document.get("openapi", "")).startswith("3.0")
    pending = list(nodes)
    seen: set[int] = set()
    while pending:
        raw = pending.pop(0)
        # Resolving the whole chain also rejects circular and broken pointers.
        node = _resolve(document, raw, "schema")
        if ref_siblings and isinstance(raw, Mapping) and "$ref" in raw:
            node = raw
            pending.append(_pointer(document, raw["$ref"], "schema"))
        if id(node) in seen:
            continue
        seen.add(id(node))
        pending.extend(_array(node.get("allOf"), "schema 'allOf'"))
        declared = node.get("type")
        if declared is not None:
            result.types |= frozenset(
                [declared] if isinstance(declared, str) else _array(declared, "schema 'type'")
            )
        if "enum" in node:
            values = {
                json.dumps(value, sort_keys=True, default=repr): value
                for value in _array(node["enum"], "schema 'enum'")
            }
            if result.enum is not None:
                values = {key: values[key] for key in values.keys() & result.enum.keys()}
            result.enum = values
        for name, child in _mapping(node.get("properties"), "schema 'properties'").items():
            result.properties.setdefault(name, []).append(child)
        result.required.update(_array(node.get("required"), "schema 'required'"))
        result.read_only = result.read_only or node.get("readOnly") is True
        if "items" in node:
            result.items.append(node["items"])
        if isinstance(node.get("additionalProperties"), Mapping):
            result.extra.append(node["additionalProperties"])
    result.ids = frozenset(seen)
    return result


class _Comparison:
    """Collects the changes found between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, detail: str = "") -> None:
        subject = f"{self.method.upper()} {self.path} {location}".rstrip()
        message = f"{subject}: {kind.replace('_', ' ')}{detail}"
        self.changes.append(
            Change(self.path, self.method, location, kind, breaking, message)
        )

    def schemas(
        self,
        old_nodes: list[object],
        new_nodes: list[object],
        location: str,
        request: bool,
        stack: frozenset = frozenset(),
    ) -> None:
        """Compare two schema positions and everything nested below them."""
        old = _schema(self.base, old_nodes)
        new = _schema(self.candidate, new_nodes)
        key = (old.ids, new.ids)
        if key in stack:
            return
        stack = stack | {key}

        if old.types and new.types and old.types != new.types:
            detail = f" from {sorted(old.types)} to {sorted(new.types)}"
            self.add(location, "type_changed", True, detail)
        self.enums(old.enum, new.enum, location)

        old_required, new_required = old.required, new.required
        hidden: set[str] = set()
        if request:
            hidden = {
                name
                for name, nodes in new.properties.items()
                if _schema(self.candidate, nodes).read_only
            }
            new_required = new_required - hidden
            old_required = old_required - {
                name
                for name, nodes in old.properties.items()
                if _schema(self.base, nodes).read_only
            }

        for name in sorted(old.properties.keys() | new.properties.keys() | new_required):
            child = f"{location}.{name}"
            became_required = request and name in new_required and name not in old_required
            if name not in new.properties:
                if became_required:
                    kind = (
                        "request_field_became_required"
                        if name in old.properties
                        else "required_request_field_added"
                    )
                    self.add(child, kind, True)
                elif name in old.properties:
                    if request:
                        self.add(child, "request_field_removed", False)
                    else:
                        self.add(child, "response_property_removed", True)
                continue
            if name not in old.properties:
                if not request:
                    self.add(child, "response_property_added", False)
                elif became_required:
                    self.add(child, "required_request_field_added", True)
                else:
                    self.add(child, "optional_request_field_added", False)
                continue
            if became_required:
                self.add(child, "request_field_became_required", True)
            if name in hidden:
                continue
            self.schemas(old.properties[name], new.properties[name], child, request, stack)

        for suffix, old_children, new_children in (
            ("[]", old.items, new.items),
            ("{}", old.extra, new.extra),
        ):
            if old_children or new_children:
                self.schemas(old_children, new_children, location + suffix, request, stack)

    def enums(
        self, old: dict[str, object] | None, new: dict[str, object] | None, location: str
    ) -> None:
        if new is None:
            if old is not None:
                self.add(location, "enum_widened", False)
            return
        if old is None:
            self.add(location, "enum_narrowed", True, f" to [{', '.join(sorted(new))}]")
            return
        removed = sorted(old.keys() - new.keys())
        if removed:
            self.add(location, "enum_narrowed", True, f", removed [{', '.join(removed)}]")
        added = sorted(new.keys() - old.keys())
        if added:
            self.add(location, "enum_widened", False, f", added [{', '.join(added)}]")

    def content(self, old: Mapping, new: Mapping, location: str, request: bool) -> None:
        """Compare the ``content`` maps of two request bodies or responses."""
        old_content = _mapping(old.get("content"), f"{location} 'content'")
        new_content = _mapping(new.get("content"), f"{location} 'content'")
        for media in sorted(old_content.keys() | new_content.keys()):
            where = f"{location}[{media}]"
            if media not in new_content:
                self.add(where, "media_type_removed", True)
            elif media not in old_content:
                self.add(where, "media_type_added", False)
            else:
                old_media = _mapping(old_content[media], where)
                new_media = _mapping(new_content[media], where)
                self.schemas(
                    [old_media.get("schema", {})],
                    [new_media.get("schema", {})],
                    where,
                    request,
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation.

        Header names are lower-cased in the key.
        """
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in _array(declared, f"{self.path}: 'parameters'"):
                parameter = _resolve(document, entry, f"{self.path}: parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{self.path}: parameter needs string 'name' and 'in'")
                key = name.lower() if location == "header" else name
                result[(location, key)] = parameter
        return result

    def compare_parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            where = f"parameter.{key[0]}.{new.get(key, old.get(key))['name']}"
            if key not in new:
                self.add(where, "parameter_removed", False)
                continue
            required = key[0] == "path" or new[key].get("required") is True
            if key not in old:
                if required:
                    self.add(where, "required_parameter_added", True)
                else:
                    self.add(where, "optional_parameter_added", False)
                continue
            if required and key[0] != "path" and old[key].get("required") is not True:
                self.add(where, "parameter_became_required", True)
            self.schemas(
                [old[key].get("schema", {})], [new[key].get("schema", {})], where, True
            )

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_node = old_operation.get("requestBody")
        new_node = new_operation.get("requestBody")
        old = _resolve(self.base, old_node, "requestBody")
        new = _resolve(self.candidate, new_node, "requestBody")
        if new_node is None:
            if old_node is not None:
                self.add("request", "request_body_removed", False)
        elif old_node is None:
            if new.get("required") is True:
                self.add("request", "required_request_body_added", True)
            else:
                self.add("request", "optional_request_body_added", False)
        else:
            if new.get("required") is True and old.get("required") is not True:
                self.add("request", "request_body_became_required", True)
            self.content(old, new, "request", True)

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old, new = (
            {
                str(status): response
                for status, response in _mapping(
                    operation.get("responses"), f"{self.path}: 'responses'"
                ).items()
                if not str(status).startswith("x-")
            }
            for operation in (old_operation, new_operation)
        )
        for status in sorted(old.keys() | new.keys()):
            where = f"response.{status}"
            if status not in new:
                self.add(where, "response_removed", True)
            elif status not in old:
                self.add(where, "response_added", False)
            else:
                self.content(
                    _resolve(self.base, old[status], where),
                    _resolve(self.candidate, new[status], where),
                    where,
                    False,
                )


def _paths(document: object, label: str) -> dict[str, Mapping]:
    """Return the path items of a document, with any ``$ref`` resolved."""
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    paths = _mapping(document.get("paths"), f"{label}: 'paths'")
    return {
        path: _resolve(document, item, f"{label}: path item {path!r}")
        for path, item in paths.items()
        if not str(path).startswith("x-")
    }


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted changes and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    old_paths = _paths(base, "base")
    new_paths = _paths(candidate, "candidate")
    comparison = _Comparison(base, candidate)

    for path in sorted(old_paths.keys() | new_paths.keys()):
        old_item = old_paths.get(path, {})
        new_item = new_paths.get(path, {})
        for method in HTTP_METHODS:
            comparison.path, comparison.method = path, method
            old = old_item.get(method)
            new = new_item.get(method)
            if old is None and new is None:
                continue
            old_operation = _mapping(old, f"base: {method} {path}")
            new_operation = _mapping(new, f"candidate: {method} {path}")
            if new is None:
                comparison.add("", "endpoint_removed", True)
            elif old is None:
                comparison.add("", "endpoint_added", False)
            else:
                comparison.compare_parameters(
                    comparison.parameters(base, old_item, old_operation),
                    comparison.parameters(candidate, new_item, new_operation),
                )
                comparison.request_body(old_operation, new_operation)
                comparison.responses(old_operation, new_operation)

    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (c.path, _METHOD_ORDER[c.method], c.location, c.kind, c.message),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
