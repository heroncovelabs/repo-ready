"""Compare a subset of two OpenAPI 3.x documents and gate on breaking changes.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents as dicts and returns an :class:`OpenApiDiff` holding
sorted :class:`Change` records and the ``has_breaking_changes`` verdict.

Breaking changes are:

* a removed endpoint (path and HTTP method), response status or media type;
* a parameter, request body or request field that is newly required;
* a narrowed ``enum`` (values removed, or an ``enum`` newly introduced);
* a removed response property;
* a ``type`` change, including adding or removing ``type``, that rejects
  requests once accepted, or that allows responses not allowed before;
* closing a request object with ``additionalProperties: false``, or removing
  a field from a closed request object.

Additions of endpoints and optional fields, widened enums and other
relaxations are reported as non-breaking.

Schemas are compared through ``properties``, ``required``, ``items``,
``additionalProperties``, ``allOf``, ``enum``, ``type``, ``nullable``,
``readOnly``, ``writeOnly`` and local ``$ref``.  Other keywords, including
``oneOf`` and ``anyOf``, are not compared, and neither is a response property
becoming optional.  Paths and parameter names are matched exactly.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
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
    """One difference between the base and candidate documents.

    ``method`` is lower-case.  ``location`` names the changed element, such as
    ``parameter.query.limit`` or ``response[200][application/json].items[].id``,
    and is empty for a whole endpoint.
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
    """The sorted changes and the gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, what: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _array(node: object, what: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{what} must be an array, got {type(node).__name__}")
    return node


def _pointer(document: Mapping, ref: object) -> object:
    """Return the node a local ``$ref`` points at."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"unresolved $ref {ref!r}")
        node = node[token]
    return node


def _resolve(document: Mapping, node: object, what: str) -> Mapping:
    """Follow ``$ref`` pointers from a non-schema object."""
    seen: set[str] = set()
    node = _mapping(node, what)
    while "$ref" in node:
        ref = node["$ref"]
        target = _pointer(document, ref)
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = _mapping(target, what)
    return node


def _flatten(document: Mapping, nodes: list) -> list[Mapping]:
    """Expand schemas through ``$ref`` and ``allOf`` into the parts that apply."""
    parts: list[Mapping] = []
    seen: set[int] = set()
    pending = list(nodes)
    while pending:
        node = pending.pop(0)
        # Boolean schemas declare none of the compared keywords.
        if node is None or isinstance(node, bool):
            continue
        node = _mapping(node, "schema")
        if id(node) in seen:
            continue
        seen.add(id(node))
        parts.append(node)
        if "$ref" in node:
            pending.append(_pointer(document, node["$ref"]))
        pending.extend(_array(node.get("allOf"), "allOf"))
    return parts


def _key(value: object) -> str:
    """Canonical text of an enum value, which keeps ``1`` and ``true`` apart."""
    return json.dumps(value, sort_keys=True, default=repr)


def _enum(parts: list[Mapping]) -> set[str] | None:
    result: set[str] | None = None
    for part in parts:
        if "enum" in part:
            values = {_key(value) for value in _array(part["enum"], "enum")}
            result = values if result is None else result & values
    return result


def _types(parts: list[Mapping]) -> set[str] | None:
    result: set[str] | None = None
    for part in parts:
        declared = part.get("type")
        if declared is None:
            continue
        names = [declared] if isinstance(declared, str) else _array(declared, "type")
        if not all(isinstance(name, str) for name in names):
            raise ValueError(f"'type' must hold strings, got {declared!r}")
        types = set(names)
        if part.get("nullable") is True:
            types.add("null")
        result = types if result is None else result & types
    return result


def _closed(parts: list[Mapping]) -> bool:
    return any(part.get("additionalProperties") is False for part in parts)


def _covers(wider: set[str], narrower: set[str]) -> bool:
    return all(
        name in wider or (name == "integer" and "number" in wider) for name in narrower
    )


def _fields(
    document: Mapping, parts: list[Mapping], request: bool
) -> tuple[dict[str, list], set[str]]:
    """Return the properties and required names visible in one direction."""
    properties: dict[str, list] = {}
    required: set[str] = set()
    for part in parts:
        for name, schema in _mapping(part.get("properties"), "properties").items():
            properties.setdefault(name, []).append(schema)
        names = _array(part.get("required"), "required")
        if not all(isinstance(name, str) for name in names):
            raise ValueError(f"'required' must hold strings, got {names!r}")
        required.update(names)
    # readOnly fields are never sent in requests, writeOnly never in responses.
    flag = "readOnly" if request else "writeOnly"
    hidden = {
        name
        for name, schemas in properties.items()
        if any(part.get(flag) is True for part in _flatten(document, schemas))
    }
    visible = {name: value for name, value in properties.items() if name not in hidden}
    return visible, required - hidden


class _Comparison:
    """Collects the changes of one operation at a time."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        route = f"{self.method.upper()} {self.path}"
        where = f" {location}" if location else ""
        self.changes.append(
            Change(
                self.path, self.method, location, kind, breaking,
                f"{route}{where}: {message}",
            )
        )

    def schema(
        self,
        old_nodes: list,
        new_nodes: list,
        location: str,
        request: bool,
        ancestors: frozenset = frozenset(),
    ) -> None:
        old = _flatten(self.base, old_nodes)
        new = _flatten(self.candidate, new_nodes)
        # A repeated pair of schema parts means a recursive $ref: stop there.
        # Bare $ref wrappers are left out, as each use site is a distinct dict.
        pair = tuple(
            frozenset(id(part) for part in parts if set(part) != {"$ref"})
            for parts in (old, new)
        )
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}
        self.values(old, new, location, request)

        old_properties, old_required = _fields(self.base, old, request)
        new_properties, new_required = _fields(self.candidate, new, request)
        old_closed, new_closed = _closed(old), _closed(new)
        if old_closed != new_closed:
            kind = "closed" if new_closed else "opened"
            self.add(location, f"additional_properties_{kind}", request and new_closed,
                     f"additional properties were {kind}")
        names = set(old_properties) | set(new_properties)
        if request:
            names |= old_required | new_required
        for name in sorted(names):
            field = f"{location}.{name}"
            added = name in new_properties and name not in old_properties
            removed = name in old_properties and name not in new_properties
            if request and name in new_required and name not in old_required:
                self.add(field, "required_request_field_added", True,
                         "request field is newly required")
            elif added:
                kind = "optional_request_field_added" if request else "response_property_added"
                self.add(field, kind, False, "field was added")
            elif removed:
                kind = "request_field_removed" if request else "response_property_removed"
                # A closed request object rejects the field it no longer lists.
                self.add(field, kind, not request or new_closed, "field was removed")
            elif request and name in old_required and name not in new_required:
                self.add(field, "request_field_became_optional", False,
                         "request field is no longer required")
            if name in old_properties and name in new_properties:
                self.schema(old_properties[name], new_properties[name], field,
                            request, ancestors)

        for keyword, suffix in (("items", "[]"), ("additionalProperties", "{}")):
            old_child = [part[keyword] for part in old if keyword in part]
            new_child = [part[keyword] for part in new if keyword in part]
            # A closed object has no extra-property schema to compare.
            if keyword == "additionalProperties" and (old_closed or new_closed):
                continue
            if old_child or new_child:
                self.schema(old_child, new_child, location + suffix, request, ancestors)

    def values(
        self, old: list[Mapping], new: list[Mapping], location: str, request: bool
    ) -> None:
        """Compare the ``enum`` and ``type`` constraints of one schema."""
        old_enum, new_enum = _enum(old), _enum(new)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            detail = (
                "enum was introduced"
                if old_enum is None
                else f"enum values removed: {', '.join(sorted(old_enum - new_enum))}"
            )
            self.add(location, "enum_narrowed", True, detail)
        elif old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add(location, "enum_widened", False, "enum was widened")

        old_types, new_types = _types(old), _types(new)
        if old_types == new_types:
            return
        # An undeclared type (None) accepts every value.
        wider, narrower = (
            (new_types, old_types) if request else (old_types, new_types)
        )
        compatible = wider is None or (
            narrower is not None and _covers(wider, narrower)
        )
        before, after = (
            "any" if types is None else sorted(types) for types in (old_types, new_types)
        )
        self.add(
            location, "type_changed", not compatible,
            f"type changed from {before} to {after}",
        )

    def parameters(self, document: Mapping, *declared: object) -> dict:
        """Map ``(in, name)`` to each parameter; later lists override earlier."""
        result: dict[tuple[str, str], Mapping] = {}
        for entries in declared:
            for entry in _array(entries, "parameters"):
                parameter = _resolve(document, entry, "parameter")
                name, where = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(where, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(where, name)] = parameter
        return result

    def compare_parameters(self, old: dict, new: dict) -> None:
        for where, name in sorted(set(old) | set(new)):
            location = f"parameter.{where}.{name}"
            before, after = old.get((where, name)), new.get((where, name))
            if after is None:
                self.add(location, "parameter_removed", False, "parameter was removed")
                continue
            required = where == "path" or after.get("required") is True
            was_required = before is not None and (
                where == "path" or before.get("required") is True
            )
            if required and not was_required:
                self.add(location, "required_parameter_added", True,
                         "parameter is newly required")
            elif before is None:
                self.add(location, "optional_parameter_added", False,
                         "optional parameter was added")
            elif was_required and not required:
                self.add(location, "parameter_became_optional", False,
                         "parameter is no longer required")
            if before is not None:
                self.schema([before.get("schema")], [after.get("schema")], location, True)

    def content(self, old: Mapping, new: Mapping, location: str, request: bool) -> None:
        old_content = _mapping(old.get("content"), "content")
        new_content = _mapping(new.get("content"), "content")
        for media in sorted(set(old_content) | set(new_content)):
            where = f"{location}[{media}]"
            if media not in new_content:
                self.add(where, "media_type_removed", True, "media type was removed")
            elif media not in old_content:
                self.add(where, "media_type_added", False, "media type was added")
            else:
                self.schema(
                    [_mapping(old_content[media], "media type").get("schema")],
                    [_mapping(new_content[media], "media type").get("schema")],
                    where,
                    request,
                )

    def request_body(self, old: Mapping, new: Mapping) -> None:
        before = old.get("requestBody")
        after = new.get("requestBody")
        old_body = _resolve(self.base, before, "requestBody")
        new_body = _resolve(self.candidate, after, "requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add("request", "request_body_required", True,
                     "request body is newly required")
        elif before is None and after is not None:
            self.add("request", "request_body_added", False,
                     "optional request body was added")
        if before is not None and after is None:
            self.add("request", "request_body_removed", False, "request body was removed")
        elif before is not None:
            self.content(old_body, new_body, "request", True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        # YAML loaders may give integer status codes, so compare them as text.
        old_responses, new_responses = (
            {
                str(status): response
                for status, response in _mapping(node.get("responses"), "responses").items()
                if not str(status).startswith("x-")
            }
            for node in (old, new)
        )
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"response[{status}]"
            if status not in new_responses:
                self.add(location, "response_status_removed", True,
                         "response status was removed")
            elif status not in old_responses:
                self.add(location, "response_status_added", False,
                         "response status was added")
            else:
                self.content(
                    _resolve(self.base, old_responses[status], "response"),
                    _resolve(self.candidate, new_responses[status], "response"),
                    location,
                    False,
                )

    def operations(self, document: Mapping) -> dict[tuple[str, str], tuple]:
        """Map ``(path, method)`` to its path item and operation."""
        result = {}
        for path, node in _mapping(document.get("paths"), "paths").items():
            if str(path).startswith("x-"):
                continue
            item = _resolve(document, node, f"path item {path!r}")
            for method in HTTP_METHODS:
                if method in item:
                    operation = _mapping(item[method], f"operation {method} {path}")
                    result[(path, method)] = (item, operation)
        return result

    def run(self) -> None:
        old = self.operations(self.base)
        new = self.operations(self.candidate)
        for self.path, self.method in sorted(set(old) | set(new)):
            key = (self.path, self.method)
            if key not in new:
                self.add("", "endpoint_removed", True, "endpoint was removed")
            elif key not in old:
                self.add("", "endpoint_added", False, "endpoint was added")
            else:
                old_item, old_operation = old[key]
                new_item, new_operation = new[key]
                self.compare_parameters(
                    self.parameters(
                        self.base,
                        old_item.get("parameters"),
                        old_operation.get("parameters"),
                    ),
                    self.parameters(
                        self.candidate,
                        new_item.get("parameters"),
                        new_operation.get("parameters"),
                    ),
                )
                self.request_body(old_operation, new_operation)
                self.responses(old_operation, new_operation)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the ``base`` and ``candidate`` OpenAPI 3.x documents.

    Args:
        base: The previous document.
        candidate: The proposed document.

    Returns:
        The sorted changes and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a dict (mapping).
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, cannot be resolved or (outside schemas)
            is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a dict, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (
                c.path, _METHOD_ORDER[c.method], c.location, c.kind, c.message,
            ),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
