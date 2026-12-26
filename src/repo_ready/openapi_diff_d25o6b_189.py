"""Compare two OpenAPI 3.x documents and gate on breaking API changes.

Pure standard library.  :func:`compare_openapi` walks the paths, HTTP methods,
parameters, request bodies and responses of a base and a candidate document
and returns an :class:`OpenApiDiff`: sorted :class:`ApiChange` records plus the
``has_breaking_changes`` verdict.

Always breaking: removed paths, operations, response status codes and media
types; parameters, request bodies and request properties that are newly
required; removed response properties; narrowed enums.

Always non-breaking: added paths, operations, status codes and media types;
added optional parameters, request bodies and request properties; added
response properties; removed parameters and request bodies.

Depending on the direction the data travels:

* A narrowed type breaks requests, a widened type or enum breaks responses.
* A property that becomes optional breaks responses only.
* A removed request property is breaking only when the candidate schema sets
  ``additionalProperties: false`` and so rejects clients still sending it.

Schemas are compared recursively through ``properties``, ``items`` and
schema-valued ``additionalProperties``.  Local ``$ref`` pointers (including
recursive schemas) are resolved and ``allOf`` branches are merged.  A schema
without ``type`` counts as an object when it has ``properties`` and as an array
when it has ``items``.  ``readOnly`` properties are ignored in requests and
``writeOnly`` ones in responses.  Other keywords, such as ``oneOf``, ``anyOf``
and numeric bounds, and response headers are outside the supported subset.

Paths are matched by their exact key.  Changes are sorted by path, method in
:data:`HTTP_METHODS` order, location, then kind in :data:`CHANGE_KINDS` order,
so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from urllib.parse import unquote

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_removed",
    "parameter_added",
    "parameter_became_required",
    "parameter_became_optional",
    "request_body_removed",
    "request_body_added",
    "request_body_became_required",
    "request_body_became_optional",
    "response_removed",
    "response_added",
    "media_type_removed",
    "media_type_added",
    "property_removed",
    "property_added",
    "property_became_required",
    "property_became_optional",
    "type_narrowed",
    "type_widened",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}


@dataclass(frozen=True)
class ApiChange:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for whole-path changes.
    ``location`` is a JSON-Pointer-like fragment relative to the operation,
    such as ``#/requestBody/content/application~1json/schema/properties/name``
    or ``#/parameters/query/limit``; it is ``#`` for paths and operations.
    """

    kind: str
    path: str
    method: str | None
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass
class _Shape:
    """The compared aspects of a schema; ``None`` means unrestricted."""

    types: set[str] | None = None
    enum: set[str] | None = None
    properties: dict[str, object] = field(default_factory=dict)
    required: set[str] = field(default_factory=set)
    items: object = None
    values: object = None
    closed: bool = False


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _child(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + token.replace("~", "~0").replace("/", "~1")
    return location


def _check_keywords(schema: Mapping, label: str) -> None:
    """Reject malformed list-valued keywords of ``schema``."""
    for keyword in ("allOf", "enum", "required", "type"):
        value = schema.get(keyword)
        if value is None or (keyword == "type" and isinstance(value, str)):
            continue
        if not isinstance(value, list):
            raise ValueError(f"{label}: schema {keyword!r} must be an array, got {value!r}")
        if keyword in ("required", "type") and not all(isinstance(name, str) for name in value):
            raise ValueError(f"{label}: schema {keyword!r} must contain only strings")


def _types(schema: Mapping) -> set[str] | None:
    declared = schema.get("type")
    if declared is None:
        if "properties" in schema:
            types = {"object"}
        elif "items" in schema:
            types = {"array"}
        else:
            return None
    else:
        types = {declared} if isinstance(declared, str) else set(declared)
    if schema.get("nullable") is True:
        types.add("null")
    return types


def _enum(schema: Mapping) -> set[str] | None:
    if "const" in schema:
        return {_canonical(schema["const"])}
    declared = schema.get("enum")
    return None if declared is None else {_canonical(value) for value in declared}


def _covered(types: set[str], others: set[str]) -> set[str]:
    """Return the members of ``types`` that ``others`` accepts."""
    return {name for name in types if name in others or (name == "integer" and "number" in others)}


def _merge(nodes: list[object]) -> object:
    """Combine schemas that all apply into one schema."""
    unique: list[object] = []
    for node in nodes:
        if node not in unique:
            unique.append(node)
    if not unique:
        return None
    return unique[0] if len(unique) == 1 else {"allOf": unique}


class _Document:
    """An OpenAPI document with ``$ref``-aware accessors."""

    def __init__(self, root: object, label: str) -> None:
        if not isinstance(root, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(root).__name__}")
        version = str(root.get("openapi", root.get("swagger", "3")))
        if version.split(".")[0] != "3":
            raise ValueError(f"{label}: only OpenAPI 3.x is supported, got {version!r}")
        self.root = root
        self.label = label

    def lookup(self, ref: object) -> object:
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
        node: object = self.root
        for token in unquote(ref[2:]).split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdecimal() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
        return node

    def mapping(self, value: object, what: str) -> Mapping:
        """Return ``value`` with references followed; ``None`` reads as empty."""
        seen: set[str] = set()
        while isinstance(value, Mapping) and "$ref" in value:
            ref = value["$ref"]
            value = self.lookup(ref)
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
        return self.plain(value, what)

    def plain(self, value: object, what: str) -> Mapping:
        """Return ``value`` as is, for maps whose keys are arbitrary names."""
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"{self.label}: {what} must be an object")
        return value

    def paths(self) -> dict[str, Mapping]:
        paths = self.plain(self.root.get("paths"), "'paths'")
        return {
            path: self.mapping(item, f"path item {path!r}")
            for path, item in paths.items()
            if not path.startswith("x-")
        }

    def operations(self, item: Mapping) -> dict[str, Mapping]:
        return {
            method: self.plain(item[method], f"operation {method!r}")
            for method in HTTP_METHODS
            if item.get(method) is not None
        }

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Return the effective parameters keyed by location and name."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{self.label}: 'parameters' must be an array")
            for entry in declared:
                parameter = self.mapping(entry, "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{self.label}: parameter needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                result[(location, name.lower() if location == "header" else name)] = parameter
        return result

    def responses(self, operation: Mapping) -> dict[str, Mapping]:
        declared = self.plain(operation.get("responses"), "'responses'")
        return {
            str(status): self.mapping(response, f"response {status}")
            for status, response in declared.items()
            if not str(status).startswith("x-")
        }

    def leaves(self, node: object, seen: frozenset[str] = frozenset()) -> list[Mapping | bool]:
        """Return the schemas that apply together at ``node``.

        References are followed and ``allOf`` branches are expanded.
        """
        if node is None or node is True:
            return []
        if node is False:
            return [False]
        if not isinstance(node, Mapping):
            raise ValueError(f"{self.label}: schema must be an object or boolean, got {node!r}")
        _check_keywords(node, self.label)
        result: list[Mapping | bool] = []
        if "$ref" in node:
            ref = node["$ref"]
            target = self.lookup(ref)
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            result += self.leaves(target, seen | {ref})
        for branch in node.get("allOf") or ():
            result += self.leaves(branch, seen)
        result.append(node)
        return result

    def shape(self, node: object, *, response: bool) -> _Shape:
        shape = _Shape()
        properties: dict[str, list[object]] = {}
        items: list[object] = []
        values: list[object] = []
        for leaf in self.leaves(node):
            if leaf is False:
                shape.types = set()
                continue
            types, enum = _types(leaf), _enum(leaf)
            if types is not None:
                shape.types = (
                    types
                    if shape.types is None
                    else _covered(types, shape.types) | _covered(shape.types, types)
                )
            if enum is not None:
                shape.enum = enum if shape.enum is None else enum & shape.enum
            for name, schema in self.plain(leaf.get("properties"), "'properties'").items():
                properties.setdefault(name, []).append(schema)
            shape.required.update(leaf.get("required") or ())
            if leaf.get("items") is not None:
                items.append(leaf["items"])
            additional = leaf.get("additionalProperties")
            if additional is False:
                shape.closed = True
            elif isinstance(additional, Mapping):
                values.append(additional)

        hidden = "writeOnly" if response else "readOnly"
        for name, schemas in properties.items():
            schema = _merge(schemas)
            if any(leaf is not False and leaf.get(hidden) is True for leaf in self.leaves(schema)):
                shape.required.discard(name)
            else:
                shape.properties[name] = schema
        shape.items = _merge(items)
        shape.values = _merge(values)
        return shape


class _Comparer:
    def __init__(self, base: _Document, candidate: _Document) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method: str | None = None
        self.active: set[tuple[str, str]] = set()

    def add(self, kind: str, location: str, breaking: bool, text: str) -> None:
        route = self.path if self.method is None else f"{self.method.upper()} {self.path}"
        self.changes.append(
            ApiChange(kind, self.path, self.method, location, breaking, f"{route}: {text}")
        )

    def compare(self) -> None:
        old_paths, new_paths = self.base.paths(), self.candidate.paths()
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", "#", True, "path was removed")
            elif path not in old_paths:
                self.add("path_added", "#", False, "path was added")
            else:
                self.compare_path_item(old_paths[path], new_paths[path])

    def compare_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        old_operations = self.base.operations(old_item)
        new_operations = self.candidate.operations(new_item)
        for method in HTTP_METHODS:
            self.method = method
            old, new = old_operations.get(method), new_operations.get(method)
            if old is not None and new is not None:
                self.compare_parameters(
                    self.base.parameters(old_item, old), self.candidate.parameters(new_item, new)
                )
                self.compare_request_body(old, new)
                self.compare_responses(old, new)
            elif old is not None:
                self.add("operation_removed", "#", True, "operation was removed")
            elif new is not None:
                self.add("operation_added", "#", False, "operation was added")

    def compare_parameters(
        self,
        old_parameters: Mapping[tuple[str, str], Mapping],
        new_parameters: Mapping[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            place, name = key
            location = _child("#/parameters", place, name)
            subject = f"{place} parameter {name!r}"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add("parameter_removed", location, False, f"{subject} was removed")
                continue
            # Path parameters are required by definition.
            required = place == "path" or new.get("required") is True
            if old is None:
                state = "required" if required else "optional"
                self.add("parameter_added", location, required, f"{state} {subject} was added")
                continue
            was_required = place == "path" or old.get("required") is True
            self.compare_required("parameter", location, subject, was_required, required)
            self.compare_schema(
                old.get("schema"), new.get("schema"), _child(location, "schema"), response=False
            )
            self.compare_content(old, new, location, response=False)

    def compare_required(
        self, prefix: str, location: str, subject: str, was_required: bool, required: bool
    ) -> None:
        """Report a request-side element that changed its ``required`` flag."""
        if required and not was_required:
            self.add(f"{prefix}_became_required", location, True, f"{subject} is now required")
        elif was_required and not required:
            self.add(f"{prefix}_became_optional", location, False, f"{subject} is now optional")

    def compare_request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        location = "#/requestBody"
        old_raw, new_raw = old_operation.get("requestBody"), new_operation.get("requestBody")
        old = self.base.mapping(old_raw, "'requestBody'")
        new = self.candidate.mapping(new_raw, "'requestBody'")
        required = new.get("required") is True
        if old_raw is None and new_raw is None:
            return
        if new_raw is None:
            self.add("request_body_removed", location, False, "request body was removed")
        elif old_raw is None:
            state = "required" if required else "optional"
            self.add("request_body_added", location, required, f"{state} request body was added")
        else:
            was_required = old.get("required") is True
            self.compare_required("request_body", location, "request body", was_required, required)
            self.compare_content(old, new, location, response=False)

    def compare_responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = self.base.responses(old_operation)
        new_responses = self.candidate.responses(new_operation)
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = _child("#/responses", status)
            if status not in new_responses:
                self.add("response_removed", location, True, f"response {status} was removed")
            elif status not in old_responses:
                self.add("response_added", location, False, f"response {status} was added")
            else:
                self.compare_content(
                    old_responses[status], new_responses[status], location, response=True
                )

    def compare_content(
        self, old_owner: Mapping, new_owner: Mapping, location: str, *, response: bool
    ) -> None:
        old_content = self.base.plain(old_owner.get("content"), "'content'")
        new_content = self.candidate.plain(new_owner.get("content"), "'content'")
        for media_type in sorted(old_content.keys() | new_content.keys()):
            place = _child(location, "content", media_type)
            if media_type not in new_content:
                self.add("media_type_removed", place, True, f"{place} was removed")
            elif media_type not in old_content:
                self.add("media_type_added", place, False, f"{place} was added")
            else:
                old = self.base.mapping(old_content[media_type], f"media type {media_type!r}")
                new = self.candidate.mapping(new_content[media_type], f"media type {media_type!r}")
                self.compare_schema(
                    old.get("schema"), new.get("schema"), _child(place, "schema"), response=response
                )

    def compare_schema(self, old: object, new: object, location: str, *, response: bool) -> None:
        pair = (_canonical(old), _canonical(new))
        if pair in self.active:
            return  # A recursive schema: this pair is already being compared.
        self.active.add(pair)
        old_shape = self.base.shape(old, response=response)
        new_shape = self.candidate.shape(new, response=response)
        self.compare_types(old_shape.types, new_shape.types, location, response)
        self.compare_enum(old_shape.enum, new_shape.enum, location, response)
        self.compare_properties(old_shape, new_shape, location, response)
        if old_shape.items is not None or new_shape.items is not None:
            self.compare_schema(
                old_shape.items, new_shape.items, _child(location, "items"), response=response
            )
        if old_shape.values is not None and new_shape.values is not None:
            self.compare_schema(
                old_shape.values,
                new_shape.values,
                _child(location, "additionalProperties"),
                response=response,
            )
        self.active.remove(pair)

    def compare_types(
        self, old: set[str] | None, new: set[str] | None, location: str, response: bool
    ) -> None:
        if old == new:
            return
        before = "any" if old is None else _join(old)
        after = "any" if new is None else _join(new)
        text = f"{location} type changed from {before} to {after}"
        if new is not None and (old is None or old - _covered(old, new)):
            self.add("type_narrowed", location, not response, text)
        if old is not None and (new is None or new - _covered(new, old)):
            self.add("type_widened", location, response, text)

    def compare_enum(
        self, old: set[str] | None, new: set[str] | None, location: str, response: bool
    ) -> None:
        if old == new:
            return
        if old is None:
            self.add("enum_narrowed", location, True, f"{location} is now restricted to an enum")
        elif new is None:
            self.add(
                "enum_widened", location, response, f"{location} is no longer restricted to an enum"
            )
        else:
            if old - new:
                self.add(
                    "enum_narrowed", location, True, f"{location} enum dropped {_join(old - new)}"
                )
            if new - old:
                self.add(
                    "enum_widened", location, response, f"{location} enum added {_join(new - old)}"
                )

    def compare_properties(
        self, old: _Shape, new: _Shape, location: str, response: bool
    ) -> None:
        names = old.properties.keys() | new.properties.keys() | old.required | new.required
        for name in sorted(names):
            place = _child(location, "properties", name)
            added = name in new.properties and name not in old.properties
            removed = name in old.properties and name not in new.properties
            newly_required = name in new.required and name not in old.required
            newly_optional = name in old.required and name not in new.required
            if added:
                state = "required" if name in new.required else "optional"
                breaking = newly_required and not response
                self.add("property_added", place, breaking, f"{state} property {place} was added")
            if removed:
                breaking = response or new.closed
                self.add("property_removed", place, breaking, f"property {place} was removed")
            if newly_required and not added:
                self.add(
                    "property_became_required", place, not response, f"{place} is now required"
                )
            if newly_optional and not removed:
                self.add("property_became_optional", place, response, f"{place} is now optional")
            if name in old.properties and name in new.properties:
                self.compare_schema(
                    old.properties[name], new.properties[name], place, response=response
                )


def _join(values: Iterable[str]) -> str:
    return ", ".join(sorted(values)) or "nothing"


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        _KIND_ORDER[change.kind],
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Classify the API changes from ``base`` to ``candidate``.

    Args:
        base: The published OpenAPI 3.x document, as a mapping.
        candidate: The proposed OpenAPI 3.x document, as a mapping.

    Returns:
        A diff whose ``changes`` are sorted by path, method, location and kind
        and whose ``has_breaking_changes`` is true when any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared element is
            malformed, or a ``$ref`` is not local, circular or unresolved.
    """
    comparer = _Comparer(_Document(base, "base"), _Document(candidate, "candidate"))
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=_sort_key)))
