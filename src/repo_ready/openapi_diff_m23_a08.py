"""Compare a subset of two OpenAPI 3.x documents and classify every change.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings) and returns an :class:`OpenApiDiffReport` whose
``has_breaking_changes`` is the gate verdict.

What is compared, and when a change is breaking:

* Paths and HTTP methods: removal is breaking, addition is not.
* Parameters: removal, a new required parameter and optional becoming
  required are breaking; a new optional parameter and required becoming
  optional are not.
* Request bodies and media types: removal, a new required body and a body
  becoming required are breaking.
* Response status codes and media types: removal is breaking, addition is not.
* Schemas, recursively through ``properties``, ``items`` and
  ``additionalProperties``:

  - A removed property is breaking in requests and responses.
  - A narrowed ``enum`` or ``const`` is breaking in requests and responses.
  - In requests, a newly required property or a narrowed type is breaking; a
    new optional property, a widened enum or a widened type is not.
  - In responses, a property that stops being required, a widened enum or a
    widened type is breaking, because clients may not handle the new values.

``allOf`` members are merged.  A difference in ``oneOf``, ``anyOf`` or ``not``
is reported as a breaking ``composition_changed`` because its direction is not
analyzed.  ``readOnly`` properties are ignored in requests and ``writeOnly``
properties in responses.  Local ``$ref`` pointers are resolved.

Paths are matched by their exact key.  Numeric, length and pattern
constraints, ``format``, response headers and security are not compared.

Changes are sorted by path, method, location, kind and message.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["OpenApiDiffReport", "SchemaChange", "compare_openapi"]

_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_REQUEST = "request"
_RESPONSE = "response"
_COMPOSITIONS = ("oneOf", "anyOf", "not")


@dataclass(frozen=True)
class SchemaChange:
    """One change between two documents.

    ``method`` is ``None`` for path-level changes.  ``location`` is a
    JSON-Pointer-style position within the operation, empty when the path or
    operation itself changed.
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
class OpenApiDiffReport:
    """All changes found by :func:`compare_openapi`, in deterministic order."""

    changes: tuple[SchemaChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _pointer(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + token.replace("~", "~0").replace("/", "~1")
    return location


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _mapping(value: object, what: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be an object")
    return value


class _Document:
    def __init__(self, document: object, label: str) -> None:
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        version = document.get("openapi")
        if "swagger" in document or (version is not None and not str(version).startswith("3.")):
            raise ValueError(f"{label}: only OpenAPI 3.x documents are supported")
        self.root = document
        self.label = label

    def resolve(self, node: object) -> object:
        """Follow local ``$ref`` pointers from ``node``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            node = self.root
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                node = node[token]
        return node

    def object(self, node: object, what: str) -> Mapping:
        return _mapping(self.resolve(node), f"{self.label}: {what}")

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Effective parameters by ``(in, name)``; the operation's override the path's."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in (item, operation):
            declared = owner.get("parameters") or []
            if not isinstance(declared, list):
                raise ValueError(f"{self.label}: 'parameters' must be an array")
            for entry in declared:
                parameter = self.object(entry, "parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{self.label}: parameter needs string 'name' and 'in'")
                # HTTP header names are case-insensitive.
                result[(place, name.lower() if place == "header" else name)] = parameter
        return result

    def conjunction(self, schemas: list) -> list[Mapping]:
        """Resolve ``schemas`` and their ``allOf`` members into one flat list."""
        result: list[Mapping] = []
        seen: set[int] = set()
        pending = list(schemas)
        while pending:
            schema = self.resolve(pending.pop(0))
            if schema is True:
                continue
            if schema is False:
                schema = self.root_false
            if not isinstance(schema, Mapping):
                raise ValueError(f"{self.label}: schema must be an object or boolean")
            if id(schema) not in seen:
                seen.add(id(schema))
                result.append(schema)
                pending.extend(schema.get("allOf") or [])
        return result

    #: Stand-in for the boolean schema ``false``: no type is accepted.
    root_false: Mapping = {"type": []}

    def expand(self, node: object, seen: frozenset[str] = frozenset()) -> object:
        """Inline every ``$ref`` below ``node``, leaving recursive ones as is."""
        if isinstance(node, list):
            return [self.expand(value, seen) for value in node]
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            return node if ref in seen else self.expand(self.resolve(node), seen | {ref})
        return {key: self.expand(value, seen) for key, value in node.items()}


def _types(schemas: list[Mapping]) -> frozenset[str] | None:
    """Return the accepted type names, or ``None`` when unrestricted."""
    result: frozenset[str] | None = None
    for schema in schemas:
        declared = schema.get("type")
        if declared is None:
            continue
        names = {declared} if isinstance(declared, str) else set(declared)
        if schema.get("nullable") is True:
            names.add("null")
        if "number" in names:
            names.add("integer")
        result = frozenset(names) if result is None else result & names
    return result


def _enum(schemas: list[Mapping]) -> frozenset[str] | None:
    """Return the allowed values as canonical JSON, or ``None`` when unrestricted."""
    result: frozenset[str] | None = None
    for schema in schemas:
        for values in (schema.get("enum"), [schema["const"]] if "const" in schema else None):
            if values is not None:
                allowed = frozenset(_canonical(value) for value in values)
                result = allowed if result is None else result & allowed
    return result


def _narrowed(old: frozenset[str] | None, new: frozenset[str] | None) -> bool:
    return new is not None and (old is None or bool(old - new))


class _Differ:
    def __init__(self, base: _Document, candidate: _Document) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[SchemaChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, location: str, breaking: bool, message: str) -> None:
        route = self.path if self.method is None else f"{self.method.upper()} {self.path}"
        where = f" at {location}" if location else ""
        self.changes.append(
            SchemaChange(kind, self.path, self.method, location, breaking, f"{route}: {message}{where}")
        )

    def keys(self, old: Mapping, new: Mapping, kind: str, location: str) -> list:
        """Report removed and added keys and return the kept ones."""
        for key in sorted(old.keys() - new.keys()):
            self.add(f"{kind}_removed", _pointer(location, key), True, f"{kind} {key!r} removed")
        for key in sorted(new.keys() - old.keys()):
            self.add(f"{kind}_added", _pointer(location, key), False, f"{kind} {key!r} added")
        return sorted(old.keys() & new.keys())

    def run(self) -> None:
        old_paths = _mapping(self.base.root.get("paths"), "base: 'paths'")
        new_paths = _mapping(self.candidate.root.get("paths"), "candidate: 'paths'")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", "", True, "path removed")
            elif path not in old_paths:
                self.add("path_added", "", False, "path added")
            else:
                self.operations(
                    self.base.object(old_paths[path], "path item"),
                    self.candidate.object(new_paths[path], "path item"),
                )

    def operations(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in _METHODS:
            self.method = method
            old, new = old_item.get(method), new_item.get(method)
            if old is None and new is None:
                continue
            if new is None:
                self.add("operation_removed", "", True, "operation removed")
            elif old is None:
                self.add("operation_added", "", False, "operation added")
            else:
                old = self.base.object(old, "operation")
                new = self.candidate.object(new, "operation")
                self.parameters(
                    self.base.parameters(old_item, old), self.candidate.parameters(new_item, new)
                )
                self.request_body(old.get("requestBody"), new.get("requestBody"))
                self.responses(old.get("responses"), new.get("responses"))

    def parameters(self, old: dict, new: dict) -> None:
        for key in sorted(old.keys() | new.keys()):
            place, name = key
            location = _pointer("/parameters", place, name)
            label = f"{place} parameter {name!r}"
            before, after = old.get(key), new.get(key)
            was_required = before is not None and (place == "path" or before.get("required") is True)
            is_required = after is not None and (place == "path" or after.get("required") is True)
            if after is None:
                self.add("parameter_removed", location, True, f"{label} removed")
                continue
            if before is None:
                kind = "required_parameter_added" if is_required else "optional_parameter_added"
                self.add(kind, location, is_required, f"{kind.split('_')[0]} {label} added")
                continue
            if is_required and not was_required:
                self.add("parameter_became_required", location, True, f"{label} became required")
            elif was_required and not is_required:
                self.add("parameter_became_optional", location, False, f"{label} became optional")
            if "content" in before or "content" in after:
                self.content(before.get("content"), after.get("content"), location, _REQUEST)
            else:
                self.schema(
                    [before.get("schema", True)], [after.get("schema", True)],
                    _pointer(location, "schema"), _REQUEST, frozenset(),
                )

    def request_body(self, old: object, new: object) -> None:
        location = "/requestBody"
        if old is None and new is None:
            return
        if new is None:
            self.add("request_body_removed", location, True, "request body removed")
            return
        after = self.candidate.object(new, "requestBody")
        if old is None:
            required = after.get("required") is True
            self.add("request_body_added", location, required, "request body added")
            return
        before = self.base.object(old, "requestBody")
        was_required, is_required = before.get("required") is True, after.get("required") is True
        if was_required != is_required:
            state = "required" if is_required else "optional"
            self.add(f"request_body_became_{state}", location, is_required, f"request body became {state}")
        self.content(before.get("content"), after.get("content"), location, _REQUEST)

    def responses(self, old: object, new: object) -> None:
        # YAML loaders may produce integer status codes.
        before = {str(k): v for k, v in _mapping(old, "base: 'responses'").items()}
        after = {str(k): v for k, v in _mapping(new, "candidate: 'responses'").items()}
        for status in self.keys(before, after, "response_status", "/responses"):
            self.content(
                self.base.object(before[status], "response").get("content"),
                self.candidate.object(after[status], "response").get("content"),
                _pointer("/responses", status),
                _RESPONSE,
            )

    def content(self, old: object, new: object, location: str, direction: str) -> None:
        before = _mapping(old, "base: 'content'")
        after = _mapping(new, "candidate: 'content'")
        location = _pointer(location, "content")
        for media in self.keys(before, after, "media_type", location):
            self.schema(
                [_mapping(before[media], "base: media type").get("schema", True)],
                [_mapping(after[media], "candidate: media type").get("schema", True)],
                _pointer(location, media, "schema"),
                direction,
                frozenset(),
            )

    def schema(
        self, old: list, new: list, location: str, direction: str, active: frozenset
    ) -> None:
        before, after = self.base.conjunction(old), self.candidate.conjunction(new)
        # Stop when a recursive schema revisits a pair already being compared.
        pair = (tuple(map(id, before)), tuple(map(id, after)))
        if pair in active:
            return
        active = active | {pair}
        self.types(before, after, location, direction)
        self.enums(before, after, location, direction)
        self.compositions(before, after, location)
        self.properties(before, after, location, direction, active)
        for keyword in ("items", "additionalProperties"):
            old_child = [s[keyword] for s in before if keyword in s]
            new_child = [s[keyword] for s in after if keyword in s]
            if keyword == "additionalProperties" and (False in old_child or False in new_child):
                if (False in old_child) != (False in new_child):
                    closed = False in new_child
                    # Closing rejects request data; opening lets responses carry more.
                    breaking = closed if direction == _REQUEST else not closed
                    state = "forbidden" if closed else "allowed"
                    self.add(
                        "additional_properties_changed", _pointer(location, keyword), breaking,
                        f"additional properties are now {state}",
                    )
            elif old_child or new_child:
                self.schema(old_child, new_child, _pointer(location, keyword), direction, active)

    def types(self, before: list, after: list, location: str, direction: str) -> None:
        old, new = _types(before), _types(after)
        if old == new:
            return
        narrowed, widened = _narrowed(old, new), _narrowed(new, old)
        if narrowed:
            self.add("type_narrowed", location, direction == _REQUEST or widened, "type narrowed")
        if widened:
            self.add("type_widened", location, direction == _RESPONSE or narrowed, "type widened")

    def enums(self, before: list, after: list, location: str, direction: str) -> None:
        old, new = _enum(before), _enum(after)
        if old == new:
            return
        if _narrowed(old, new):
            self.add("enum_narrowed", location, True, "enum narrowed")
        if _narrowed(new, old):
            self.add("enum_widened", location, direction == _RESPONSE, "enum widened")

    def compositions(self, before: list, after: list, location: str) -> None:
        for keyword in _COMPOSITIONS:
            old = sorted(_canonical(self.base.expand(s[keyword])) for s in before if keyword in s)
            new = sorted(_canonical(self.candidate.expand(s[keyword])) for s in after if keyword in s)
            if old != new:
                self.add("composition_changed", _pointer(location, keyword), True, f"{keyword} changed")

    def properties(
        self, before: list, after: list, location: str, direction: str, active: frozenset
    ) -> None:
        old, old_required = self.declared(self.base, before, direction)
        new, new_required = self.declared(self.candidate, after, direction)
        for name in sorted(old.keys() | new.keys() | old_required | new_required):
            where = _pointer(location, "properties", name)
            label = f"{direction} property {name!r}"
            required, was_required = name in new_required, name in old_required
            if name in old and name not in new:
                self.add("property_removed", where, True, f"{label} removed")
                continue
            if name in new and name not in old:
                self.add("property_added", where, False, f"{label} added")
            if required and not was_required:
                self.add("property_became_required", where, direction == _REQUEST, f"{label} became required")
            elif was_required and not required:
                self.add("property_became_optional", where, direction == _RESPONSE, f"{label} became optional")
            if name in old and name in new:
                self.schema(old[name], new[name], where, direction, active)

    def declared(
        self, document: _Document, schemas: list, direction: str
    ) -> tuple[dict[str, list], set[str]]:
        """Return the properties and required names visible in ``direction``."""
        properties: dict[str, list] = {}
        required: set[str] = set()
        for schema in schemas:
            required.update(schema.get("required") or ())
            for name, value in _mapping(schema.get("properties"), f"{document.label}: 'properties'").items():
                properties.setdefault(name, []).append(value)
        hidden_flag = "readOnly" if direction == _REQUEST else "writeOnly"
        hidden = {
            name
            for name, values in properties.items()
            if any(s.get(hidden_flag) is True for s in document.conjunction(values))
        }
        return {k: v for k, v in properties.items() if k not in hidden}, required - hidden


def _sort_key(change: SchemaChange) -> tuple:
    method = -1 if change.method is None else _METHODS.index(change.method)
    return (change.path, method, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a document is not OpenAPI 3.x, a compared part of it
            is malformed, or a ``$ref`` is not local or cannot be resolved.
    """
    differ = _Differ(_Document(base, "base"), _Document(candidate, "candidate"))
    differ.run()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
