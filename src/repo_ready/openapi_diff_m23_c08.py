"""Compare two OpenAPI 3.x documents and classify their API changes.

Pure standard library.  :func:`compare_openapi` compares a ``base`` and a
``candidate`` document and returns an :class:`OpenApiDiff`: sorted change
records plus the ``has_breaking_changes`` gate verdict.

Breaking changes:

* ``endpoint_removed``: a path and method the candidate no longer declares.
* ``required_parameter_added``: a new required parameter, or an optional one
  that became required.
* ``request_body_required``: a request body that is now mandatory.
* ``request_field_required``: a request field that is now required.
* ``enum_narrowed``: allowed values were removed, or an ``enum`` was added,
  in a parameter, request or response schema.
* ``response_status_removed`` and ``response_property_removed``.
* ``media_type_removed``: a request or response content type was dropped.

Non-breaking changes: ``endpoint_added``, ``optional_parameter_added``,
``parameter_removed``, ``request_body_added`` (optional body),
``request_body_removed``, ``request_field_added`` (optional),
``request_field_removed``, ``response_status_added``,
``response_property_added`` and ``media_type_added``.

The supported schema subset is ``properties``, ``required``, ``enum``,
``items``, ``allOf`` and local ``$ref`` pointers, compared recursively.
Other keywords (including ``type``, ``oneOf`` and ``anyOf``) and parameters
described by ``content`` instead of ``schema`` are not compared.  A field or
status that is added or removed as a whole is reported once, without its
descendants.  Paths are matched by their exact key; header parameter names
are matched case-insensitively.  ``x-*`` specification extensions under
``paths`` and ``responses`` are ignored.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One change to an endpoint.

    ``severity`` is :data:`BREAKING` or :data:`NON_BREAKING`.  ``method`` is
    the lower-case HTTP method.  ``location`` names the changed element, such
    as ``parameters.query.limit`` or
    ``responses.200.application/json.items[].id``; it is empty for a whole
    endpoint.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]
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
    """Drop ``x-*`` specification extensions and return the keys as text."""
    # YAML loaders yield integer status codes, so compare them as text.
    return {str(k): v for k, v in node.items() if not str(k).startswith("x-")}


def _target(document: Mapping, ref: object) -> object:
    """Return the node a local ``$ref`` pointer names."""
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
    node: object = document
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or token not in node:
            raise ValueError(f"unresolved $ref {ref!r}")
        node = node[token]
    return node


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow ``$ref`` pointers from a non-schema object."""
    seen: set[str] = set()
    current = _mapping(node, label)
    while "$ref" in current:
        ref = current["$ref"]
        target = _target(document, ref)
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        current = _mapping(target, label)
    return current


def _parts(document: Mapping, schemas: list, label: str) -> list[Mapping]:
    """Expand ``schemas`` through ``$ref`` and ``allOf`` into every applying object."""
    pending = list(schemas)
    found: dict[int, Mapping] = {}
    while pending:
        node = pending.pop(0)
        # JSON Schema also allows the booleans true and false as schemas.
        if isinstance(node, bool):
            continue
        schema = _mapping(node, f"{label}: schema")
        if id(schema) in found:
            continue
        found[id(schema)] = schema
        if "$ref" in schema:
            pending.append(_target(document, schema["$ref"]))
        pending.extend(_array(schema.get("allOf"), f"{label}: 'allOf'"))
    return list(found.values())


def _properties(parts: list[Mapping], label: str) -> dict[str, list]:
    result: dict[str, list] = {}
    for part in parts:
        for name, schema in _mapping(part.get("properties"), f"{label}: 'properties'").items():
            result.setdefault(str(name), []).append(schema)
    return result


def _required(parts: list[Mapping], label: str) -> set[str]:
    names: set[str] = set()
    for part in parts:
        for name in _array(part.get("required"), f"{label}: 'required'"):
            if not isinstance(name, str):
                raise ValueError(f"{label}: 'required' must list strings, got {name!r}")
            names.add(name)
    return names


def _enum_key(value: object) -> str:
    # JSON Schema treats 1 and 1.0 as equal, but neither equals true.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value, sort_keys=True, default=repr)


def _enum(parts: list[Mapping], label: str) -> set[str] | None:
    """Return the allowed values, or ``None`` when unconstrained."""
    allowed: set[str] | None = None
    for part in parts:
        if "enum" not in part:
            continue
        values = {_enum_key(v) for v in _array(part["enum"], f"{label}: 'enum'")}
        allowed = values if allowed is None else allowed & values
    return allowed


class _Comparison:
    """Collect the changes between two documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, severity: str, location: str, detail: str) -> None:
        route = f"{self.method.upper()} {self.path}"
        where = f" at {location}" if location else ""
        self.changes.append(
            OpenApiChange(
                self.path, self.method, location, kind, severity, f"{route}: {detail}{where}"
            )
        )

    def schema(
        self,
        old: list,
        new: list,
        location: str,
        response: bool,
        active: frozenset = frozenset(),
    ) -> None:
        """Compare two schemas, each given as a list of conjoined subschemas."""
        label = f"{self.method.upper()} {self.path} {location}"
        old_parts = _parts(self.base, old, label)
        new_parts = _parts(self.candidate, new, label)
        # A recursive schema revisits a pair that is already being compared.
        # Bare $ref and allOf wrappers are ignored so every route to a schema matches.
        key = tuple(
            frozenset(id(p) for p in parts if p.keys() & {"properties", "required", "enum", "items"})
            for parts in (old_parts, new_parts)
        )
        if key in active:
            return
        active = active | {key}

        old_enum, new_enum = _enum(old_parts, label), _enum(new_parts, label)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            removed = "" if old_enum is None else ", ".join(sorted(old_enum - new_enum))
            detail = f"enum removed values {removed}" if removed else "enum constraint added"
            self.add("enum_narrowed", BREAKING, location, detail)

        old_properties = _properties(old_parts, label)
        new_properties = _properties(new_parts, label)
        if not response:
            newly = _required(new_parts, label) - _required(old_parts, label)
            for name in sorted(newly):
                self.add(
                    "request_field_required", BREAKING, f"{location}.{name}",
                    "request field is now required",
                )
        else:
            newly = set()

        prefix = "response_property" if response else "request_field"
        noun = "response property" if response else "request field"
        for name in sorted(old_properties.keys() - new_properties.keys()):
            self.add(
                f"{prefix}_removed", BREAKING if response else NON_BREAKING,
                f"{location}.{name}", f"{noun} was removed",
            )
        for name in sorted(new_properties.keys() - old_properties.keys()):
            if name not in newly:
                self.add(
                    f"{prefix}_added", NON_BREAKING, f"{location}.{name}", f"{noun} was added"
                )
        for name in sorted(old_properties.keys() & new_properties.keys()):
            self.schema(
                old_properties[name], new_properties[name], f"{location}.{name}",
                response, active,
            )

        old_items = [part["items"] for part in old_parts if "items" in part]
        new_items = [part["items"] for part in new_parts if "items" in part]
        if old_items or new_items:
            self.schema(old_items, new_items, f"{location}[]", response, active)

    def content(self, old: Mapping, new: Mapping, location: str, response: bool) -> None:
        """Compare the ``content`` maps of a request body or response."""
        old_content = _mapping(old.get("content"), f"{self.path}: 'content'")
        new_content = _mapping(new.get("content"), f"{self.path}: 'content'")
        for media in sorted(old_content.keys() - new_content.keys()):
            self.add(
                "media_type_removed", BREAKING, f"{location}.{media}", "media type was removed"
            )
        for media in sorted(new_content.keys() - old_content.keys()):
            self.add(
                "media_type_added", NON_BREAKING, f"{location}.{media}", "media type was added"
            )
        for media in sorted(old_content.keys() & new_content.keys()):
            old_media = _mapping(old_content[media], f"{self.path}: media type {media}")
            new_media = _mapping(new_content[media], f"{self.path}: media type {media}")
            self.schema(
                [old_media["schema"]] if "schema" in old_media else [],
                [new_media["schema"]] if "schema" in new_media else [],
                f"{location}.{media}",
                response,
            )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], tuple[str, bool, Mapping]]:
        """Return the effective parameters, operation entries overriding path ones."""
        result: dict[tuple[str, str], tuple[str, bool, Mapping]] = {}
        for owner in (item, operation):
            for entry in _array(owner.get("parameters"), f"{self.path}: 'parameters'"):
                parameter = _resolve(document, entry, f"{self.path}: parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"{self.path}: parameter needs string 'name' and 'in'")
                identity = (place, name.lower() if place == "header" else name)
                required = place == "path" or parameter.get("required") is True
                result[identity] = (name, required, parameter)
        return result

    def compare_parameters(
        self, old_item: Mapping, old: Mapping, new_item: Mapping, new: Mapping
    ) -> None:
        before = self.parameters(self.base, old_item, old)
        after = self.parameters(self.candidate, new_item, new)
        for identity in sorted(before.keys() - after.keys()):
            location = f"parameters.{identity[0]}.{before[identity][0]}"
            self.add("parameter_removed", NON_BREAKING, location, "parameter was removed")
        for identity in sorted(after):
            name, required, parameter = after[identity]
            location = f"parameters.{identity[0]}.{name}"
            previous = before.get(identity)
            if required and (previous is None or not previous[1]):
                self.add(
                    "required_parameter_added", BREAKING, location, "parameter is now required"
                )
            elif previous is None:
                self.add(
                    "optional_parameter_added", NON_BREAKING, location,
                    "optional parameter was added",
                )
            if previous is not None:
                self.schema(
                    [previous[2]["schema"]] if "schema" in previous[2] else [],
                    [parameter["schema"]] if "schema" in parameter else [],
                    location,
                    False,
                )

    def request_body(self, old: Mapping, new: Mapping) -> None:
        label = f"{self.path}: 'requestBody'"
        before = _resolve(self.base, old.get("requestBody"), label)
        after = _resolve(self.candidate, new.get("requestBody"), label)
        had = old.get("requestBody") is not None
        has = new.get("requestBody") is not None
        if has and after.get("required") is True and before.get("required") is not True:
            self.add("request_body_required", BREAKING, "requestBody", "body is now required")
        elif has and not had:
            self.add(
                "request_body_added", NON_BREAKING, "requestBody", "optional body was added"
            )
        if had and not has:
            self.add("request_body_removed", NON_BREAKING, "requestBody", "body was removed")
        if had and has:
            self.content(before, after, "requestBody", False)

    def responses(self, old: Mapping, new: Mapping) -> None:
        label = f"{self.path}: 'responses'"
        before = _without_extensions(_mapping(old.get("responses"), label))
        after = _without_extensions(_mapping(new.get("responses"), label))
        for status in sorted(before.keys() - after.keys()):
            self.add(
                "response_status_removed", BREAKING, f"responses.{status}",
                "response status was removed",
            )
        for status in sorted(after.keys() - before.keys()):
            self.add(
                "response_status_added", NON_BREAKING, f"responses.{status}",
                "response status was added",
            )
        for status in sorted(before.keys() & after.keys()):
            self.content(
                _resolve(self.base, before[status], label),
                _resolve(self.candidate, after[status], label),
                f"responses.{status}",
                True,
            )

    def run(self) -> None:
        old_paths = _without_extensions(_mapping(self.base.get("paths"), "base: 'paths'"))
        new_paths = _without_extensions(
            _mapping(self.candidate.get("paths"), "candidate: 'paths'")
        )
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path = path
            old_item = _resolve(self.base, old_paths.get(path), f"base path {path}")
            new_item = _resolve(self.candidate, new_paths.get(path), f"candidate path {path}")
            for method in HTTP_METHODS:
                self.method = method
                old = old_item.get(method)
                new = new_item.get(method)
                if old is not None:
                    old = _mapping(old, f"base {method.upper()} {path}")
                if new is not None:
                    new = _mapping(new, f"candidate {method.upper()} {path}")
                if old is None and new is None:
                    continue
                if new is None:
                    self.add("endpoint_removed", BREAKING, "", "endpoint was removed")
                elif old is None:
                    self.add("endpoint_added", NON_BREAKING, "", "endpoint was added")
                else:
                    self.compare_parameters(old_item, old, new_item, new)
                    self.request_body(old, new)
                    self.responses(old, new)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document as a parsed mapping.
        candidate: The proposed document as a parsed mapping.

    Returns:
        The changes sorted by path, method (in :data:`HTTP_METHODS` order),
        location and kind, and whether any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, cannot be resolved, or is circular outside
            a schema.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda c: (c.path, _METHOD_ORDER[c.method], c.location, c.kind, c.message),
        )
    )
    return OpenApiDiff(changes, any(c.severity == BREAKING for c in changes))
