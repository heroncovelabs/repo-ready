"""Compare a subset of two OpenAPI 3.x documents and classify every change.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document and returns an :class:`OpenApiDiff`: sorted :class:`ApiChange` records
and the ``has_breaking_changes`` gate verdict.

Breaking changes:
    ``endpoint_removed``, ``parameter_removed``, ``parameter_became_required``
    (including a new required parameter), ``request_body_removed``,
    ``request_body_became_required`` (including a new required body),
    ``media_type_removed``, ``request_property_removed``,
    ``request_property_became_required`` (including a new required property),
    ``response_removed``, ``response_property_removed``, ``enum_narrowed``
    (values removed, or an enum added where there was none),
    ``type_changed`` and, in requests, ``additional_properties_closed``
    (``additionalProperties`` became ``false``).

Non-breaking changes:
    ``endpoint_added``, ``parameter_added``, ``request_body_added``,
    ``media_type_added``, ``request_property_added``, ``response_added``,
    ``response_property_added``, ``enum_widened``,
    ``additional_properties_opened`` and, in responses,
    ``additional_properties_closed``.

The schema subset is ``type``, ``enum``, ``properties``, ``required``,
``items`` and ``additionalProperties``, compared recursively.  Other keywords
(such as ``allOf`` or ``oneOf``) are not compared.  ``readOnly`` properties are
left out of requests and ``writeOnly`` properties out of responses.  Local
``$ref`` pointers are resolved, and recursive schemas are supported.  Paths
are matched by their exact key.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One change to an operation.

    ``location`` names what changed inside the operation, for example
    ``parameter.query.limit``, ``request.body[application/json].user.name`` or
    ``response.200[application/json].tags[]``.  It is empty for endpoints.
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
    """All changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(node: object, what: str) -> Mapping:
    """Return ``node`` as a mapping, treating an absent value as empty."""
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{what} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, what: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{what}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{what}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{what}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, what)


def _schema(document: Mapping, node: object) -> Mapping:
    # OpenAPI 3.1 allows boolean schemas; they declare nothing in the subset.
    if isinstance(node, bool):
        return {}
    return _resolve(document, node, "schema")


def _array(node: object, what: str) -> list:
    if node is None:
        return []
    if not isinstance(node, list):
        raise ValueError(f"{what} must be an array")
    return node


def _types(schema: Mapping) -> list[str]:
    declared = schema.get("type")
    if declared is None:
        return []
    values = declared if isinstance(declared, list) else [declared]
    if not all(isinstance(value, str) for value in values):
        raise ValueError("schema 'type' must be a string or an array of strings")
    return sorted(set(values))


def _enum(schema: Mapping) -> set[str] | None:
    """Return the enum values as canonical JSON text, or ``None`` without one."""
    if "enum" not in schema:
        return None
    values = _array(schema["enum"], "schema 'enum'")
    return {json.dumps(value, sort_keys=True, default=repr) for value in values}


class _Comparison:
    """Collect the changes between a base and a candidate document."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, breaking: bool, location: str, detail: str = "") -> None:
        subject = f"{self.method.upper()} {self.path}"
        if location:
            subject += f" {location}"
        message = f"{subject}: {kind.replace('_', ' ')}{detail}"
        self.changes.append(
            ApiChange(self.path, self.method, location, kind, breaking, message)
        )

    def endpoints(self, document: Mapping) -> dict[tuple[str, str], tuple[Mapping, Mapping]]:
        """Map ``(path, method)`` to the path item and the operation."""
        result: dict[tuple[str, str], tuple[Mapping, Mapping]] = {}
        for path, node in _mapping(document.get("paths"), "'paths'").items():
            if str(path).startswith("x-"):
                continue
            item = _resolve(document, node, f"path item {path!r}")
            for method in HTTP_METHODS:
                if item.get(method) is not None:
                    operation = _mapping(item[method], f"operation {method} {path}")
                    result[(path, method)] = (item, operation)
        return result

    def run(self) -> None:
        old = self.endpoints(self.base)
        new = self.endpoints(self.candidate)
        for key in sorted(old.keys() | new.keys()):
            self.path, self.method = key
            if key not in new:
                self.add("endpoint_removed", True, "")
            elif key not in old:
                self.add("endpoint_added", False, "")
            else:
                self.parameters(old[key], new[key])
                self.request_body(old[key][1], new[key][1])
                self.responses(old[key][1], new[key][1])

    def effective_parameters(
        self, document: Mapping, endpoint: tuple[Mapping, Mapping]
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's own."""
        result: dict[tuple[str, str], Mapping] = {}
        for owner in endpoint:
            for entry in _array(owner.get("parameters"), "'parameters'"):
                parameter = _resolve(document, entry, "parameter")
                name, place = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(place, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(place, name)] = parameter
        return result

    def parameters(
        self, old_endpoint: tuple[Mapping, Mapping], new_endpoint: tuple[Mapping, Mapping]
    ) -> None:
        old = self.effective_parameters(self.base, old_endpoint)
        new = self.effective_parameters(self.candidate, new_endpoint)
        for key in sorted(old.keys() | new.keys()):
            place, name = key
            location = f"parameter.{place}.{name}"
            if key not in new:
                self.add("parameter_removed", True, location)
                continue
            required = place == "path" or new[key].get("required") is True
            was_required = key in old and (place == "path" or old[key].get("required") is True)
            if required and not was_required:
                self.add("parameter_became_required", True, location)
            elif key not in old:
                self.add("parameter_added", False, location)
            if key not in old:
                continue
            if "content" in old[key] or "content" in new[key]:
                self.content(old[key], new[key], location, request=True)
            else:
                self.schema(old[key].get("schema"), new[key].get("schema"), location, True)

    def request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old = _resolve(self.base, old_operation.get("requestBody"), "requestBody")
        new = _resolve(self.candidate, new_operation.get("requestBody"), "requestBody")
        location = "request.body"
        had, has = "requestBody" in old_operation, "requestBody" in new_operation
        if had and not has:
            self.add("request_body_removed", True, location)
            return
        if new.get("required") is True and old.get("required") is not True:
            self.add("request_body_became_required", True, location)
        elif has and not had:
            self.add("request_body_added", False, location)
        if had and has:
            self.content(old, new, location, request=True)

    def responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old = self.status_codes(old_operation)
        new = self.status_codes(new_operation)
        for code in sorted(old.keys() | new.keys()):
            location = f"response.{code}"
            if code not in new:
                self.add("response_removed", True, location)
            elif code not in old:
                self.add("response_added", False, location)
            else:
                self.content(
                    _resolve(self.base, old[code], location),
                    _resolve(self.candidate, new[code], location),
                    location,
                    request=False,
                )

    def status_codes(self, operation: Mapping) -> dict[str, object]:
        responses = _mapping(operation.get("responses"), "'responses'")
        return {
            str(code): node
            for code, node in responses.items()
            if not str(code).startswith("x-")
        }

    def content(self, old_owner: Mapping, new_owner: Mapping, prefix: str, request: bool) -> None:
        old = _mapping(old_owner.get("content"), f"{prefix} 'content'")
        new = _mapping(new_owner.get("content"), f"{prefix} 'content'")
        for media in sorted(old.keys() | new.keys()):
            location = f"{prefix}[{media}]"
            if media not in new:
                self.add("media_type_removed", True, location)
            elif media not in old:
                self.add("media_type_added", False, location)
            else:
                self.schema(
                    _mapping(old[media], location).get("schema"),
                    _mapping(new[media], location).get("schema"),
                    location,
                    request,
                )

    def schema(
        self,
        old_node: object,
        new_node: object,
        location: str,
        request: bool,
        ancestors: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _schema(self.base, old_node)
        new = _schema(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}

        old_types, new_types = _types(old), _types(new)
        if old_types != new_types:
            detail = f" from {old_types} to {new_types}"
            self.add("type_changed", True, location, detail)
        self.enum(old, new, location)
        self.properties(old, new, location, request, ancestors)

        for keyword, suffix in (("items", "[]"), ("additionalProperties", "{}")):
            old_child, new_child = old.get(keyword), new.get(keyword)
            closing = keyword == "additionalProperties"
            if closing and (old_child is False or new_child is False):
                # An absent value, ``true`` and a schema all leave the object open.
                if old_child is not False:
                    self.add("additional_properties_closed", request, location)
                elif new_child is not False:
                    self.add("additional_properties_opened", False, location)
            elif isinstance(old_child, Mapping) or isinstance(new_child, Mapping):
                self.schema(old_child, new_child, location + suffix, request, ancestors)

    def enum(self, old: Mapping, new: Mapping, location: str) -> None:
        old_values, new_values = _enum(old), _enum(new)
        if new_values is None:
            if old_values is not None:
                self.add("enum_widened", False, location, ": enum removed")
            return
        if old_values is None:
            allowed = ", ".join(sorted(new_values))
            self.add("enum_narrowed", True, location, f": restricted to {allowed}")
            return
        if old_values - new_values:
            removed = ", ".join(sorted(old_values - new_values))
            self.add("enum_narrowed", True, location, f": removed {removed}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add("enum_widened", False, location, f": added {added}")

    def visible_properties(
        self, document: Mapping, schema: Mapping, request: bool
    ) -> tuple[dict[str, object], set[str]]:
        """Return the properties and required names that apply to one direction."""
        properties = dict(_mapping(schema.get("properties"), "schema 'properties'"))
        required = set(_array(schema.get("required"), "schema 'required'"))
        hidden = "readOnly" if request else "writeOnly"
        for name, node in list(properties.items()):
            if _schema(document, node).get(hidden) is True:
                del properties[name]
                required.discard(name)
        return properties, required

    def properties(
        self,
        old: Mapping,
        new: Mapping,
        location: str,
        request: bool,
        ancestors: frozenset[tuple[int, int]],
    ) -> None:
        old_properties, old_required = self.visible_properties(self.base, old, request)
        new_properties, new_required = self.visible_properties(self.candidate, new, request)
        side = "request" if request else "response"
        # A request may require a name that it does not describe in 'properties'.
        old_names = set(old_properties) | (old_required if request else set())
        new_names = set(new_properties) | (new_required if request else set())
        for name in sorted(old_names | new_names):
            child = f"{location}.{name}"
            if name not in new_names:
                # Dropping a name that was only in 'required' just relaxes it.
                if name in old_properties:
                    self.add(f"{side}_property_removed", True, child)
                continue
            if request and name in new_required and name not in old_required:
                self.add("request_property_became_required", True, child)
            elif name not in old_names:
                self.add(f"{side}_property_added", False, child)
            if name in old_names:
                self.schema(
                    old_properties.get(name),
                    new_properties.get(name),
                    child,
                    request,
                    ancestors,
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as parsed from JSON or YAML.
        candidate: The proposed document, in the same form.

    Returns:
        The changes, sorted by path, method (in :data:`HTTP_METHODS` order),
        location, kind and message, with ``has_breaking_changes`` set when any
        of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared part of a document is malformed, or a
            ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.run()
    changes = tuple(
        sorted(
            comparison.changes,
            key=lambda change: (
                change.path,
                HTTP_METHODS.index(change.method),
                change.location,
                change.kind,
                change.message,
            ),
        )
    )
    return OpenApiDiff(changes, any(change.breaking for change in changes))
