"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of the
base and candidate documents -- paths, HTTP methods, parameters, JSON request
body schemas and response status codes with their schemas -- and returns an
:class:`OpenApiDiff` holding one :class:`Change` per difference.

Breaking changes:

``endpoint_removed``
    A path + method pair the base declares and the candidate does not.
``required_parameter_added``
    A parameter that is required now and was absent or optional before.
``request_field_required``
    A request schema property that is required now and was absent or
    optional before.
``enum_narrowed``
    An ``enum`` that lost values.
``type_changed``
    A schema whose ``type`` differs.
``response_status_removed``
    A response status code the base declares and the candidate does not.
``response_property_removed``
    A response schema property the base declares and the candidate does not.

Non-breaking changes: ``endpoint_added``, ``optional_parameter_added``,
``request_field_added`` (optional), ``request_field_removed``,
``enum_widened``, ``response_status_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved and recursive schemas are visited once
per branch.  Changes are sorted by path, method, location and kind, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["BREAKING", "NON_BREAKING", "HTTP_METHODS", "Change", "OpenApiDiff", "diff_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``location`` names the changed element inside the operation, for example
    ``request.body[application/json].address.city`` or ``response[200]``; it
    is empty for endpoint-level changes.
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

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return bool(self.breaking_changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, severity, message))

    @staticmethod
    def resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
        """Follow local ``$ref`` pointers; return the target and the last ref."""
        ref = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/"):
                raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"circular $ref {ref!r}")
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"unresolved $ref {ref!r}")
                node = node[token]
        return _mapping(node), ref

    def run(self) -> list[Change]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path = path
            old_item = _mapping(old_paths.get(path))
            new_item = _mapping(new_paths.get(path))
            for method in HTTP_METHODS:
                self.method = method
                route = f"{method.upper()} {path}"
                if method in old_item and method not in new_item:
                    self.add("", "endpoint_removed", BREAKING, f"{route} was removed")
                elif method in new_item and method not in old_item:
                    self.add("", "endpoint_added", NON_BREAKING, f"{route} was added")
                elif method in old_item:
                    self.operation(old_item, new_item, method)
        return sorted(self.changes)

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), _mapping(item[method]).get("parameters")):
            for entry in declared or ():
                parameter, _ = self.resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def operation(self, old_item: Mapping, new_item: Mapping, method: str) -> None:
        old_parameters = self.parameters(self.base, old_item, method)
        new_parameters = self.parameters(self.candidate, new_item, method)
        for key in sorted(new_parameters):
            location, name = key
            where = f"parameter[{location}:{name}]"
            new = new_parameters[key]
            old = old_parameters.get(key)
            required = location == "path" or new.get("required") is True
            was_required = old is not None and (location == "path" or old.get("required") is True)
            if required and not was_required:
                self.add(where, "required_parameter_added", BREAKING,
                         f"{location} parameter {name!r} is now required")
            elif old is None:
                self.add(where, "optional_parameter_added", NON_BREAKING,
                         f"optional {location} parameter {name!r} was added")
            if old is not None:
                self.schema(old.get("schema"), new.get("schema"), where, True, frozenset())

        old_operation = _mapping(old_item[method])
        new_operation = _mapping(new_item[method])
        old_body, _ = self.resolve(self.base, old_operation.get("requestBody"))
        new_body, _ = self.resolve(self.candidate, new_operation.get("requestBody"))
        self.content(old_body, new_body, "request.body", True)
        self.responses(_mapping(old_operation.get("responses")),
                       _mapping(new_operation.get("responses")))

    def responses(self, old_responses: Mapping, new_responses: Mapping) -> None:
        old_codes = {str(code): response for code, response in old_responses.items()}
        new_codes = {str(code): response for code, response in new_responses.items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            where = f"response[{code}]"
            if code not in new_codes:
                self.add(where, "response_status_removed", BREAKING,
                         f"response status {code} was removed")
            elif code not in old_codes:
                self.add(where, "response_status_added", NON_BREAKING,
                         f"response status {code} was added")
            else:
                old, _ = self.resolve(self.base, old_codes[code])
                new, _ = self.resolve(self.candidate, new_codes[code])
                self.content(old, new, f"{where}.body", False)

    def content(self, old: Mapping, new: Mapping, where: str, request: bool) -> None:
        old_media = _mapping(old.get("content"))
        new_media = _mapping(new.get("content"))
        for media_type in sorted(old_media.keys() & new_media.keys()):
            self.schema(
                _mapping(old_media[media_type]).get("schema"),
                _mapping(new_media[media_type]).get("schema"),
                f"{where}[{media_type}]",
                request,
                frozenset(),
            )

    def schema(self, old_node: object, new_node: object, where: str, request: bool,
               seen: frozenset) -> None:
        old, old_ref = self.resolve(self.base, old_node)
        new, new_ref = self.resolve(self.candidate, new_node)
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(where, "type_changed", BREAKING,
                     f"{where} type changed from {old_type!r} to {new_type!r}")
            return

        if isinstance(old.get("enum"), list) and isinstance(new.get("enum"), list):
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.add(where, "enum_narrowed", BREAKING,
                         f"{where} enum no longer allows {sorted(map(repr, removed))}")
            if added:
                self.add(where, "enum_widened", NON_BREAKING,
                         f"{where} enum now also allows {sorted(map(repr, added))}")

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            if name not in new_properties:
                if request:
                    self.add(field, "request_field_removed", NON_BREAKING,
                             f"request field {field} was removed")
                else:
                    self.add(field, "response_property_removed", BREAKING,
                             f"response property {field} was removed")
                continue
            if request and name in new_required and (
                name not in old_properties or name not in old_required
            ):
                self.add(field, "request_field_required", BREAKING,
                         f"request field {field} is now required")
            elif name not in old_properties:
                if request:
                    self.add(field, "request_field_added", NON_BREAKING,
                             f"optional request field {field} was added")
                else:
                    self.add(field, "response_property_added", NON_BREAKING,
                             f"response property {field} was added")
            if name in old_properties:
                self.schema(old_properties[name], new_properties[name], field, request, seen)

        if "items" in old and "items" in new:
            self.schema(old["items"], new["items"], f"{where}[]", request, seen)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` with changes sorted by path, method, location
        and kind, and ``has_breaking_changes`` set when any is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).run()))
