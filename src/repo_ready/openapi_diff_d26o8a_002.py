"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request bodies and response status
codes -- and returns an :class:`OpenApiDiff` holding one :class:`Change` per
difference plus a ``has_breaking_changes`` gate verdict.

Breaking changes:

* a removed path, method, response status code or media type;
* a parameter that is newly required (added as required, or made required);
* a request body or request field that is newly required;
* a narrowed enum (values removed, or an enum added to an unrestricted field);
* a changed schema ``type``;
* a removed response property.

Non-breaking changes are the additive ones: new paths, methods, status codes,
optional parameters, optional request fields, response properties and enum
values, plus relaxations such as removed request fields or parameters.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved and recursive schemas are visited once.
Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["BREAKING", "NON_BREAKING", "Change", "OpenApiDiff", "diff_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the parameter, body or schema field affected,
    for example ``requestBody[application/json].address.zip``; it is ``""``
    for path and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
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
    return node


def _mapping(document: Mapping, node: object) -> Mapping:
    node = _resolve(document, node)
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(Change(path, method, location, kind, severity, message))

    def diff(self) -> OpenApiDiff:
        old_paths = _mapping(self.base, self.base.get("paths"))
        new_paths = _mapping(self.candidate, self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path(
                    path,
                    _mapping(self.base, old_paths[path]),
                    _mapping(self.candidate, new_paths[path]),
                )
        return OpenApiDiff(tuple(sorted(self.changes)))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "method_removed", True, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "method_added", False, f"{route} was added")
            elif method in old_item:
                old_op = _mapping(self.base, old_item[method])
                new_op = _mapping(self.candidate, new_item[method])
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(
                    path,
                    method,
                    _mapping(self.base, old_op.get("requestBody")),
                    _mapping(self.candidate, new_op.get("requestBody")),
                )
                self.diff_responses(
                    path,
                    method,
                    _mapping(self.base, old_op.get("responses")),
                    _mapping(self.candidate, new_op.get("responses")),
                )

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
        """Map ``in.name`` of each effective parameter to whether it is required."""
        result: dict[str, bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or []:
                parameter = _mapping(document, entry)
                location = parameter.get("in")
                key = f"{location}.{parameter.get('name')}"
                result[key] = location == "path" or parameter.get("required") is True
        return result

    def diff_parameters(
        self, path: str, method: str, old: dict[str, bool], new: dict[str, bool]
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters.{key}"
            if key not in new:
                self.add(path, method, location, "parameter_removed", False,
                         f"parameter {key} was removed")
            elif key not in old:
                if new[key]:
                    self.add(path, method, location, "required_parameter_added", True,
                             f"required parameter {key} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False,
                             f"optional parameter {key} was added")
            elif new[key] and not old[key]:
                self.add(path, method, location, "parameter_became_required", True,
                         f"parameter {key} became required")

    def diff_request_body(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        if new.get("required") is True and old.get("required") is not True:
            self.add(path, method, "requestBody", "request_body_required", True,
                     "request body became required")
        self.diff_content(path, method, "requestBody", old, new, "request")

    def diff_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in sorted(old_codes.keys() | new_codes.keys()):
            location = f"responses.{code}"
            if code not in new_codes:
                self.add(path, method, location, "response_removed", True,
                         f"response {code} was removed")
            elif code not in old_codes:
                self.add(path, method, location, "response_added", False,
                         f"response {code} was added")
            else:
                self.diff_content(
                    path,
                    method,
                    location,
                    _mapping(self.base, old_codes[code]),
                    _mapping(self.candidate, new_codes[code]),
                    "response",
                )

    def diff_content(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        old_content = _mapping(self.base, old.get("content"))
        new_content = _mapping(self.candidate, new.get("content"))
        for media_type in sorted(old_content):
            media_location = f"{location}[{media_type}]"
            if media_type not in new_content:
                self.add(path, method, media_location, "media_type_removed", True,
                         f"{direction} media type {media_type} was removed")
                continue
            self.diff_schema(
                path,
                method,
                media_location,
                _mapping(self.base, old_content[media_type]).get("schema"),
                _mapping(self.candidate, new_content[media_type]).get("schema"),
                direction,
                set(),
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_schema: object,
        new_schema: object,
        direction: str,
        seen: set[tuple[int, int]],
    ) -> None:
        old = _mapping(self.base, old_schema)
        new = _mapping(self.candidate, new_schema)
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}

        if old.get("type") != new.get("type"):
            self.add(path, method, location, "type_changed", True,
                     f"{direction} type at {location} changed from "
                     f"{old.get('type')!r} to {new.get('type')!r}")
            return

        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"), direction)

        old_properties = _mapping(self.base, old.get("properties"))
        new_properties = _mapping(self.candidate, new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{location}.{name}"
            newly_required = (
                direction == "request" and name in new_required and name not in old_required
            )
            if name not in new_properties:
                self.add(path, method, field, "property_removed", direction == "response",
                         f"{direction} property {field} was removed")
            elif name not in old_properties:
                if newly_required:
                    self.add(path, method, field, "required_property_added", True,
                             f"required request property {field} was added")
                else:
                    self.add(path, method, field, "optional_property_added", False,
                             f"optional {direction} property {field} was added")
            else:
                if newly_required:
                    self.add(path, method, field, "property_became_required", True,
                             f"request property {field} became required")
                self.diff_schema(path, method, field, old_properties[name],
                                 new_properties[name], direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}[]", old["items"], new["items"],
                             direction, seen)

    def diff_enum(
        self, path: str, method: str, location: str, old: object, new: object, direction: str
    ) -> None:
        if old is None and new is None:
            return
        if old is None:
            self.add(path, method, location, "enum_narrowed", True,
                     f"{direction} field {location} was restricted to an enum")
            return
        if new is None:
            self.add(path, method, location, "enum_widened", False,
                     f"{direction} field {location} is no longer restricted to an enum")
            return
        removed = sorted(repr(value) for value in old if value not in new)
        added = sorted(repr(value) for value in new if value not in old)
        if removed:
            self.add(path, method, location, "enum_narrowed", True,
                     f"{direction} enum at {location} lost {', '.join(removed)}")
        if added:
            self.add(path, method, location, "enum_widened", False,
                     f"{direction} enum at {location} gained {', '.join(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` with the changes sorted by path, method,
        location and kind; its ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).diff()
