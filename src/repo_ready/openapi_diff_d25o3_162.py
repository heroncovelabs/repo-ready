"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding sorted :class:`OpenApiChange` records and a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (operations);
* operation parameters, keyed by ``(in, name)``, with path-level parameters
  merged under operation-level ones;
* ``requestBody`` media types and their schemas;
* ``responses`` status codes and their media-type schemas.

Schemas are compared recursively through ``properties`` and ``items``; local
``$ref`` pointers (``#/...``) are resolved and recursive references are cut.

Direction matters for schemas.  In a request, adding a required field or
removing an enum value breaks existing clients, while adding an optional
field does not.  In a response, removing a property (or making it optional)
breaks clients that read it, while adding a property does not.  Removing an
enum value is treated as breaking in both directions; adding an enum value is
breaking only in responses, where clients may not handle the new value.
Changing a schema ``type`` is always breaking.

Records are sorted by endpoint, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``endpoint`` is ``"METHOD /path"`` (or just ``"/path"`` for path-level
    changes) and ``location`` is a slash-separated position inside it, such
    as ``requestBody/application/json/properties/name``.
    """

    endpoint: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare *base* against *candidate* and return the classified changes."""
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(changes=tuple(sorted(differ.changes)))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, endpoint: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(OpenApiChange(endpoint, location, kind, breaking, message))

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path_item(self, path: str, old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
        for method in HTTP_METHODS:
            endpoint = f"{method.upper()} {path}"
            if method in old and method not in new:
                self.add(endpoint, "", "endpoint_removed", True, f"{endpoint} was removed")
            elif method in new and method not in old:
                self.add(endpoint, "", "endpoint_added", False, f"{endpoint} was added")
            elif method in old:
                old_op = _mapping(old[method])
                new_op = _mapping(new[method])
                self.compare_parameters(
                    endpoint,
                    self.collect_parameters(self.base, old, old_op),
                    self.collect_parameters(self.candidate, new, new_op),
                )
                self.compare_request_body(endpoint, old_op.get("requestBody"), new_op.get("requestBody"))
                self.compare_responses(endpoint, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    # -- parameters -----------------------------------------------------------

    @staticmethod
    def collect_parameters(
        document: Mapping[str, Any], path_item: Mapping[str, Any], operation: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        params: dict[tuple[str, str], Mapping[str, Any]] = {}
        for raw in [*_list(path_item.get("parameters")), *_list(operation.get("parameters"))]:
            param = _resolve(document, raw)
            if "name" in param and "in" in param:
                params[(str(param["in"]), str(param["name"]))] = param
        return params

    def compare_parameters(
        self,
        endpoint: str,
        old: Mapping[tuple[str, str], Mapping[str, Any]],
        new: Mapping[tuple[str, str], Mapping[str, Any]],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters/{key[0]}/{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(endpoint, location, "parameter_removed", True, f"{label} was removed")
                continue
            new_required = _is_required_param(new[key])
            if key not in old:
                if new_required:
                    self.add(endpoint, location, "required_parameter_added", True, f"required {label} was added")
                else:
                    self.add(endpoint, location, "optional_parameter_added", False, f"optional {label} was added")
                continue
            old_required = _is_required_param(old[key])
            if new_required and not old_required:
                self.add(endpoint, location, "parameter_became_required", True, f"{label} became required")
            elif old_required and not new_required:
                self.add(endpoint, location, "parameter_became_optional", False, f"{label} became optional")
            self.compare_schema(
                endpoint,
                f"{location}/schema",
                old[key].get("schema"),
                new[key].get("schema"),
                _REQUEST,
                frozenset(),
            )

    # -- request bodies -------------------------------------------------------

    def compare_request_body(self, endpoint: str, old_raw: Any, new_raw: Any) -> None:
        if old_raw is None and new_raw is None:
            return
        old = _resolve(self.base, old_raw)
        new = _resolve(self.candidate, new_raw)
        if old_raw is None:
            if new.get("required"):
                self.add(endpoint, "requestBody", "required_request_body_added", True, "required request body was added")
            else:
                self.add(endpoint, "requestBody", "optional_request_body_added", False, "optional request body was added")
            return
        if new_raw is None:
            self.add(endpoint, "requestBody", "request_body_removed", True, "request body was removed")
            return
        if new.get("required") and not old.get("required"):
            self.add(endpoint, "requestBody", "request_body_became_required", True, "request body became required")
        self.compare_content(endpoint, "requestBody", _mapping(old.get("content")), _mapping(new.get("content")), _REQUEST)

    # -- responses ------------------------------------------------------------

    def compare_responses(self, endpoint: str, old: Mapping[str, Any], new: Mapping[str, Any]) -> None:
        for status in sorted({str(code) for code in old.keys() | new.keys()}):
            location = f"responses/{status}"
            old_raw = _lookup_status(old, status)
            new_raw = _lookup_status(new, status)
            if new_raw is None:
                self.add(endpoint, location, "response_removed", True, f"response {status} was removed")
            elif old_raw is None:
                self.add(endpoint, location, "response_added", False, f"response {status} was added")
            else:
                self.compare_content(
                    endpoint,
                    location,
                    _mapping(_resolve(self.base, old_raw).get("content")),
                    _mapping(_resolve(self.candidate, new_raw).get("content")),
                    _RESPONSE,
                )

    # -- media types and schemas ----------------------------------------------

    def compare_content(
        self, endpoint: str, prefix: str, old: Mapping[str, Any], new: Mapping[str, Any], direction: str
    ) -> None:
        for media in sorted(old.keys() | new.keys()):
            location = f"{prefix}/{media}"
            if media not in new:
                self.add(endpoint, location, "media_type_removed", True, f"media type {media} was removed")
            elif media not in old:
                self.add(endpoint, location, "media_type_added", False, f"media type {media} was added")
            else:
                self.compare_schema(
                    endpoint,
                    location,
                    _mapping(old[media]).get("schema"),
                    _mapping(new[media]).get("schema"),
                    direction,
                    frozenset(),
                )

    def compare_schema(
        self,
        endpoint: str,
        location: str,
        old_raw: Any,
        new_raw: Any,
        direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        refs = (_ref_of(old_raw), _ref_of(new_raw))
        if refs != ("", "") and refs in seen:
            return
        seen = seen | {refs}
        old = _resolve(self.base, old_raw)
        new = _resolve(self.candidate, new_raw)

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(endpoint, location, "type_changed", True, f"type changed from {old_type!r} to {new_type!r}")
            return

        self.compare_enum(endpoint, location, old, new, direction)
        self.compare_properties(endpoint, location, old, new, direction, seen)
        if "items" in old and "items" in new:
            self.compare_schema(endpoint, f"{location}/items", old["items"], new["items"], direction, seen)

    def compare_enum(
        self, endpoint: str, location: str, old: Mapping[str, Any], new: Mapping[str, Any], direction: str
    ) -> None:
        if "enum" not in old or "enum" not in new:
            return
        old_values = _list(old["enum"])
        new_values = _list(new["enum"])
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self.add(endpoint, location, "enum_narrowed", True, f"enum values removed: {_format_values(removed)}")
        if added:
            self.add(
                endpoint,
                location,
                "enum_widened",
                direction == _RESPONSE,
                f"enum values added: {_format_values(added)}",
            )

    def compare_properties(
        self,
        endpoint: str,
        location: str,
        old: Mapping[str, Any],
        new: Mapping[str, Any],
        direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(_list(old.get("required")))
        new_required = set(_list(new.get("required")))
        is_request = direction == _REQUEST
        for name in sorted(old_props.keys() | new_props.keys()):
            prop_location = f"{location}/properties/{name}"
            if name not in new_props:
                self.add(
                    endpoint,
                    prop_location,
                    "property_removed",
                    not is_request,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in old_props:
                if is_request and name in new_required:
                    self.add(
                        endpoint, prop_location, "required_property_added", True, f"required request property {name!r} was added"
                    )
                else:
                    self.add(endpoint, prop_location, "property_added", False, f"{direction} property {name!r} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(
                        endpoint, prop_location, "property_became_required", is_request, f"{direction} property {name!r} became required"
                    )
                elif name in old_required and name not in new_required:
                    self.add(
                        endpoint,
                        prop_location,
                        "property_became_optional",
                        not is_request,
                        f"{direction} property {name!r} became optional",
                    )
                self.compare_schema(endpoint, prop_location, old_props[name], new_props[name], direction, seen)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _ref_of(value: Any) -> str:
    if isinstance(value, Mapping) and isinstance(value.get("$ref"), str):
        return value["$ref"]
    return ""


def _resolve(document: Mapping[str, Any], value: Any) -> Mapping[str, Any]:
    """Follow local ``$ref`` pointers in *value*; unresolvable refs yield ``{}``."""
    visited: set[str] = set()
    current = _mapping(value)
    while (ref := _ref_of(current)) and ref not in visited:
        visited.add(ref)
        if not ref.startswith("#/"):
            return {}
        target: Any = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            target = _mapping(target).get(part)
        current = _mapping(target)
    return {} if _ref_of(current) else current


def _is_required_param(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or bool(param.get("required"))


def _lookup_status(responses: Mapping[Any, Any], status: str) -> Any:
    # YAML loaders often produce integer status codes; accept both spellings.
    if status in responses:
        return responses[status]
    return responses.get(int(status)) if status.isdigit() else None


def _format_values(values: list[Any]) -> str:
    return ", ".join(sorted(repr(value) for value in values))
