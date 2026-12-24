"""Compare two OpenAPI 3.x documents and classify breaking vs non-breaking changes.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (as already-parsed dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods (operations).
* Parameters, merged from the path item and the operation and keyed by
  ``(in, name)``, including their ``required`` flag and ``schema``.
* ``requestBody`` media types and their schemas.
* ``responses`` status codes, their media types and their schemas.

Schemas are compared recursively through ``properties`` and ``items``; local
``$ref`` pointers (``#/components/...``) are resolved.  Within a schema,
``type`` changes and ``enum`` changes are reported, as are added and removed
properties and changes to ``required``.

A change is *breaking* (see :data:`BREAKING_KINDS`) when a client written
against the base document may fail against the candidate:

``endpoint_removed``
    A path, or an HTTP method of a path, is gone.
``parameter_removed`` / ``parameter_required_added``
    A parameter is gone, or a new or existing parameter is now required.
``request_body_required_added``
    The request body became required.
``request_media_type_removed`` / ``response_media_type_removed``
    A request or response content type is gone.
``request_property_removed`` / ``request_required_added``
    A request schema property is gone, or a request field is newly required.
``response_removed``
    A response status code is gone.
``response_property_removed`` / ``response_required_removed``
    A response property is gone, or is no longer guaranteed to be present.
``enum_narrowed`` / ``type_changed``
    An ``enum`` lost values, or a declared ``type`` changed.

Every other kind (additions of endpoints, optional parameters, optional
request fields, response codes, response properties, and relaxations) is
non-breaking.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of a path item, in specification order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_removed",
        "parameter_required_added",
        "request_body_required_added",
        "request_media_type_removed",
        "request_property_removed",
        "request_required_added",
        "response_removed",
        "response_media_type_removed",
        "response_property_removed",
        "response_required_removed",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``method`` is upper case).
    ``location`` is a dotted position within the operation such as
    ``parameters.query.limit`` or
    ``requestBody.application/json.properties.owner.properties.name``; it is
    empty for whole-endpoint changes.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi` and the gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(location: str, *parts: str) -> str:
    return ".".join(part for part in (location, *parts) if part)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers until a non-reference mapping is reached."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            target = _mapping(target).get(token)
        node = target
    return _mapping(node)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(kind, path, method, location, kind in BREAKING_KINDS, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            base_item = _resolve(self.base, base_paths.get(path))
            candidate_item = _resolve(self.candidate, candidate_paths.get(path))
            for method in HTTP_METHODS:
                in_base, in_candidate = method in base_item, method in candidate_item
                label = method.upper()
                if in_base and not in_candidate:
                    self.add("endpoint_removed", path, label, "", f"{label} {path} was removed")
                elif in_candidate and not in_base:
                    self.add("endpoint_added", path, label, "", f"{label} {path} was added")
                elif in_base:
                    self.compare_operation(path, label, base_item, candidate_item, method)

    def compare_operation(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping, key: str
    ) -> None:
        """Compare the operations stored under ``key`` of both path items."""
        base_operation = _mapping(base_item[key])
        candidate_operation = _mapping(candidate_item[key])
        self.compare_parameters(
            path,
            method,
            self.parameters(self.base, base_item, base_operation),
            self.parameters(self.candidate, candidate_item, candidate_operation),
        )
        self.compare_request_body(
            path,
            method,
            _resolve(self.base, base_operation.get("requestBody")),
            _resolve(self.candidate, candidate_operation.get("requestBody")),
        )
        self.compare_responses(
            path,
            method,
            _mapping(base_operation.get("responses")),
            _mapping(candidate_operation.get("responses")),
        )

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters; the operation wins."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            for raw in source if isinstance(source, list) else ():
                parameter = _resolve(document, raw)
                if "name" in parameter:
                    merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self,
        path: str,
        method: str,
        base: dict[tuple[str, str], Mapping],
        candidate: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = _join("parameters", *key)
            name = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add("parameter_removed", path, method, location, f"{name} was removed")
                continue
            was_required = bool(base.get(key, {}).get("required"))
            is_required = bool(candidate[key].get("required"))
            if key not in base:
                if is_required:
                    self.add("parameter_required_added", path, method, location, f"required {name} was added")
                else:
                    self.add("parameter_added", path, method, location, f"optional {name} was added")
                continue
            if is_required and not was_required:
                self.add("parameter_required_added", path, method, location, f"{name} is now required")
            elif was_required and not is_required:
                self.add("parameter_required_removed", path, method, location, f"{name} is no longer required")
            self.compare_schema(
                path, method, location, base[key].get("schema"), candidate[key].get("schema"), "request", set()
            )

    def compare_request_body(self, path: str, method: str, base: Mapping, candidate: Mapping) -> None:
        if candidate.get("required") and not base.get("required"):
            self.add("request_body_required_added", path, method, "requestBody", "request body is now required")
        self.compare_content(path, method, "requestBody", base, candidate, "request")

    def compare_responses(self, path: str, method: str, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders may produce integer status codes; normalise to strings.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(set(base) | set(candidate)):
            location = _join("responses", status)
            base_response, candidate_response = base.get(status), candidate.get(status)
            if candidate_response is None:
                self.add("response_removed", path, method, location, f"response {status} was removed")
            elif base_response is None:
                self.add("response_added", path, method, location, f"response {status} was added")
            else:
                self.compare_content(
                    path,
                    method,
                    location,
                    _resolve(self.base, base_response),
                    _resolve(self.candidate, candidate_response),
                    "response",
                )

    def compare_content(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = _join(location, media_type)
            if media_type not in candidate_content:
                self.add(
                    f"{direction}_media_type_removed", path, method, media_location,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in base_content:
                self.add(
                    f"{direction}_media_type_added", path, method, media_location,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.compare_schema(
                    path,
                    method,
                    media_location,
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    direction,
                    set(),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_raw: object,
        candidate_raw: object,
        direction: str,
        active: set[tuple[object, object]],
    ) -> None:
        refs = (_mapping(base_raw).get("$ref"), _mapping(candidate_raw).get("$ref"))
        if refs[0] is not None and refs[1] is not None:
            if refs in active:
                return
            active = active | {refs}
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                "type_changed", path, method, location,
                f"{location} type changed from {base_type} to {candidate_type}",
            )

        self.compare_enum(path, method, location, base.get("enum"), candidate.get("enum"))
        self.compare_properties(path, method, location, base, candidate, direction, active)

        base_items, candidate_items = base.get("items"), candidate.get("items")
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            self.compare_schema(
                path, method, _join(location, "items"), base_items, candidate_items, direction, active
            )

    def compare_enum(self, path: str, method: str, location: str, base: object, candidate: object) -> None:
        if not isinstance(base, list) and not isinstance(candidate, list):
            return
        if not isinstance(candidate, list):
            self.add("enum_widened", path, method, location, f"{location} is no longer restricted to an enum")
            return
        if not isinstance(base, list):
            self.add("enum_narrowed", path, method, location, f"{location} is now restricted to an enum")
            return
        base_values = {_canonical(value) for value in base}
        candidate_values = {_canonical(value) for value in candidate}
        if base_values - candidate_values:
            removed = ", ".join(sorted(base_values - candidate_values))
            self.add("enum_narrowed", path, method, location, f"{location} enum dropped {removed}")
        if candidate_values - base_values:
            added = ", ".join(sorted(candidate_values - base_values))
            self.add("enum_widened", path, method, location, f"{location} enum added {added}")

    def compare_properties(
        self,
        path: str,
        method: str,
        location: str,
        base: Mapping,
        candidate: Mapping,
        direction: str,
        active: set[tuple[object, object]],
    ) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())

        for name in sorted(set(base_properties) | set(candidate_properties)):
            property_location = _join(location, "properties", name)
            if name not in candidate_properties:
                self.add(
                    f"{direction}_property_removed", path, method, property_location,
                    f"{direction} property {property_location} was removed",
                )
                continue
            if name not in base_properties:
                self.add(
                    f"{direction}_property_added", path, method, property_location,
                    f"{direction} property {property_location} was added",
                )
            else:
                self.compare_schema(
                    path, method, property_location, base_properties[name], candidate_properties[name],
                    direction, active,
                )
            if name in candidate_required and name not in base_required:
                self.add(
                    f"{direction}_required_added", path, method, property_location,
                    f"{direction} property {property_location} is now required",
                )
            elif name in base_required and name not in candidate_required and name in base_properties:
                self.add(
                    f"{direction}_required_removed", path, method, property_location,
                    f"{direction} property {property_location} is no longer required",
                )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` OpenAPI document.

    Args:
        base: The currently published OpenAPI 3.x document, as a parsed dict.
        candidate: The proposed OpenAPI 3.x document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiffReport(changes, any(change.breaking for change in changes))
