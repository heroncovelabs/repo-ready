"""Compare two OpenAPI 3.x documents and classify API changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already-parsed dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference and a ``has_breaking_changes``
gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and the HTTP methods (operations) under each path;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``), their ``required`` flag and their schema;
* whether the request body is required, and the request body schema of every
  media type present on both sides;
* response status codes, and the response schema of every media type present
  on both sides.

Schemas are compared recursively through ``properties`` and ``items``; local
``$ref`` pointers (``#/...``) are resolved against their own document, and
recursive schemas are visited once per pair of references.  Combinators
(``allOf``, ``oneOf``, ...) are not interpreted.

Every change kind has a fixed classification; the kinds in
:data:`BREAKING_KINDS` break existing clients:

* removed paths, operations, parameters and response status codes;
* parameters, request bodies and request properties that are newly required;
* narrowed enums (values dropped, or an enum introduced) and changed types;
* response properties that were removed or became optional.

Additions of optional parameters and properties, new paths, operations and
status codes, widened enums and relaxed ``required`` flags are non-breaking.

Changes are sorted by endpoint, location and kind, so the result depends only
on the documents' contents.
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

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_added_required",
        "parameter_became_required",
        "request_body_became_required",
        "request_property_added_required",
        "request_property_became_required",
        "response_removed",
        "response_property_removed",
        "response_property_became_optional",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``endpoint`` is ``"METHOD /path"`` (or just the path for whole-path
    changes) and ``location`` names the element inside it, such as
    ``parameters.query.limit``, ``request.application/json.address.city`` or
    ``responses.200.application/json.items[].id``.
    """

    kind: str
    breaking: bool
    endpoint: str
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _resolve(spec: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; unresolvable references yield ``{}``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            node = node.get(token) if isinstance(node, Mapping) else None
    return node if isinstance(node, Mapping) else {}


def _parameters(spec: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
        parameter = _resolve(spec, raw)
        if "in" in parameter and "name" in parameter:
            merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return merged


def _content(spec: Mapping, holder: object) -> Mapping:
    return _resolve(spec, holder).get("content") or {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, endpoint: str, location: str, message: str) -> None:
        prefix = f"{endpoint} {location}".strip()
        self.changes.append(ApiChange(kind, kind in BREAKING_KINDS, endpoint, location, f"{prefix}: {message}"))

    def diff(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.add("path_removed", path, "", "path was removed")
            elif path not in base_paths:
                self.add("path_added", path, "", "path was added")
            else:
                self.diff_path(path, _resolve(self.base, base_paths[path]), _resolve(self.candidate, candidate_paths[path]))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            endpoint = f"{method.upper()} {path}"
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.add("operation_removed", endpoint, "", "operation was removed")
            elif old_operation is None:
                self.add("operation_added", endpoint, "", "operation was added")
            else:
                self.diff_parameters(
                    endpoint,
                    _parameters(self.base, old_item, old_operation),
                    _parameters(self.candidate, new_item, new_operation),
                )
                self.diff_request_body(endpoint, old_operation, new_operation)
                self.diff_responses(endpoint, old_operation, new_operation)

    def diff_parameters(
        self, endpoint: str, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(old) | set(new)):
            location = "parameters.{}.{}".format(*key)
            old_parameter, new_parameter = old.get(key), new.get(key)
            if new_parameter is None:
                self.add("parameter_removed", endpoint, location, "parameter was removed")
            elif old_parameter is None:
                if new_parameter.get("required"):
                    self.add("parameter_added_required", endpoint, location, "required parameter was added")
                else:
                    self.add("parameter_added_optional", endpoint, location, "optional parameter was added")
            else:
                was_required, is_required = bool(old_parameter.get("required")), bool(new_parameter.get("required"))
                if is_required and not was_required:
                    self.add("parameter_became_required", endpoint, location, "parameter is now required")
                elif was_required and not is_required:
                    self.add("parameter_became_optional", endpoint, location, "parameter is no longer required")
                self.compare_schema(
                    old_parameter.get("schema"), new_parameter.get("schema"), endpoint, location, "request"
                )

    def diff_request_body(self, endpoint: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_body = _resolve(self.base, old_operation.get("requestBody"))
        new_body = _resolve(self.candidate, new_operation.get("requestBody"))
        if new_body.get("required") and not old_body.get("required"):
            self.add("request_body_became_required", endpoint, "request", "request body is now required")
        self.diff_content(endpoint, "request", old_body.get("content") or {}, new_body.get("content") or {}, "request")

    def diff_responses(self, endpoint: str, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = {str(status): response for status, response in (old_operation.get("responses") or {}).items()}
        new_responses = {str(status): response for status, response in (new_operation.get("responses") or {}).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = f"responses.{status}"
            if status not in new_responses:
                self.add("response_removed", endpoint, location, "response status was removed")
            elif status not in old_responses:
                self.add("response_added", endpoint, location, "response status was added")
            else:
                self.diff_content(
                    endpoint,
                    location,
                    _content(self.base, old_responses[status]),
                    _content(self.candidate, new_responses[status]),
                    "response",
                )

    def diff_content(self, endpoint: str, location: str, old: Mapping, new: Mapping, direction: str) -> None:
        for media_type in sorted(set(old) & set(new)):
            self.compare_schema(
                (old[media_type] or {}).get("schema"),
                (new[media_type] or {}).get("schema"),
                endpoint,
                f"{location}.{media_type}",
                direction,
            )

    def compare_schema(
        self,
        old: object,
        new: object,
        endpoint: str,
        location: str,
        direction: str,
        seen: frozenset[tuple[object, object]] = frozenset(),
    ) -> None:
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        refs = (old.get("$ref"), new.get("$ref"))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old, new = _resolve(self.base, old), _resolve(self.candidate, new)

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add("type_changed", endpoint, location, f"type changed from {old_type} to {new_type}")
        self.compare_enum(old.get("enum"), new.get("enum"), endpoint, location)
        self.compare_properties(old, new, endpoint, location, direction, seen)
        self.compare_schema(old.get("items"), new.get("items"), endpoint, f"{location}[]", direction, seen)

    def compare_enum(self, old_enum: object, new_enum: object, endpoint: str, location: str) -> None:
        if old_enum is None and new_enum is None:
            return
        if new_enum is None:
            self.add("enum_widened", endpoint, location, "enum restriction was removed")
            return
        if old_enum is None:
            self.add("enum_narrowed", endpoint, location, "enum restriction was introduced")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            self.add("enum_narrowed", endpoint, location, f"enum dropped {', '.join(sorted(old_values - new_values))}")
        if new_values - old_values:
            self.add("enum_widened", endpoint, location, f"enum added {', '.join(sorted(new_values - old_values))}")

    def compare_properties(
        self,
        old: Mapping,
        new: Mapping,
        endpoint: str,
        location: str,
        direction: str,
        seen: frozenset[tuple[object, object]],
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = f"{location}.{name}"
            if name not in new_properties:
                self.add(f"{direction}_property_removed", endpoint, property_location, "property was removed")
                continue
            if name not in old_properties:
                requirement = "required" if name in new_required else "optional"
                self.add(
                    f"{direction}_property_added_{requirement}",
                    endpoint,
                    property_location,
                    f"{requirement} property was added",
                )
                continue
            if name in new_required and name not in old_required:
                self.add(f"{direction}_property_became_required", endpoint, property_location, "property is now required")
            elif name in old_required and name not in new_required:
                self.add(
                    f"{direction}_property_became_optional", endpoint, property_location, "property is no longer required"
                )
            self.compare_schema(
                old_properties[name], new_properties[name], endpoint, property_location, direction, seen
            )


def _sort_key(change: ApiChange) -> tuple[str, str, str]:
    return (change.endpoint, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by endpoint, location and kind
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
