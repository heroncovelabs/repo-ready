"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as already-parsed dicts) and returns an
:class:`OpenApiDiffReport` with one :class:`ApiChange` per difference and a
``has_breaking_changes`` gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation ``parameters`` (path-level parameters are inherited and may be
  overridden), keyed by ``in`` and ``name``, including their ``required``
  flag and ``schema``;
* the ``requestBody``: its ``required`` flag, media types and schemas;
* ``responses``: status codes, media types and schemas.

Schemas are compared recursively through ``properties`` and ``items``;
local ``$ref`` pointers (``#/components/...``) are resolved.  Whether a
schema change is breaking depends on its direction:

* request schemas (parameters and request bodies) break clients when they
  accept less: a new required property, an optional property becoming
  required, a removed property, a narrowed enum or a changed type;
* response schemas break clients when they promise less: a removed
  property, a property no longer required, a widened enum (clients may
  meet unknown values) or a changed type.

Additive optional fields, new endpoints and new response codes are
non-breaking.  Changes are sorted by path, method, location and kind so the
report depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``method`` is empty for
    path-level records).  ``location`` points inside the operation, e.g.
    ``requestBody/application/json/properties/address/properties/zip``.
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
class OpenApiDiffReport:
    """Sorted changes found by :func:`diff_openapi`."""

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


def _join(location: str, *tokens: str) -> str:
    return "/".join(part for part in (location, *tokens) if part)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(self.path, self.method, location, kind, breaking, message))

    def resolve(self, document: Mapping, schema: object) -> Mapping:
        """Follow local ``$ref`` pointers; unresolvable references yield ``{}``."""
        seen: set[str] = set()
        while isinstance(schema, Mapping) and isinstance(schema.get("$ref"), str):
            ref = schema["$ref"]
            if ref in seen or not ref.startswith("#/"):
                return {}
            seen.add(ref)
            target: object = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                target = target.get(token) if isinstance(target, Mapping) else None
            schema = target
        return schema if isinstance(schema, Mapping) else {}

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = self.base.get("paths") or {}
        candidate_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path, self.method = path, ""
            base_item = base_paths.get(path) or {}
            candidate_item = candidate_paths.get(path) or {}
            for method in HTTP_METHODS:
                base_op, candidate_op = base_item.get(method), candidate_item.get(method)
                if base_op is None and candidate_op is None:
                    continue
                self.method = method.upper()
                if candidate_op is None:
                    self.add("", "endpoint_removed", True, f"{self.method} {path} was removed")
                elif base_op is None:
                    self.add("", "endpoint_added", False, f"{self.method} {path} was added")
                else:
                    self.compare_parameters(base_item, base_op, candidate_item, candidate_op)
                    self.compare_request_body(base_op.get("requestBody"), candidate_op.get("requestBody"))
                    self.compare_responses(base_op.get("responses") or {}, candidate_op.get("responses") or {})

    # -- parameters -----------------------------------------------------------

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = self.resolve(document, raw)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def compare_parameters(
        self, base_item: Mapping, base_op: Mapping, candidate_item: Mapping, candidate_op: Mapping
    ) -> None:
        base_params = self.parameters(self.base, base_item, base_op)
        candidate_params = self.parameters(self.candidate, candidate_item, candidate_op)
        for key in sorted(set(base_params) | set(candidate_params)):
            where, name = key
            location = _join("parameters", where, name)
            before, after = base_params.get(key), candidate_params.get(key)
            was_required = bool(before and before.get("required"))
            is_required = bool(after and after.get("required"))
            if after is None:
                self.add(location, "parameter_removed", True, f"{where} parameter {name!r} was removed")
            elif before is None:
                if is_required:
                    self.add(location, "required_parameter_added", True, f"required {where} parameter {name!r} was added")
                else:
                    self.add(location, "parameter_added", False, f"optional {where} parameter {name!r} was added")
            else:
                if is_required and not was_required:
                    self.add(location, "parameter_became_required", True, f"{where} parameter {name!r} is now required")
                elif was_required and not is_required:
                    self.add(location, "parameter_became_optional", False, f"{where} parameter {name!r} is now optional")
                self.compare_schema(before.get("schema"), after.get("schema"), _join(location, "schema"), request=True)

    # -- request body and responses -------------------------------------------

    def compare_request_body(self, before: object, after: object) -> None:
        if before is None and after is None:
            return
        before = self.resolve(self.base, before) if before is not None else None
        after = self.resolve(self.candidate, after) if after is not None else None
        if after is None:
            self.add("requestBody", "request_body_removed", True, "request body was removed")
            return
        is_required = bool(after.get("required"))
        if before is None:
            if is_required:
                self.add("requestBody", "required_request_body_added", True, "required request body was added")
            else:
                self.add("requestBody", "request_body_added", False, "optional request body was added")
            return
        if is_required and not before.get("required"):
            self.add("requestBody", "request_body_became_required", True, "request body is now required")
        self.compare_content(before.get("content") or {}, after.get("content") or {}, "requestBody", request=True)

    def compare_responses(self, before: Mapping, after: Mapping) -> None:
        # YAML loaders may produce integer status codes; compare them as text.
        before = {str(status): response for status, response in before.items()}
        after = {str(status): response for status, response in after.items()}
        for status in sorted(set(before) | set(after)):
            location = _join("responses", status)
            base_response, candidate_response = before.get(status), after.get(status)
            if candidate_response is None:
                self.add(location, "response_removed", True, f"response {status} was removed")
            elif base_response is None:
                self.add(location, "response_added", False, f"response {status} was added")
            else:
                base_response = self.resolve(self.base, base_response)
                candidate_response = self.resolve(self.candidate, candidate_response)
                self.compare_content(
                    base_response.get("content") or {}, candidate_response.get("content") or {}, location, request=False
                )

    def compare_content(self, before: Mapping, after: Mapping, location: str, *, request: bool) -> None:
        for media_type in sorted(set(before) | set(after)):
            media_location = _join(location, media_type)
            if media_type not in after:
                self.add(media_location, "media_type_removed", True, f"{media_location} was removed")
            elif media_type not in before:
                self.add(media_location, "media_type_added", False, f"{media_location} was added")
            else:
                self.compare_schema(
                    (before[media_type] or {}).get("schema"),
                    (after[media_type] or {}).get("schema"),
                    media_location,
                    request=request,
                )

    # -- schemas --------------------------------------------------------------

    def compare_schema(self, before: object, after: object, location: str, *, request: bool) -> None:
        self.walk_schema(self.resolve(self.base, before), self.resolve(self.candidate, after), location, request, set())

    def walk_schema(self, old: Mapping, new: Mapping, location: str, request: bool, seen: set[tuple[int, int]]) -> None:
        # Guard against recursive schemas reached through $ref cycles.
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        if old.get("type") is not None and new.get("type") is not None and old["type"] != new["type"]:
            self.add(location, "type_changed", True, f"{location} type changed from {old['type']} to {new['type']}")
        self.compare_enum(old.get("enum"), new.get("enum"), location, request)
        self.compare_properties(old, new, location, request, seen)
        if "items" in old and "items" in new:
            self.walk_schema(
                self.resolve(self.base, old["items"]),
                self.resolve(self.candidate, new["items"]),
                _join(location, "items"),
                request,
                seen,
            )

    def compare_enum(self, old: object, new: object, location: str, request: bool) -> None:
        old_values = None if old is None else {_canonical(value) for value in old}
        new_values = None if new is None else {_canonical(value) for value in new}
        if old_values == new_values:
            return
        # A missing enum accepts every value.
        narrowed = new_values is not None and (old_values is None or bool(old_values - new_values))
        widened = old_values is not None and (new_values is None or bool(new_values - old_values))
        if narrowed:
            self.add(location, "enum_narrowed", request, f"{location} enum now allows fewer values")
        if widened:
            self.add(location, "enum_widened", not request, f"{location} enum now allows more values")

    def compare_properties(
        self, old: Mapping, new: Mapping, location: str, request: bool, seen: set[tuple[int, int]]
    ) -> None:
        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _join(location, "properties", name)
            if name not in new_properties:
                self.add(property_location, "property_removed", True, f"{property_location} was removed")
            elif name not in old_properties:
                if request and name in new_required:
                    self.add(property_location, "required_property_added", True, f"required {property_location} was added")
                else:
                    self.add(property_location, "property_added", False, f"optional {property_location} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(property_location, "property_became_required", request, f"{property_location} is now required")
                elif name in old_required and name not in new_required:
                    self.add(
                        property_location, "property_became_optional", not request, f"{property_location} is now optional"
                    )
                self.walk_schema(
                    self.resolve(self.base, old_properties[name]),
                    self.resolve(self.candidate, new_properties[name]),
                    property_location,
                    request,
                    seen,
                )


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        may break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
