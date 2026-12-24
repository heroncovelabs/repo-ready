"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and
a ``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` -- removed paths and removed HTTP methods are breaking, added
  ones are not.
* ``parameters`` -- path-level and operation-level parameters, keyed by
  ``in`` and ``name``.  Removing a parameter, adding a required one or making
  an existing one required is breaking; parameter schemas are compared like
  request schemas.
* ``requestBody`` -- the body becoming required and removed media types are
  breaking.  Schemas of kept media types are compared field by field: a new
  required field, a field becoming required, a removed field, a changed
  ``type`` and a narrowed ``enum`` are breaking; a new optional field, a
  field becoming optional and a widened ``enum`` are not.
* ``responses`` -- removed status codes and removed media types are
  breaking.  In kept response schemas a removed field, a changed ``type``
  and a narrowed ``enum`` are breaking; a new field is not.

Schema comparison recurses into ``properties`` and ``items`` and follows
local ``$ref`` pointers such as ``#/components/schemas/Pet``; recursive
references are compared once.  Field locations use ``$`` for the schema
root, ``.name`` for properties and ``[]`` for array items, e.g.
``request application/json $.owner.tags[]``.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_removed",
    "required_parameter_added",
    "optional_parameter_added",
    "parameter_became_required",
    "parameter_became_optional",
    "request_body_became_required",
    "request_body_became_optional",
    "request_media_type_removed",
    "request_media_type_added",
    "response_removed",
    "response_added",
    "response_media_type_removed",
    "response_media_type_added",
    "request_field_removed",
    "required_field_added",
    "optional_field_added",
    "field_became_required",
    "field_became_optional",
    "response_field_removed",
    "response_field_added",
    "type_changed",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that may break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "request_media_type_removed",
        "response_removed",
        "response_media_type_removed",
        "request_field_removed",
        "required_field_added",
        "field_became_required",
        "response_field_removed",
        "type_changed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the upper-case HTTP method, empty for path-level changes.
    ``location`` names the part of the operation involved, such as
    ``parameter query:limit`` or ``response 200 application/json $.id``;
    it is empty for path and operation changes.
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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _deref(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in visited:
            return {}, ref
        visited.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node), ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(kind, path, method, location, kind in BREAKING_KINDS, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add("path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add("path_added", path, "", "", f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.compare_path(path, _deref(self.base, old_paths[path])[0], _deref(self.candidate, new_paths[path])[0])

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for name in HTTP_METHODS:
            method = name.upper()
            if name in old_item and name not in new_item:
                self.add("operation_removed", path, method, "", f"{method} {path} was removed")
            elif name in new_item and name not in old_item:
                self.add("operation_added", path, method, "", f"{method} {path} was added")
            elif name in old_item:
                where = (path, method)
                old_operation, new_operation = _mapping(old_item[name]), _mapping(new_item[name])
                self.compare_parameters(
                    where,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request_body(where, old_operation.get("requestBody"), new_operation.get("requestBody"))
                self.compare_responses(where, old_operation.get("responses"), new_operation.get("responses"))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
        """Merge path-level and operation-level parameters by ``in:name``."""
        merged: dict[str, Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _deref(document, raw)[0]
            if "name" in parameter:
                merged[f"{parameter.get('in', '')}:{parameter['name']}"] = parameter
        return merged

    def compare_parameters(self, where: tuple[str, str], old: dict[str, Mapping], new: dict[str, Mapping]) -> None:
        path, method = where
        for key in sorted(set(old) | set(new)):
            location = f"parameter {key}"
            if key not in new:
                self.add("parameter_removed", path, method, location, f"{method} {path} {location} was removed")
                continue
            required = new[key].get("required") is True
            if key not in old:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                self.add(kind, path, method, location, f"{method} {path} {location} was added")
                continue
            was_required = old[key].get("required") is True
            if required and not was_required:
                self.add("parameter_became_required", path, method, location, f"{method} {path} {location} is now required")
            elif was_required and not required:
                self.add("parameter_became_optional", path, method, location, f"{method} {path} {location} is no longer required")
            self.compare_schema(where, location, "request", old[key].get("schema"), new[key].get("schema"), "$", frozenset())

    def compare_request_body(self, where: tuple[str, str], old_raw: object, new_raw: object) -> None:
        path, method = where
        old, new = _deref(self.base, old_raw)[0], _deref(self.candidate, new_raw)[0]
        required, was_required = new.get("required") is True, old.get("required") is True
        if required and not was_required:
            self.add("request_body_became_required", path, method, "request", f"{method} {path} request body is now required")
        elif was_required and not required:
            self.add("request_body_became_optional", path, method, "request", f"{method} {path} request body is no longer required")
        self.compare_content(where, "request", _mapping(old.get("content")), _mapping(new.get("content")))

    def compare_responses(self, where: tuple[str, str], old_raw: object, new_raw: object) -> None:
        path, method = where
        old, new = _mapping(old_raw), _mapping(new_raw)
        for status in sorted(set(map(str, old)) | set(map(str, new))):
            location = f"response {status}"
            old_response = next((value for key, value in old.items() if str(key) == status), None)
            new_response = next((value for key, value in new.items() if str(key) == status), None)
            if new_response is None:
                self.add("response_removed", path, method, location, f"{method} {path} {location} was removed")
            elif old_response is None:
                self.add("response_added", path, method, location, f"{method} {path} {location} was added")
            else:
                self.compare_content(
                    where,
                    location,
                    _mapping(_deref(self.base, old_response)[0].get("content")),
                    _mapping(_deref(self.candidate, new_response)[0].get("content")),
                )

    def compare_content(self, where: tuple[str, str], prefix: str, old: Mapping, new: Mapping) -> None:
        path, method = where
        side = "request" if prefix == "request" else "response"
        for media_type in sorted(set(old) | set(new)):
            location = f"{prefix} {media_type}"
            if media_type not in new:
                self.add(f"{side}_media_type_removed", path, method, location, f"{method} {path} {location} was removed")
            elif media_type not in old:
                self.add(f"{side}_media_type_added", path, method, location, f"{method} {path} {location} was added")
            else:
                old_schema = _mapping(old[media_type]).get("schema")
                new_schema = _mapping(new[media_type]).get("schema")
                self.compare_schema(where, location, side, old_schema, new_schema, "$", frozenset())

    def compare_schema(
        self,
        where: tuple[str, str],
        prefix: str,
        side: str,
        old_raw: object,
        new_raw: object,
        field: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _deref(self.base, old_raw)
        new, new_ref = _deref(self.candidate, new_raw)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        path, method = where
        location = f"{prefix} {field}"
        subject = f"{method} {path} {location}"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add("type_changed", path, method, location, f"{subject} type changed from {old_type} to {new_type}")

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is not None or new_enum is not None:
            old_values = {_canonical(value) for value in old_enum or ()}
            new_values = {_canonical(value) for value in new_enum or ()}
            if new_enum is not None and (old_enum is None or old_values - new_values):
                dropped = ", ".join(sorted(old_values - new_values)) or "unrestricted values"
                self.add("enum_narrowed", path, method, location, f"{subject} enum dropped {dropped}")
            if old_enum is not None and (new_enum is None or new_values - old_values):
                self.add("enum_widened", path, method, location, f"{subject} enum now accepts more values")

        self.compare_properties(where, prefix, side, old, new, field, seen)
        if "items" in old and "items" in new:
            self.compare_schema(where, prefix, side, old["items"], new["items"], f"{field}[]", seen)

    def compare_properties(
        self,
        where: tuple[str, str],
        prefix: str,
        side: str,
        old: Mapping,
        new: Mapping,
        field: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        path, method = where
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            child = f"{field}.{name}"
            location = f"{prefix} {child}"
            subject = f"{method} {path} {location}"
            if name not in new_properties:
                self.add(f"{side}_field_removed", path, method, location, f"{subject} was removed")
                continue
            if name not in old_properties:
                if side == "response":
                    self.add("response_field_added", path, method, location, f"{subject} was added")
                elif name in new_required:
                    self.add("required_field_added", path, method, location, f"{subject} was added as required")
                else:
                    self.add("optional_field_added", path, method, location, f"{subject} was added as optional")
                continue
            if side == "request" and name in new_required and name not in old_required:
                self.add("field_became_required", path, method, location, f"{subject} is now required")
            elif side == "request" and name in old_required and name not in new_required:
                self.add("field_became_optional", path, method, location, f"{subject} is no longer required")
            self.compare_schema(where, prefix, side, old_properties[name], new_properties[name], child, seen)


def _sort_key(change: ApiChange) -> tuple:
    method_order = HTTP_METHODS.index(change.method.lower()) if change.method else -1
    return (change.path, method_order, change.location, _KIND_ORDER[change.kind])


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, HTTP method, location
        and kind, and whose ``has_breaking_changes`` is ``True`` when any
        change may break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
