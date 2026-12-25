"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP operations (``get``, ``put``, ``post``, ...).
  Removing a path or an operation is breaking; adding one is not.
* ``parameters`` of the path item and the operation, keyed by ``in`` and
  ``name`` (operation parameters override path-level ones).  Removing a
  parameter, adding a required one or making an existing one required is
  breaking; adding an optional one or making one optional is not.
* ``requestBody``: removing it, adding a required one, making it required or
  dropping a media type is breaking.  Its schemas are compared as requests.
* ``responses``: removing a status code or a media type is breaking; adding
  one is not.  Their schemas are compared as responses.

Schemas are compared recursively through ``properties`` and ``items``:

* A removed property is breaking.
* An added property is breaking only in a request schema that also lists it
  in ``required``; additive optional fields are non-breaking.
* In request schemas, a kept property joining ``required`` is breaking and one
  leaving it is not.  ``required`` is not compared in response schemas.
* A changed ``type`` is breaking.
* An ``enum`` that lost values (or was introduced) is narrowed and breaking;
  one that gained values (or was dropped) is widened and non-breaking.

Local ``$ref`` pointers (``#/components/...``) are resolved against their own
document; other references are compared as written.  Recursive schemas are
walked once per pair of references.

Changes are sorted by path, method, location, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys of a path item, in specification order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``path`` is the URL template such as ``/pets/{id}`` and ``method`` the
    upper-case HTTP method, empty for path-level changes.  ``location`` points
    inside the operation, for example ``parameters/query/limit`` or
    ``responses/200/application/json/properties/id``; it is empty for
    path and operation additions and removals.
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


def _join(location: str, *parts: str) -> str:
    return "/".join(part for part in (location, *parts) if part)


def _deref(spec: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers in ``node`` until a concrete value."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return node
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        target: object = spec
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _mapping(spec: Mapping, node: object) -> Mapping:
    resolved = _deref(spec, node)
    return resolved if isinstance(resolved, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self._active_refs: set[tuple[object, object]] = set()

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method.upper(), location, kind, breaking, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base, self.base.get("paths"))
        candidate_paths = _mapping(self.candidate, self.candidate.get("paths"))
        for path in sorted(set(base_paths) - set(candidate_paths)):
            self.add(path, "", "", "endpoint_removed", True, f"path {path} was removed")
        for path in sorted(set(candidate_paths) - set(base_paths)):
            self.add(path, "", "", "endpoint_added", False, f"path {path} was added")
        for path in sorted(set(base_paths) & set(candidate_paths)):
            self.compare_path_item(
                path, _mapping(self.base, base_paths[path]), _mapping(self.candidate, candidate_paths[path])
            )

    def compare_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            if in_base and not in_candidate:
                self.add(path, method, "", "operation_removed", True, f"{method.upper()} {path} was removed")
            elif in_candidate and not in_base:
                self.add(path, method, "", "operation_added", False, f"{method.upper()} {path} was added")
            elif in_base:
                base_operation = _mapping(self.base, base_item[method])
                candidate_operation = _mapping(self.candidate, candidate_item[method])
                self.compare_parameters(
                    path,
                    method,
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.compare_request_body(
                    path, method, base_operation.get("requestBody"), candidate_operation.get("requestBody")
                )
                self.compare_responses(
                    path,
                    method,
                    _mapping(self.base, base_operation.get("responses")),
                    _mapping(self.candidate, candidate_operation.get("responses")),
                )

    @staticmethod
    def parameters(spec: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item, operation):
            for raw in source.get("parameters") or ():
                parameter = _mapping(spec, raw)
                merged[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return merged

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        def is_required(parameter: Mapping) -> bool:
            return parameter.get("in") == "path" or parameter.get("required") is True

        for key in sorted(set(base_parameters) | set(candidate_parameters)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_parameters:
                self.add(path, method, location, "parameter_removed", True, f"{label} was removed")
                continue
            candidate_required = is_required(candidate_parameters[key])
            if key not in base_parameters:
                state = "required" if candidate_required else "optional"
                self.add(path, method, location, "parameter_added", candidate_required, f"{state} {label} was added")
                continue
            base_required = is_required(base_parameters[key])
            if candidate_required and not base_required:
                self.add(path, method, location, "parameter_became_required", True, f"{label} is now required")
            elif base_required and not candidate_required:
                self.add(path, method, location, "parameter_became_optional", False, f"{label} is no longer required")
            self.compare_schema(
                path,
                method,
                location,
                base_parameters[key].get("schema"),
                candidate_parameters[key].get("schema"),
                _REQUEST,
            )

    def compare_request_body(self, path: str, method: str, base_body: object, candidate_body: object) -> None:
        if base_body is None and candidate_body is None:
            return
        location = "requestBody"
        if candidate_body is None:
            self.add(path, method, location, "request_body_removed", True, "request body was removed")
            return
        candidate = _mapping(self.candidate, candidate_body)
        candidate_required = candidate.get("required") is True
        if base_body is None:
            state = "required" if candidate_required else "optional"
            self.add(path, method, location, "request_body_added", candidate_required, f"{state} request body was added")
            return
        base = _mapping(self.base, base_body)
        if candidate_required and base.get("required") is not True:
            self.add(path, method, location, "request_body_became_required", True, "request body is now required")
        self.compare_content(
            path,
            method,
            location,
            _mapping(self.base, base.get("content")),
            _mapping(self.candidate, candidate.get("content")),
            _REQUEST,
        )

    def compare_responses(self, path: str, method: str, base_responses: Mapping, candidate_responses: Mapping) -> None:
        base_codes = {str(code): response for code, response in base_responses.items()}
        candidate_codes = {str(code): response for code, response in candidate_responses.items()}
        for code in sorted(set(base_codes) | set(candidate_codes)):
            location = _join("responses", code)
            if code not in candidate_codes:
                self.add(path, method, location, "response_removed", True, f"response {code} was removed")
            elif code not in base_codes:
                self.add(path, method, location, "response_added", False, f"response {code} was added")
            else:
                self.compare_content(
                    path,
                    method,
                    location,
                    _mapping(self.base, _mapping(self.base, base_codes[code]).get("content")),
                    _mapping(self.candidate, _mapping(self.candidate, candidate_codes[code]).get("content")),
                    _RESPONSE,
                )

    def compare_content(
        self, path: str, method: str, location: str, base_content: Mapping, candidate_content: Mapping, direction: str
    ) -> None:
        for media_type in sorted(set(base_content) | set(candidate_content)):
            media_location = _join(location, media_type)
            if media_type not in candidate_content:
                self.add(
                    path, method, media_location, "media_type_removed", True, f"{direction} media type {media_type} was removed"
                )
            elif media_type not in base_content:
                self.add(
                    path, method, media_location, "media_type_added", False, f"{direction} media type {media_type} was added"
                )
            else:
                self.compare_schema(
                    path,
                    method,
                    media_location,
                    _mapping(self.base, base_content[media_type]).get("schema"),
                    _mapping(self.candidate, candidate_content[media_type]).get("schema"),
                    direction,
                )

    def compare_schema(
        self, path: str, method: str, location: str, base_schema: object, candidate_schema: object, direction: str
    ) -> None:
        refs = tuple(schema.get("$ref") if isinstance(schema, Mapping) else None for schema in (base_schema, candidate_schema))
        guard = refs if any(refs) else None
        if guard in self._active_refs:
            return
        if guard is not None:
            self._active_refs.add(guard)
        try:
            base = _mapping(self.base, base_schema)
            candidate = _mapping(self.candidate, candidate_schema)
            self.compare_type(path, method, location, base, candidate)
            self.compare_enum(path, method, location, base, candidate)
            self.compare_properties(path, method, location, base, candidate, direction)
            if "items" in base and "items" in candidate:
                self.compare_schema(path, method, _join(location, "items"), base["items"], candidate["items"], direction)
        finally:
            if guard is not None:
                self._active_refs.discard(guard)

    def compare_type(self, path: str, method: str, location: str, base: Mapping, candidate: Mapping) -> None:
        before, after = base.get("type"), candidate.get("type")
        if _canonical(before) != _canonical(after):
            self.add(path, method, location, "type_changed", True, f"type changed from {before!r} to {after!r}")

    def compare_enum(self, path: str, method: str, location: str, base: Mapping, candidate: Mapping) -> None:
        before, after = base.get("enum"), candidate.get("enum")
        if before is None and after is None:
            return
        if after is None:
            self.add(path, method, location, "enum_widened", False, "enum restriction was removed")
            return
        if before is None:
            self.add(path, method, location, "enum_narrowed", True, "enum restriction was added")
            return
        before_values = {_canonical(value) for value in before}
        after_values = {_canonical(value) for value in after}
        if before_values - after_values:
            removed = ", ".join(sorted(before_values - after_values))
            self.add(path, method, location, "enum_narrowed", True, f"enum dropped {removed}")
        if after_values - before_values:
            added = ", ".join(sorted(after_values - before_values))
            self.add(path, method, location, "enum_widened", False, f"enum added {added}")

    def compare_properties(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        base_properties = base.get("properties") or {}
        candidate_properties = candidate.get("properties") or {}
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        is_request = direction == _REQUEST

        for name in sorted(set(base_properties) | set(candidate_properties)):
            property_location = _join(location, "properties", name)
            if name not in candidate_properties:
                self.add(
                    path, method, property_location, "property_removed", True, f"{direction} property {name!r} was removed"
                )
            elif name not in base_properties:
                required = is_request and name in candidate_required
                state = "required" if required else "optional"
                self.add(
                    path, method, property_location, "property_added", required, f"{state} {direction} property {name!r} was added"
                )
            else:
                if is_request and name in candidate_required - base_required:
                    self.add(
                        path, method, property_location, "property_became_required", True, f"request property {name!r} is now required"
                    )
                elif is_request and name in base_required - candidate_required:
                    self.add(
                        path,
                        method,
                        property_location,
                        "property_became_optional",
                        False,
                        f"request property {name!r} is no longer required",
                    )
                self.compare_schema(
                    path, method, property_location, base_properties[name], candidate_properties[name], direction
                )


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, kind
        and message, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a local ``$ref`` cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
