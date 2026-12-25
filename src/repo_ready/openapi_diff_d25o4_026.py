"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (mappings, as returned by :func:`json.loads`) and reports one
:class:`Change` per difference in this subset of the specification:

* ``paths`` and the HTTP methods (operations) under each path;
* operation parameters, identified by location (``in``) and ``name``, with
  path-level parameters overridden by the operation's own;
* the request body, per media type, including its schema;
* response status codes, per media type, including their schemas.

Schemas are compared field by field: ``type``, ``enum``, ``properties`` with
their ``required`` list, and array ``items``, recursing into nested objects.
Local ``$ref`` pointers (``#/components/...``) are resolved against the
document they appear in.  Composition keywords (``allOf``, ``oneOf``, ...)
are not compared.

Whether a schema change is breaking depends on who produces the data.  For
request schemas and parameters (sent by clients) a change is breaking when it
rejects data that was valid before: a new required field, a field that became
required, or an enum that lost values.  For response schemas (sent by the
server) a change is breaking when clients may receive data they did not
expect: a removed property, a property that became optional, or an enum that
gained values.  Removed paths, operations, request media types, response
status codes and response media types are always breaking; additions of
optional elements never are.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping[str, Any] = {}


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the element inside the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is ``""`` for path
    and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, sorted, and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Return the sorted changes from ``base`` to ``candidate``."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be mappings")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(tuple(sorted(differ.changes)))


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else _EMPTY


def _resolve(document: Mapping[str, Any], node: Any) -> Mapping[str, Any]:
    """Follow local ``$ref`` pointers from ``node``; unresolvable refs give ``{}``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return _EMPTY
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _enum_values(schema: Mapping[str, Any]) -> set[str] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True) for value in enum}


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, detail: str) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(Change(path, method, location, kind, severity, detail))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | cand_paths.keys()):
            if path not in cand_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                base_item = _resolve(self.base, base_paths[path])
                cand_item = _resolve(self.candidate, cand_paths[path])
                self.compare_path_item(path, base_item, cand_item)

    def compare_path_item(self, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]) -> None:
        for method in HTTP_METHODS:
            if method in base_item and method not in cand_item:
                self.add(path, method, "", "operation_removed", True, f"{method.upper()} {path} was removed")
            elif method in cand_item and method not in base_item:
                self.add(path, method, "", "operation_added", False, f"{method.upper()} {path} was added")
            elif method in base_item:
                base_op = _resolve(self.base, base_item[method])
                cand_op = _resolve(self.candidate, cand_item[method])
                self.compare_parameters(path, method, base_item, base_op, cand_item, cand_op)
                self.compare_request_body(path, method, base_op, cand_op)
                self.compare_responses(path, method, base_op, cand_op)

    def parameters(
        self, document: Mapping[str, Any], item: Mapping[str, Any], operation: Mapping[str, Any]
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        params: dict[tuple[str, str], Mapping[str, Any]] = {}
        for owner in (item, operation):
            declared = owner.get("parameters")
            for raw in declared if isinstance(declared, list) else ():
                param = _resolve(document, raw)
                if isinstance(param.get("name"), str) and isinstance(param.get("in"), str):
                    params[(param["in"], param["name"])] = param
        return params

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping[str, Any],
        base_op: Mapping[str, Any],
        cand_item: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        base_params = self.parameters(self.base, base_item, base_op)
        cand_params = self.parameters(self.candidate, cand_item, cand_op)
        for key in sorted(base_params.keys() | cand_params.keys()):
            where, name = key
            location = f"parameters.{where}.{name}"
            if key not in cand_params:
                self.add(path, method, location, "parameter_removed", False, f"{where} parameter {name} was removed")
                continue
            now_required = _parameter_required(cand_params[key])
            if key not in base_params:
                if now_required:
                    self.add(path, method, location, "required_parameter_added", True,
                             f"required {where} parameter {name} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False,
                             f"optional {where} parameter {name} was added")
                continue
            was_required = _parameter_required(base_params[key])
            if now_required and not was_required:
                self.add(path, method, location, "parameter_became_required", True,
                         f"{where} parameter {name} became required")
            elif was_required and not now_required:
                self.add(path, method, location, "parameter_became_optional", False,
                         f"{where} parameter {name} became optional")
            self.compare_schema(
                path, method, location, base_params[key].get("schema"), cand_params[key].get("schema"), True, set()
            )

    def compare_request_body(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody"))
        cand_body = _resolve(self.candidate, cand_op.get("requestBody"))
        now_required = cand_body.get("required") is True
        if not base_body and cand_body:
            self.add(path, method, "requestBody", "request_body_added", now_required,
                     f"{'required' if now_required else 'optional'} request body was added")
            return
        if base_body and not cand_body:
            self.add(path, method, "requestBody", "request_body_removed", False, "request body was removed")
            return
        if now_required and base_body.get("required") is not True:
            self.add(path, method, "requestBody", "request_body_became_required", True,
                     "request body became required")
        self.compare_content(path, method, "requestBody", "request", base_body, cand_body)

    def compare_responses(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_responses = {str(code): value for code, value in _mapping(base_op.get("responses")).items()}
        cand_responses = {str(code): value for code, value in _mapping(cand_op.get("responses")).items()}
        for code in sorted(base_responses.keys() | cand_responses.keys()):
            location = f"responses.{code}"
            if code not in cand_responses:
                self.add(path, method, location, "response_removed", True, f"response {code} was removed")
            elif code not in base_responses:
                self.add(path, method, location, "response_added", False, f"response {code} was added")
            else:
                base_response = _resolve(self.base, base_responses[code])
                cand_response = _resolve(self.candidate, cand_responses[code])
                self.compare_content(path, method, location, "response", base_response, cand_response)

    def compare_content(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_owner: Mapping[str, Any],
        cand_owner: Mapping[str, Any],
    ) -> None:
        base_content = _mapping(base_owner.get("content"))
        cand_content = _mapping(cand_owner.get("content"))
        for media in sorted(base_content.keys() | cand_content.keys()):
            media_location = f"{location}.{media}"
            if media not in cand_content:
                self.add(path, method, media_location, f"{direction}_media_type_removed", True,
                         f"{direction} media type {media} was removed")
            elif media not in base_content:
                self.add(path, method, media_location, f"{direction}_media_type_added", False,
                         f"{direction} media type {media} was added")
            else:
                base_schema = _mapping(base_content[media]).get("schema")
                cand_schema = _mapping(cand_content[media]).get("schema")
                self.compare_schema(
                    path, method, media_location, base_schema, cand_schema, direction == "request", set()
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_raw: Any,
        cand_raw: Any,
        is_request: bool,
        seen: set[tuple[int, int]],
    ) -> None:
        base = _resolve(self.base, base_raw)
        cand = _resolve(self.candidate, cand_raw)
        pair = (id(base), id(cand))
        if pair in seen:
            return
        seen = seen | {pair}

        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self.add(path, method, location, "type_changed", True, f"type changed from {base_type} to {cand_type}")

        self.compare_enum(path, method, location, base, cand, is_request)

        direction = "request" if is_request else "response"
        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_required = _required_names(base)
        cand_required = _required_names(cand)
        for name in sorted(base_props.keys() | cand_props.keys()):
            prop_location = f"{location}.{name}"
            if name not in cand_props:
                self.add(path, method, prop_location, f"{direction}_property_removed", not is_request,
                         f"{direction} property {name} was removed")
                continue
            if name not in base_props:
                required = name in cand_required
                qualifier = "required" if required else "optional"
                self.add(path, method, prop_location, f"{qualifier}_{direction}_property_added",
                         is_request and required, f"{qualifier} {direction} property {name} was added")
                continue
            if name in cand_required and name not in base_required:
                self.add(path, method, prop_location, f"{direction}_property_became_required", is_request,
                         f"{direction} property {name} became required")
            elif name in base_required and name not in cand_required:
                self.add(path, method, prop_location, f"{direction}_property_became_optional", not is_request,
                         f"{direction} property {name} became optional")
            self.compare_schema(path, method, prop_location, base_props[name], cand_props[name], is_request, seen)

        if "items" in base and "items" in cand:
            self.compare_schema(path, method, f"{location}[]", base["items"], cand["items"], is_request, seen)

    def compare_enum(
        self,
        path: str,
        method: str,
        location: str,
        base: Mapping[str, Any],
        cand: Mapping[str, Any],
        is_request: bool,
    ) -> None:
        # A missing enum allows any value, so adding one narrows and dropping one widens.
        base_values, cand_values = _enum_values(base), _enum_values(cand)
        if base_values is None and cand_values is None:
            return
        if base_values is None:
            removed, added = {"<unconstrained>"}, set()
        elif cand_values is None:
            removed, added = set(), {"<unconstrained>"}
        else:
            removed, added = base_values - cand_values, cand_values - base_values
        if removed:
            self.add(path, method, location, "enum_narrowed", is_request,
                     f"enum values removed: {', '.join(sorted(removed))}")
        if added:
            self.add(path, method, location, "enum_widened", not is_request,
                     f"enum values added: {', '.join(sorted(added))}")


def _parameter_required(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    return {name for name in required if isinstance(name, str)} if isinstance(required, list) else set()
