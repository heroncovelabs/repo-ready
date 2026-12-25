"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec:
paths, HTTP methods, parameters, request body schemas and responses (status
codes and their schemas).  Each difference becomes one :class:`Change`;
``breaking`` tells whether existing clients may stop working.

Breaking: removed paths, operations and response status codes; parameters or
request fields that are new and required, or became required; narrowed enums
(values removed, or an enum added where there was none); changed schema
types; removed response properties.

Non-breaking: added paths, operations and status codes; new optional
parameters and request fields; parameters or request fields that were
removed or became optional; widened enums; new response properties.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers such as ``#/components/schemas/User`` are
resolved.  A missing request body or media type is compared as an empty
schema, so a new body with required fields is breaking.

``location`` names where a change happened, for example
``parameter.query.limit``, ``request.application/json.address.city`` or
``response.200.application/json.items[].id``.  Changes are sorted by path,
method, location, kind and detail, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes;
    ``location`` is empty for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    detail: str
    breaking: bool


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes, sorted, and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Return every change from ``base`` to ``candidate``, sorted."""
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes)))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, path, method, location, kind, detail, breaking) -> None:
        self.changes.append(Change(path, method, location, kind, detail, breaking))

    def diff_paths(self) -> None:
        base_paths = self.base.get("paths") or {}
        cand_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self.add(path, "", "", "path_removed", f"path {path} removed", True)
            elif path not in base_paths:
                self.add(path, "", "", "path_added", f"path {path} added", False)
            else:
                self.diff_path_item(path, base_paths[path], cand_paths[path])

    def diff_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method in base_item and method not in cand_item:
                self.add(path, method, "", "operation_removed", f"{method.upper()} {path} removed", True)
            elif method in cand_item and method not in base_item:
                self.add(path, method, "", "operation_added", f"{method.upper()} {path} added", False)
            elif method in base_item:
                self.diff_parameters(path, method, base_item, cand_item)
                self.diff_request_body(path, method, base_item[method], cand_item[method])
                self.diff_responses(path, method, base_item[method], cand_item[method])

    def diff_parameters(self, path: str, method: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_params = _parameters(self.base, base_item, method)
        cand_params = _parameters(self.candidate, cand_item, method)
        for key in sorted(set(base_params) | set(cand_params)):
            location = f"parameter.{key[0]}.{key[1]}"
            old, new = base_params.get(key), cand_params.get(key)
            if new is None:
                self.add(path, method, location, "parameter_removed", "parameter removed", False)
            elif old is None:
                if _is_required(new):
                    self.add(path, method, location, "required_parameter_added", "new required parameter", True)
                else:
                    self.add(path, method, location, "optional_parameter_added", "new optional parameter", False)
            else:
                if _is_required(new) and not _is_required(old):
                    self.add(path, method, location, "parameter_became_required", "parameter is now required", True)
                elif _is_required(old) and not _is_required(new):
                    self.add(path, method, location, "parameter_became_optional", "parameter is now optional", False)
                self.diff_schema(path, method, location, old.get("schema"), new.get("schema"), "request")

    def diff_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_content = _content(self.base, base_op.get("requestBody"))
        cand_content = _content(self.candidate, cand_op.get("requestBody"))
        for media_type in sorted(set(base_content) | set(cand_content)):
            self.diff_schema(
                path,
                method,
                f"request.{media_type}",
                base_content.get(media_type),
                cand_content.get(media_type),
                "request",
            )

    def diff_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = {str(code): value for code, value in (base_op.get("responses") or {}).items()}
        cand_responses = {str(code): value for code, value in (cand_op.get("responses") or {}).items()}
        for code in sorted(set(base_responses) | set(cand_responses)):
            location = f"response.{code}"
            if code not in cand_responses:
                self.add(path, method, location, "response_removed", f"status {code} removed", True)
            elif code not in base_responses:
                self.add(path, method, location, "response_added", f"status {code} added", False)
            else:
                base_content = _content(self.base, base_responses[code])
                cand_content = _content(self.candidate, cand_responses[code])
                for media_type in sorted(set(base_content) | set(cand_content)):
                    self.diff_schema(
                        path,
                        method,
                        f"{location}.{media_type}",
                        base_content.get(media_type),
                        cand_content.get(media_type),
                        "response",
                    )

    def diff_schema(self, path, method, location, base_schema, cand_schema, side, seen=frozenset()) -> None:
        base_schema, base_ref = _resolve(self.base, base_schema)
        cand_schema, cand_ref = _resolve(self.candidate, cand_schema)
        if base_ref is not None and cand_ref is not None:
            if (base_ref, cand_ref) in seen:
                return
            seen = seen | {(base_ref, cand_ref)}

        old_type, new_type = base_schema.get("type"), cand_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, "type_changed", f"type {old_type} -> {new_type}", True)

        self.diff_enum(path, method, location, base_schema.get("enum"), cand_schema.get("enum"))

        base_props = base_schema.get("properties") or {}
        cand_props = cand_schema.get("properties") or {}
        base_required = set(base_schema.get("required") or ())
        cand_required = set(cand_schema.get("required") or ())
        for name in sorted(set(base_props) | set(cand_props)):
            child = f"{location}.{name}"
            if name not in cand_props:
                if side == "request":
                    self.add(path, method, child, "request_field_removed", "request field removed", False)
                else:
                    self.add(path, method, child, "response_property_removed", "response property removed", True)
            elif name not in base_props:
                if side == "response":
                    self.add(path, method, child, "response_property_added", "response property added", False)
                elif name in cand_required:
                    self.add(path, method, child, "required_request_field_added", "new required request field", True)
                else:
                    self.add(path, method, child, "optional_request_field_added", "new optional request field", False)
            else:
                if side == "request" and name in cand_required and name not in base_required:
                    self.add(path, method, child, "request_field_became_required", "request field is now required", True)
                self.diff_schema(path, method, child, base_props[name], cand_props[name], side, seen)

        if "items" in base_schema and "items" in cand_schema:
            self.diff_schema(path, method, f"{location}[]", base_schema["items"], cand_schema["items"], side, seen)

    def diff_enum(self, path, method, location, old_enum, new_enum) -> None:
        if new_enum is None:
            if old_enum is not None:
                self.add(path, method, location, "enum_widened", "enum constraint removed", False)
            return
        if old_enum is None:
            self.add(path, method, location, "enum_narrowed", "enum constraint added", True)
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if removed := old_values - new_values:
            self.add(path, method, location, "enum_narrowed", "enum values removed: " + ", ".join(sorted(removed)), True)
        if added := new_values - old_values:
            self.add(path, method, location, "enum_widened", "enum values added: " + ", ".join(sorted(added)), False)


def _resolve(spec: Mapping, node: Any) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref seen."""
    ref = None
    visited: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in visited or not ref.startswith("#/"):
            return {}, ref
        visited.add(ref)
        node = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            node = node.get(part) if isinstance(node, Mapping) else None
    return (node if isinstance(node, Mapping) else {}), ref


def _parameters(spec: Mapping, path_item: Mapping, method: str) -> dict[tuple[str, str], Mapping]:
    """Path-level parameters overridden by the operation's, keyed by (in, name)."""
    params: dict[tuple[str, str], Mapping] = {}
    for raw in [*(path_item.get("parameters") or ()), *(path_item[method].get("parameters") or ())]:
        param, _ = _resolve(spec, raw)
        if "name" in param and "in" in param:
            params[(str(param["in"]), str(param["name"]))] = param
    return params


def _is_required(param: Mapping) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _content(spec: Mapping, holder: Any) -> dict[str, Any]:
    """Map media type to schema for a request body or response object."""
    resolved, _ = _resolve(spec, holder)
    content = resolved.get("content") or {}
    return {media_type: (entry or {}).get("schema") for media_type, entry in content.items()}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True)
