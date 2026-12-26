"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_specs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiDiffReport` with one
:class:`OpenApiChange` per difference, sorted deterministically, plus the gate
verdict ``has_breaking_changes``.

Compared, per path and HTTP method:

* paths and operations added or removed;
* parameters (path-level parameters overridden by operation-level ones, keyed by
  ``in`` and ``name``; local ``$ref`` resolved), their ``required`` flag and
  schema;
* the JSON request body: presence, ``required`` flag and schema fields;
* response status codes, their JSON body presence and schema fields.

Schemas are compared recursively through ``properties`` and ``items``, with
``$ref`` resolved.  ``type`` and ``enum`` are compared at every schema level.
Composition keywords (``allOf``, ``oneOf``, ``anyOf``) are not expanded.

Direction matters for schema fields.  A request schema describes what a client
sends, a response schema what a client reads, so the same edit can be breaking
in one and harmless in the other (see :data:`CHANGE_KINDS`).

Breaking classification, per kind, is the single table :data:`CHANGE_KINDS`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Every change kind and whether it breaks existing clients.
#:
#: Request and response fields have separate kinds because the same edit has
#: opposite effects: a new required request field breaks callers, a new response
#: field does not; a removed response field breaks readers, a removed request
#: field does not.  Enums are narrowing when values are removed or an enum is
#: introduced, widening when values are added or the enum is removed; this holds
#: for parameters, request fields and response fields alike.
CHANGE_KINDS: dict[str, bool] = {
    # paths and operations
    "path_added": False,
    "path_removed": True,
    "operation_added": False,
    "operation_removed": True,
    # parameters
    "parameter_added": False,
    "required_parameter_added": True,
    "parameter_removed": False,
    "parameter_made_required": True,
    "parameter_made_optional": False,
    # request body
    "request_body_added": False,
    "request_body_required": True,
    "request_body_removed": False,
    "request_body_made_optional": False,
    # request schema fields
    "request_field_added": False,
    "request_required_field_added": True,
    "request_field_removed": False,
    "request_field_made_required": True,
    "request_field_made_optional": False,
    # responses
    "response_status_added": False,
    "response_status_removed": True,
    "response_body_added": False,
    "response_body_removed": True,
    # response schema fields
    "response_field_added": False,
    "response_field_removed": True,
    "response_field_made_required": False,
    "response_field_made_optional": True,
    # schema value constraints (any direction)
    "type_changed": True,
    "enum_introduced": True,
    "enum_narrowed": True,
    "enum_widened": False,
    "enum_removed": False,
}

_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}
_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is a ``/``-separated position inside the path item, such as
    ``parameters/query/limit``, ``requestBody/schema/properties/name`` or
    ``responses/200/schema``; it is empty for path- and operation-level changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    detail: str = ""

    def sort_key(self) -> tuple[str, int, str, str, str]:
        return (
            self.path,
            -1 if self.method is None else _METHOD_ORDER.get(self.method, len(HTTP_METHODS)),
            self.location,
            self.kind,
            self.detail,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool


def compare_openapi_specs(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``candidate`` against ``base`` and classify every difference.

    Both arguments are OpenAPI documents as mappings (e.g. from ``json.loads``).
    Raises :exc:`TypeError` if either is not a mapping.
    """
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=OpenApiChange.sort_key))
    return OpenApiDiffReport(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )


def _resolve(node: Any, root: Mapping[str, Any]) -> Any:
    """Follow local ``$ref`` pointers; unresolvable references are returned as-is."""
    for _ in range(_MAX_REF_HOPS):
        if not (isinstance(node, Mapping) and isinstance(node.get("$ref"), str)):
            return node
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return node
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                return node
            target = target[part]
        node = target
    return node


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _json_schema(holder: Any, root: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the ``application/json`` schema of a request body or response, if any."""
    holder = _resolve(holder, root)
    content = _as_mapping(_as_mapping(holder).get("content"))
    media = _as_mapping(content.get("application/json"))
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        # Schema pairs currently being compared; stops infinite recursion on
        # cyclic ``$ref`` graphs while still reporting repeated shapes.
        self._active: set[tuple[int, int]] = set()
        self._path = ""
        self._method: str | None = None

    # ----------------------------------------------------------------- output
    def _emit(self, kind: str, location: str = "", detail: str = "") -> None:
        self.changes.append(
            OpenApiChange(
                path=self._path,
                method=self._method,
                location=location,
                kind=kind,
                breaking=CHANGE_KINDS[kind],
                detail=detail,
            )
        )

    # ------------------------------------------------------------------ paths
    def compare_paths(self) -> None:
        base_paths = _as_mapping(self.base.get("paths"))
        cand_paths = _as_mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths), key=str):
            self._path = str(path)
            self._method = None
            if path not in cand_paths:
                self._emit("path_removed")
                continue
            if path not in base_paths:
                self._emit("path_added")
                continue
            base_item = _resolve(base_paths[path], self.base)
            cand_item = _resolve(cand_paths[path], self.candidate)
            base_item = _as_mapping(base_item)
            cand_item = _as_mapping(cand_item)
            base_methods = {m for m in HTTP_METHODS if m in base_item}
            cand_methods = {m for m in HTTP_METHODS if m in cand_item}
            for method in sorted(base_methods | cand_methods, key=_METHOD_ORDER.get):
                self._method = method
                if method not in cand_methods:
                    self._emit("operation_removed")
                elif method not in base_methods:
                    self._emit("operation_added")
                else:
                    self._compare_operation(base_item, cand_item, method)
            self._method = None

    def _effective_parameters(self, item: Mapping[str, Any], operation: Mapping[str, Any], root: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
        merged: dict[tuple[str, str], Mapping[str, Any]] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if not isinstance(source, list):
                continue
            for raw in source:
                param = _as_mapping(_resolve(raw, root))
                if "name" not in param or "in" not in param:
                    continue
                merged[(str(param["in"]), str(param["name"]))] = param
        return merged

    def _compare_operation(self, base_item: Mapping[str, Any], cand_item: Mapping[str, Any], method: str) -> None:
        base_op = _as_mapping(base_item.get(method))
        cand_op = _as_mapping(cand_item.get(method))
        self._compare_parameters(
            self._effective_parameters(base_item, base_op, self.base),
            self._effective_parameters(cand_item, cand_op, self.candidate),
        )
        self._compare_request_body(base_op, cand_op)
        self._compare_responses(base_op, cand_op)

    # ------------------------------------------------------------- parameters
    def _compare_parameters(self, base: dict, cand: dict) -> None:
        for key in sorted(set(base) | set(cand)):
            location_in, name = key
            location = f"parameters/{location_in}/{name}"
            if key not in cand:
                self._emit("parameter_removed", location)
            elif key not in base:
                if _is_required(cand[key]):
                    self._emit("required_parameter_added", location)
                else:
                    self._emit("parameter_added", location)
            else:
                base_req = _is_required(base[key])
                cand_req = _is_required(cand[key])
                if cand_req and not base_req:
                    self._emit("parameter_made_required", location)
                elif base_req and not cand_req:
                    self._emit("parameter_made_optional", location)
                base_schema = _as_mapping(base[key].get("schema"))
                cand_schema = _as_mapping(cand[key].get("schema"))
                if base_schema and cand_schema:
                    self._diff_schema(base_schema, cand_schema, f"{location}/schema", "request")

    # ------------------------------------------------------------ request body
    def _compare_request_body(self, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_body = _resolve(base_op.get("requestBody"), self.base)
        cand_body = _resolve(cand_op.get("requestBody"), self.candidate)
        base_has = isinstance(base_body, Mapping)
        cand_has = isinstance(cand_body, Mapping)
        if not base_has and not cand_has:
            return
        if not base_has:
            self._emit("request_body_required" if _is_required(cand_body) else "request_body_added", "requestBody")
            return
        if not cand_has:
            self._emit("request_body_removed", "requestBody")
            return
        if _is_required(cand_body) and not _is_required(base_body):
            self._emit("request_body_required", "requestBody")
        elif _is_required(base_body) and not _is_required(cand_body):
            self._emit("request_body_made_optional", "requestBody")
        base_schema = _json_schema(base_body, self.base)
        cand_schema = _json_schema(cand_body, self.candidate)
        if base_schema is not None and cand_schema is not None:
            self._diff_schema(base_schema, cand_schema, "requestBody/schema", "request")

    # --------------------------------------------------------------- responses
    def _compare_responses(self, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_resp = {str(k): v for k, v in _as_mapping(base_op.get("responses")).items()}
        cand_resp = {str(k): v for k, v in _as_mapping(cand_op.get("responses")).items()}
        for status in sorted(set(base_resp) | set(cand_resp)):
            location = f"responses/{status}"
            if status not in cand_resp:
                self._emit("response_status_removed", location)
                continue
            if status not in base_resp:
                self._emit("response_status_added", location)
                continue
            base_schema = _json_schema(base_resp[status], self.base)
            cand_schema = _json_schema(cand_resp[status], self.candidate)
            if base_schema is not None and cand_schema is None:
                self._emit("response_body_removed", location)
            elif base_schema is None and cand_schema is not None:
                self._emit("response_body_added", location)
            elif base_schema is not None and cand_schema is not None:
                self._diff_schema(base_schema, cand_schema, f"{location}/schema", "response")

    # ----------------------------------------------------------------- schemas
    def _diff_schema(self, base: Any, cand: Any, location: str, direction: str) -> None:
        base = _resolve(base, self.base)
        cand = _resolve(cand, self.candidate)
        if not (isinstance(base, Mapping) and isinstance(cand, Mapping)):
            return
        pair = (id(base), id(cand))
        if pair in self._active:
            return
        self._active.add(pair)
        try:
            self._diff_schema_body(base, cand, location, direction)
        finally:
            self._active.discard(pair)

    def _diff_schema_body(self, base: Mapping[str, Any], cand: Mapping[str, Any], location: str, direction: str) -> None:
        base_type = base.get("type")
        cand_type = cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._emit("type_changed", location, f"{_dump(base_type)} -> {_dump(cand_type)}")
            return
        self._diff_enum(base, cand, location)

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_required = _required_names(base)
        cand_required = _required_names(cand)
        for name in sorted(set(base_props) | set(cand_props), key=str):
            field = f"{location}/properties/{name}"
            if name not in cand_props:
                kind = "request_field_removed" if direction == "request" else "response_field_removed"
                self._emit(kind, field)
            elif name not in base_props:
                if direction == "request":
                    kind = "request_required_field_added" if name in cand_required else "request_field_added"
                else:
                    kind = "response_field_added"
                self._emit(kind, field)
            else:
                base_req = name in base_required
                cand_req = name in cand_required
                if cand_req and not base_req:
                    kind = "request_field_made_required" if direction == "request" else "response_field_made_required"
                    self._emit(kind, field)
                elif base_req and not cand_req:
                    kind = "request_field_made_optional" if direction == "request" else "response_field_made_optional"
                    self._emit(kind, field)
                self._diff_schema(base_props[name], cand_props[name], field, direction)

        if isinstance(base.get("items"), Mapping) and isinstance(cand.get("items"), Mapping):
            self._diff_schema(base["items"], cand["items"], f"{location}/items", direction)

    def _diff_enum(self, base: Mapping[str, Any], cand: Mapping[str, Any], location: str) -> None:
        base_enum = base.get("enum")
        cand_enum = cand.get("enum")
        if not isinstance(base_enum, list) and not isinstance(cand_enum, list):
            return
        if not isinstance(base_enum, list):
            self._emit("enum_introduced", location, f"values {_dump(cand_enum)}")
            return
        if not isinstance(cand_enum, list):
            self._emit("enum_removed", location)
            return
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            self._emit("enum_narrowed", location, f"removed {_dump(removed)}")
        elif added:
            self._emit("enum_widened", location, f"added {_dump(added)}")


def _is_required(param_or_body: Any) -> bool:
    if not isinstance(param_or_body, Mapping):
        return False
    if param_or_body.get("in") == "path":
        return True
    return param_or_body.get("required") is True


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {str(name) for name in required}
