"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_specs` takes a ``base`` and a
``candidate`` document (a mapping as returned by :func:`json.loads`, or the
JSON text itself) and returns an :class:`OpenApiDiffReport`.  The report holds
one :class:`OpenApiChange` per difference, sorted deterministically, and the
gate verdict ``has_breaking_changes``.

Supported subset
----------------
- ``paths``: path keys, HTTP methods (:data:`HTTP_METHODS`), operations.
- Parameters, merged per operation from path-level and operation-level
  ``parameters`` and identified by ``(in, name)``.  A parameter is required
  when ``required`` is ``true`` or when it is a path parameter.
- ``requestBody``: its ``required`` flag and the media types of its ``content``.
- ``responses``: status codes and the media types of their ``content``.
- Schemas (``schema`` objects): ``type``, ``enum``, ``properties`` with
  ``required``, and ``items``, recursively.  Local ``$ref`` pointers
  (``#/...``) are resolved; recursive schemas are compared once per pair of
  ancestors.  ``allOf``/``oneOf``/``anyOf`` and other keywords are ignored.

Breaking versus non-breaking
----------------------------
The side of the operation decides the rule.  ``request`` covers parameters,
the request body and request schemas; ``response`` covers response schemas.

Breaking (see :data:`BREAKING_KINDS`):

- a removed path, operation, response status code, or response media type;
- a parameter, request body, or request field that is newly required,
  including an optional one that became required;
- a removed request media type;
- a removed response property, or a response property that became optional;
- a changed ``type`` (also when a type is added where there was none);
- a narrowed ``enum``: a value removed, or an enum added where there was none.
  This holds on requests and responses alike.

Non-breaking (see :data:`NON_BREAKING_KINDS`): every other change, including
added paths, operations, status codes, response properties, optional request
fields and parameters, and fields, parameters or bodies that became optional;
a removed request field or parameter; a dropped ``type`` or ``enum``; an enum
value gained; and an added or removed request body.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), status,
media type, parameter location and name, field, kind and detail, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: HTTP methods that a path item can declare an operation for.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_RANK = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_required_added",
        "request_body_required_added",
        "request_media_type_removed",
        "request_field_required_added",
        "response_status_removed",
        "response_media_type_removed",
        "response_property_removed",
        "response_property_became_optional",
        "type_changed",
        "enum_narrowed",
    }
)

#: Change kinds that keep existing clients working.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "parameter_added",
        "parameter_removed",
        "parameter_became_optional",
        "request_body_added",
        "request_body_removed",
        "request_body_became_optional",
        "request_media_type_added",
        "request_field_added",
        "request_field_removed",
        "request_field_became_optional",
        "response_status_added",
        "response_media_type_added",
        "response_property_added",
        "response_property_became_required",
        "type_relaxed",
        "enum_widened",
    }
)

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``breaking`` is derived from ``kind``.  ``method``, ``status``,
    ``media_type``, ``location`` and ``name`` are ``None`` when they do not
    apply.  ``field`` is the dotted schema path inside the media type or
    parameter (``address.zip``, ``tags[].name``), ``None`` for the whole schema.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None = None
    status: str | None = None
    media_type: str | None = None
    location: str | None = None
    name: str | None = None
    field: str | None = None
    detail: str = ""

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.path,
            _METHOD_RANK.get(self.method, -1) if self.method else -1,
            self.method or "",
            self.status or "",
            self.media_type or "",
            self.location or "",
            self.name or "",
            self.field or "",
            self.kind,
            self.detail,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


@dataclass(frozen=True)
class _Scope:
    path: str
    method: str | None = None
    status: str | None = None
    media_type: str | None = None
    location: str | None = None
    name: str | None = None


def compare_openapi_specs(base: Any, candidate: Any) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted report."""
    return _Differ(_load(base), _load(candidate)).run()


def _load(document: Any) -> Mapping[str, Any]:
    if isinstance(document, (str, bytes)):
        document = json.loads(document)
    if not isinstance(document, Mapping):
        raise TypeError("OpenAPI document must be a mapping or JSON object text")
    return document


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _resolve(node: Any, root: Mapping[str, Any]) -> Any:
    """Follow local ``$ref`` pointers until a non-reference value is reached."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#"):
            raise ValueError(f"unsupported $ref: {ref!r}")
        if ref in seen:
            raise ValueError(f"cyclic $ref: {ref}")
        seen.add(ref)
        target: Any = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"unresolvable $ref: {ref}")
            target = target[part]
        node = target
    return node


def _join(field: str | None, name: str) -> str:
    return name if not field else f"{field}.{name}"


def _is_required_param(param: Mapping[str, Any]) -> bool:
    return param.get("required") is True or param.get("in") == "path"


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self._roots = {"base": base, "candidate": candidate}
        self._base = base
        self._candidate = candidate
        self._changes: list[OpenApiChange] = []

    def run(self) -> OpenApiDiffReport:
        base_paths = _as_mapping(self._base.get("paths"))
        cand_paths = _as_mapping(self._candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths), key=str):
            scope = _Scope(path=str(path))
            if path not in cand_paths:
                self._emit("path_removed", scope, None, "path removed")
            elif path not in base_paths:
                self._emit("path_added", scope, None, "path added")
            else:
                self._compare_path_item(scope, base_paths[path], cand_paths[path])
        changes = tuple(sorted(self._changes, key=OpenApiChange.sort_key))
        return OpenApiDiffReport(changes=changes)

    def _emit(self, kind: str, scope: _Scope, field: str | None, detail: str) -> None:
        if kind not in BREAKING_KINDS and kind not in NON_BREAKING_KINDS:
            raise ValueError(f"unknown change kind: {kind}")
        self._changes.append(
            OpenApiChange(
                kind=kind,
                breaking=kind in BREAKING_KINDS,
                path=scope.path,
                method=scope.method,
                status=scope.status,
                media_type=scope.media_type,
                location=scope.location,
                name=scope.name,
                field=field,
                detail=detail,
            )
        )

    def _compare_path_item(self, scope: _Scope, base_item: Any, cand_item: Any) -> None:
        base_item = _resolve(base_item, self._roots["base"])
        cand_item = _resolve(cand_item, self._roots["candidate"])
        base_item = _as_mapping(base_item)
        cand_item = _as_mapping(cand_item)
        base_shared = self._parameters(base_item, "base")
        cand_shared = self._parameters(cand_item, "candidate")
        for method in HTTP_METHODS:
            op_scope = replace(scope, method=method)
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self._emit("operation_removed", op_scope, None, f"{method} removed")
            elif in_cand and not in_base:
                self._emit("operation_added", op_scope, None, f"{method} added")
            elif in_base and in_cand:
                base_op = _as_mapping(_resolve(base_item[method], self._roots["base"]))
                cand_op = _as_mapping(_resolve(cand_item[method], self._roots["candidate"]))
                self._compare_operation(op_scope, base_op, cand_op, base_shared, cand_shared)

    def _parameters(self, item: Mapping[str, Any], side: str) -> dict[tuple[str, str], Any]:
        """Path-level parameters keyed by ``(in, name)``; operations override them."""
        params: dict[tuple[str, str], Any] = {}
        for raw in _as_list(item.get("parameters")):
            param = _as_mapping(_resolve(raw, self._roots[side]))
            params[(str(param.get("in")), str(param.get("name")))] = param
        return params

    def _compare_operation(
        self,
        scope: _Scope,
        base_op: Mapping[str, Any],
        cand_op: Mapping[str, Any],
        base_shared: dict[tuple[str, str], Any],
        cand_shared: dict[tuple[str, str], Any],
    ) -> None:
        base_params = dict(base_shared)
        base_params.update(self._parameters(base_op, "base"))
        cand_params = dict(cand_shared)
        cand_params.update(self._parameters(cand_op, "candidate"))
        self._compare_parameters(scope, base_params, cand_params)
        self._compare_request_body(scope, base_op.get("requestBody"), cand_op.get("requestBody"))
        self._compare_responses(scope, base_op.get("responses"), cand_op.get("responses"))

    def _compare_parameters(
        self,
        scope: _Scope,
        base_params: dict[tuple[str, str], Any],
        cand_params: dict[tuple[str, str], Any],
    ) -> None:
        for location, name in sorted(set(base_params) | set(cand_params)):
            param_scope = replace(scope, location=location, name=name)
            if (location, name) not in base_params:
                cand = _as_mapping(cand_params[(location, name)])
                if _is_required_param(cand):
                    self._emit("parameter_required_added", param_scope, None, "required parameter added")
                else:
                    self._emit("parameter_added", param_scope, None, "optional parameter added")
            elif (location, name) not in cand_params:
                self._emit("parameter_removed", param_scope, None, "parameter removed")
            else:
                base = _as_mapping(base_params[(location, name)])
                cand = _as_mapping(cand_params[(location, name)])
                base_req = _is_required_param(base)
                cand_req = _is_required_param(cand)
                if not base_req and cand_req:
                    self._emit("parameter_required_added", param_scope, None, "parameter became required")
                elif base_req and not cand_req:
                    self._emit("parameter_became_optional", param_scope, None, "parameter became optional")
                self._compare_schema(
                    base.get("schema"),
                    cand.get("schema"),
                    replace(param_scope, media_type=None),
                    _REQUEST,
                    None,
                    frozenset(),
                )

    def _compare_request_body(self, scope: _Scope, base_body: Any, cand_body: Any) -> None:
        base = _as_mapping(_resolve(base_body, self._roots["base"])) if base_body is not None else None
        cand = _as_mapping(_resolve(cand_body, self._roots["candidate"])) if cand_body is not None else None
        if base is None and cand is None:
            return
        if base is None:
            if cand.get("required") is True:
                self._emit("request_body_required_added", scope, None, "required request body added")
            else:
                self._emit("request_body_added", scope, None, "optional request body added")
            return
        if cand is None:
            self._emit("request_body_removed", scope, None, "request body removed")
            return
        base_req = base.get("required") is True
        cand_req = cand.get("required") is True
        if not base_req and cand_req:
            self._emit("request_body_required_added", scope, None, "request body became required")
        elif base_req and not cand_req:
            self._emit("request_body_became_optional", scope, None, "request body became optional")
        self._compare_content(scope, base.get("content"), cand.get("content"), _REQUEST)

    def _compare_responses(self, scope: _Scope, base_responses: Any, cand_responses: Any) -> None:
        base_map = _as_mapping(base_responses)
        cand_map = _as_mapping(cand_responses)
        for status in sorted(set(base_map) | set(cand_map), key=str):
            status_scope = replace(scope, status=str(status))
            if status not in cand_map:
                self._emit("response_status_removed", status_scope, None, "response status removed")
            elif status not in base_map:
                self._emit("response_status_added", status_scope, None, "response status added")
            else:
                base = _as_mapping(_resolve(base_map[status], self._roots["base"]))
                cand = _as_mapping(_resolve(cand_map[status], self._roots["candidate"]))
                self._compare_content(status_scope, base.get("content"), cand.get("content"), _RESPONSE)

    def _compare_content(self, scope: _Scope, base_content: Any, cand_content: Any, side: str) -> None:
        base_map = _as_mapping(base_content)
        cand_map = _as_mapping(cand_content)
        for media_type in sorted(set(base_map) | set(cand_map), key=str):
            media_scope = replace(scope, media_type=str(media_type))
            if media_type not in cand_map:
                self._emit(f"{side}_media_type_removed", media_scope, None, "media type removed")
            elif media_type not in base_map:
                self._emit(f"{side}_media_type_added", media_scope, None, "media type added")
            else:
                base = _as_mapping(base_map[media_type])
                cand = _as_mapping(cand_map[media_type])
                self._compare_schema(base.get("schema"), cand.get("schema"), media_scope, side, None, frozenset())

    def _compare_schema(
        self,
        base_node: Any,
        cand_node: Any,
        scope: _Scope,
        side: str,
        field: str | None,
        ancestors: frozenset[tuple[int, int]],
    ) -> None:
        base = _resolve(base_node, self._roots["base"])
        cand = _resolve(cand_node, self._roots["candidate"])
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        pair = (id(base), id(cand))
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}

        self._compare_type(base, cand, scope, field)
        self._compare_enum(base, cand, scope, field)

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_req = {name for name in _as_list(base.get("required")) if isinstance(name, str)}
        cand_req = {name for name in _as_list(cand.get("required")) if isinstance(name, str)}
        for name in sorted(set(base_props) | set(cand_props), key=str):
            name = str(name)
            child = _join(field, name)
            if name not in base_props:
                if side == _REQUEST and name in cand_req:
                    self._emit("request_field_required_added", scope, child, f"required field {name} added")
                elif side == _REQUEST:
                    self._emit("request_field_added", scope, child, f"optional field {name} added")
                else:
                    self._emit("response_property_added", scope, child, f"response property {name} added")
                continue
            if name not in cand_props:
                if side == _REQUEST:
                    self._emit("request_field_removed", scope, child, f"field {name} removed")
                else:
                    self._emit("response_property_removed", scope, child, f"response property {name} removed")
                continue
            in_base_req = name in base_req
            in_cand_req = name in cand_req
            if side == _REQUEST:
                if not in_base_req and in_cand_req:
                    self._emit("request_field_required_added", scope, child, f"field {name} became required")
                elif in_base_req and not in_cand_req:
                    self._emit("request_field_became_optional", scope, child, f"field {name} became optional")
            else:
                if not in_base_req and in_cand_req:
                    self._emit("response_property_became_required", scope, child, f"property {name} became required")
                elif in_base_req and not in_cand_req:
                    self._emit("response_property_became_optional", scope, child, f"property {name} became optional")
            self._compare_schema(base_props[name], cand_props[name], scope, side, child, ancestors)

        if "items" in base and "items" in cand:
            items_field = f"{field or ''}[]"
            self._compare_schema(base["items"], cand["items"], scope, side, items_field, ancestors)

    def _compare_type(self, base: Mapping[str, Any], cand: Mapping[str, Any], scope: _Scope, field: str | None) -> None:
        base_type = base.get("type")
        cand_type = cand.get("type")
        if base_type == cand_type:
            return
        if cand_type is None:
            self._emit("type_relaxed", scope, field, f"type {base_type!r} dropped")
        else:
            self._emit("type_changed", scope, field, f"type {base_type!r} changed to {cand_type!r}")

    def _compare_enum(self, base: Mapping[str, Any], cand: Mapping[str, Any], scope: _Scope, field: str | None) -> None:
        base_enum = base.get("enum") if isinstance(base.get("enum"), list) else None
        cand_enum = cand.get("enum") if isinstance(cand.get("enum"), list) else None
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self._emit("enum_narrowed", scope, field, "enum added")
            return
        if cand_enum is None:
            self._emit("enum_widened", scope, field, "enum removed")
            return
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            self._emit("enum_narrowed", scope, field, f"enum values removed: {removed!r}")
        if added:
            self._emit("enum_widened", scope, field, f"enum values added: {added!r}")
