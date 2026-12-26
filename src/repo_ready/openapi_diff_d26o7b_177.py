"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

:func:`compare_openapi` takes the base and candidate documents as mappings (as
returned by :func:`json.loads` or :func:`yaml.safe_load`) and walks:

- ``paths``: removed and added paths, and the HTTP methods of kept paths;
- parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): removed, added, required-ness and schema changes;
- ``requestBody``: added, removed, and required-ness changes, plus the schema;
- ``responses``: removed and added status codes, plus the schema of each.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are resolved in the document
they came from.  Recursive references are cut off the second time a pair of
references is met.  ``allOf``, ``oneOf``, ``anyOf`` and ``additionalProperties``
are not compared.

Each difference is an :class:`OpenApiChange` whose severity comes from
:data:`KIND_SEVERITY`:

- breaking: removed paths, methods or status codes; a new required parameter
  or request field; an optional parameter, request field or request body that
  became required; a removed response property; a changed ``type``; and a
  narrowed ``enum`` (a value removed, or an ``enum`` added where there was
  none), for requests and responses alike;
- non-breaking: added paths, methods, status codes, optional parameters and
  request fields, response properties; a required parameter, request field or
  body that became optional; a removed request field, parameter or body; and a
  widened ``enum`` (a value added, or an ``enum`` removed).

Only the Python standard library is used.  Output is sorted by path, method,
location, field, kind and detail, so it depends only on the documents'
contents.  :attr:`OpenApiDiffReport.has_breaking_changes` is the gate verdict.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "KIND_SEVERITY",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Severity of every change kind this module reports.
KIND_SEVERITY: dict[str, str] = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "parameter_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "parameter_became_required": BREAKING,
    "parameter_became_optional": NON_BREAKING,
    "request_body_added": NON_BREAKING,
    "request_body_required_added": BREAKING,
    "request_body_removed": NON_BREAKING,
    "request_body_became_required": BREAKING,
    "request_body_became_optional": NON_BREAKING,
    "request_field_added": NON_BREAKING,
    "request_field_required_added": BREAKING,
    "request_field_removed": NON_BREAKING,
    "request_field_became_required": BREAKING,
    "request_field_became_optional": NON_BREAKING,
    "response_property_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "type_changed": BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` is
    ``"<in>:<name>"`` for parameters, ``"requestBody"`` or ``"response:<code>"``,
    and ``None`` otherwise.  ``field`` is the dotted schema path of a property
    (``"address.zip"``, ``"items[].id"``), or ``None`` for the whole schema.
    """

    kind: str
    severity: str
    path: str
    method: str | None = None
    location: str | None = None
    field: str | None = None
    detail: str = ""

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "field": self.field,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents and the breaking-change gate."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Scope:
    path: str
    method: str | None = None
    location: str | None = None


@dataclass(frozen=True)
class _Ctx:
    base_doc: Mapping[str, Any]
    cand_doc: Mapping[str, Any]


def compare_openapi(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("OpenAPI documents must be mappings")
    ctx = _Ctx(base_doc=base, cand_doc=candidate)
    out: list[OpenApiChange] = []

    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))
    for path in sorted(set(base_paths) | set(cand_paths)):
        scope = _Scope(path)
        if path not in cand_paths:
            _add(out, "path_removed", scope)
            continue
        if path not in base_paths:
            _add(out, "path_added", scope)
            continue
        base_item = _resolve(base_paths[path], base)[0]
        cand_item = _resolve(cand_paths[path], candidate)[0]
        base_methods = {m for m in HTTP_METHODS if m in base_item}
        cand_methods = {m for m in HTTP_METHODS if m in cand_item}
        for method in sorted(base_methods | cand_methods, key=_METHOD_ORDER.get):
            scope = _Scope(path, method)
            if method not in cand_methods:
                _add(out, "operation_removed", scope)
            elif method not in base_methods:
                _add(out, "operation_added", scope)
            else:
                _diff_operation(
                    out,
                    ctx,
                    scope,
                    base_item,
                    cand_item,
                    _mapping(_resolve(base_item[method], base)[0]),
                    _mapping(_resolve(cand_item[method], candidate)[0]),
                )

    changes = sorted(out, key=_sort_key)
    return OpenApiDiffReport(changes=tuple(changes))


def _sort_key(change: OpenApiChange) -> tuple[Any, ...]:
    method_index = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (
        change.path,
        method_index,
        change.location or "",
        change.field or "",
        change.kind,
        change.detail,
    )


def _add(
    out: list[OpenApiChange],
    kind: str,
    scope: _Scope,
    field: str | None = None,
    detail: str = "",
) -> None:
    out.append(
        OpenApiChange(
            kind=kind,
            severity=KIND_SEVERITY[kind],
            path=scope.path,
            method=scope.method,
            location=scope.location,
            field=field or None,
            detail=detail,
        )
    )


def _diff_operation(
    out: list[OpenApiChange],
    ctx: _Ctx,
    scope: _Scope,
    base_item: Mapping[str, Any],
    cand_item: Mapping[str, Any],
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    _diff_parameters(out, ctx, scope, base_item, cand_item, base_op, cand_op)
    _diff_request_body(out, ctx, scope, base_op, cand_op)
    _diff_responses(out, ctx, scope, base_op, cand_op)


def _parameters(
    item: Mapping[str, Any], op: Mapping[str, Any], doc: Mapping[str, Any]
) -> dict[tuple[str, str], tuple[Mapping[str, Any], bool]]:
    """Map ``(in, name)`` to ``(parameter, required)``; operation-level wins."""
    merged: dict[tuple[str, str], tuple[Mapping[str, Any], bool]] = {}
    raw = list(_sequence(item.get("parameters"))) + list(
        _sequence(op.get("parameters"))
    )
    for entry in raw:
        param = _resolve(entry, doc)[0]
        location, name = param.get("in"), param.get("name")
        if not isinstance(location, str) or not isinstance(name, str):
            continue
        required = location == "path" or param.get("required") is True
        merged[(location, name)] = (param, required)
    return merged


def _diff_parameters(
    out: list[OpenApiChange],
    ctx: _Ctx,
    scope: _Scope,
    base_item: Mapping[str, Any],
    cand_item: Mapping[str, Any],
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    base_params = _parameters(base_item, base_op, ctx.base_doc)
    cand_params = _parameters(cand_item, cand_op, ctx.cand_doc)
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        where = _Scope(scope.path, scope.method, f"{location}:{name}")
        if key not in cand_params:
            _add(out, "parameter_removed", where)
            continue
        cand_param, cand_required = cand_params[key]
        if key not in base_params:
            kind = "required_parameter_added" if cand_required else "parameter_added"
            _add(out, kind, where)
            continue
        base_param, base_required = base_params[key]
        if not base_required and cand_required:
            _add(out, "parameter_became_required", where)
        elif base_required and not cand_required:
            _add(out, "parameter_became_optional", where)
        _diff_schema(
            out,
            ctx,
            where,
            base_param.get("schema"),
            cand_param.get("schema"),
            _REQUEST,
            "",
            frozenset(),
        )


def _body_schema(container: Any, doc: Mapping[str, Any]) -> Any:
    """Schema of a request body or response: ``application/json`` if present."""
    node = _resolve(container, doc)[0]
    content = _mapping(node.get("content"))
    if not content:
        return None
    media_type = "application/json" if "application/json" in content else min(content)
    return _mapping(content[media_type]).get("schema")


def _diff_request_body(
    out: list[OpenApiChange],
    ctx: _Ctx,
    scope: _Scope,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    where = _Scope(scope.path, scope.method, "requestBody")
    base_body = base_op.get("requestBody")
    cand_body = cand_op.get("requestBody")
    if base_body is None and cand_body is None:
        return
    if cand_body is None:
        _add(out, "request_body_removed", where)
        return
    cand_node = _resolve(cand_body, ctx.cand_doc)[0]
    if base_body is None:
        kind = "request_body_required_added" if _is_true(cand_node, "required") else "request_body_added"
        _add(out, kind, where)
        return
    base_node = _resolve(base_body, ctx.base_doc)[0]
    base_required = _is_true(base_node, "required")
    cand_required = _is_true(cand_node, "required")
    if not base_required and cand_required:
        _add(out, "request_body_became_required", where)
    elif base_required and not cand_required:
        _add(out, "request_body_became_optional", where)
    _diff_schema(
        out,
        ctx,
        where,
        _body_schema(base_body, ctx.base_doc),
        _body_schema(cand_body, ctx.cand_doc),
        _REQUEST,
        "",
        frozenset(),
    )


def _diff_responses(
    out: list[OpenApiChange],
    ctx: _Ctx,
    scope: _Scope,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
    cand_responses = {str(k): v for k, v in _mapping(cand_op.get("responses")).items()}
    for code in sorted(set(base_responses) | set(cand_responses)):
        where = _Scope(scope.path, scope.method, f"response:{code}")
        if code not in cand_responses:
            _add(out, "response_status_removed", where)
        elif code not in base_responses:
            _add(out, "response_status_added", where)
        else:
            _diff_schema(
                out,
                ctx,
                where,
                _body_schema(base_responses[code], ctx.base_doc),
                _body_schema(cand_responses[code], ctx.cand_doc),
                _RESPONSE,
                "",
                frozenset(),
            )


def _diff_schema(
    out: list[OpenApiChange],
    ctx: _Ctx,
    scope: _Scope,
    base: Any,
    cand: Any,
    side: str,
    field: str,
    stack: frozenset[tuple[str | None, str | None]],
) -> None:
    """Compare two schemas, recursing into ``properties`` and ``items``.

    ``side`` says which way the document travels: ``request`` schemas are what
    clients send, ``response`` schemas are what clients read.  ``field`` is the
    dotted path of the schema inside the body, empty for the whole schema.
    """
    base_node, base_ref = _resolve(base, ctx.base_doc)
    cand_node, cand_ref = _resolve(cand, ctx.cand_doc)
    key = (base_ref, cand_ref)
    if key != (None, None):
        if key in stack:
            return
        stack = stack | {key}
    field_name = field or None

    _diff_type(out, scope, base_node, cand_node, field_name)
    _diff_enum(out, scope, base_node, cand_node, field_name)

    base_props = _mapping(base_node.get("properties"))
    cand_props = _mapping(cand_node.get("properties"))
    base_required = _required(base_node)
    cand_required = _required(cand_node)
    for name in sorted(set(base_props) | set(cand_props)):
        child = f"{field}.{name}" if field else name
        if name not in cand_props:
            kind = "request_field_removed" if side == _REQUEST else "response_property_removed"
            _add(out, kind, scope, child)
        elif name not in base_props:
            if side == _RESPONSE:
                _add(out, "response_property_added", scope, child)
            elif name in cand_required:
                _add(out, "request_field_required_added", scope, child)
            else:
                _add(out, "request_field_added", scope, child)
        else:
            if side == _REQUEST:
                if name in cand_required and name not in base_required:
                    _add(out, "request_field_became_required", scope, child)
                elif name in base_required and name not in cand_required:
                    _add(out, "request_field_became_optional", scope, child)
            _diff_schema(
                out,
                ctx,
                scope,
                base_props[name],
                cand_props[name],
                side,
                child,
                stack,
            )

    if "items" in base_node and "items" in cand_node:
        _diff_schema(
            out,
            ctx,
            scope,
            base_node["items"],
            cand_node["items"],
            side,
            f"{field}[]",
            stack,
        )


def _diff_type(
    out: list[OpenApiChange],
    scope: _Scope,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    field: str | None,
) -> None:
    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is None or cand_type is None:
        return
    if _stable(base_type) != _stable(cand_type):
        _add(
            out,
            "type_changed",
            scope,
            field,
            f"{_stable(base_type)} -> {_stable(cand_type)}",
        )


def _diff_enum(
    out: list[OpenApiChange],
    scope: _Scope,
    base: Mapping[str, Any],
    cand: Mapping[str, Any],
    field: str | None,
) -> None:
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        _add(out, "enum_narrowed", scope, field, "enum added")
        return
    if cand_enum is None:
        _add(out, "enum_widened", scope, field, "enum removed")
        return
    if not isinstance(base_enum, list) or not isinstance(cand_enum, list):
        return
    base_values = {_stable(v) for v in base_enum}
    cand_values = {_stable(v) for v in cand_enum}
    removed = sorted(base_values - cand_values)
    added = sorted(cand_values - base_values)
    if removed:
        _add(out, "enum_narrowed", scope, field, f"values removed: {', '.join(removed)}")
    if added:
        _add(out, "enum_widened", scope, field, f"values added: {', '.join(added)}")


def _resolve(node: Any, doc: Mapping[str, Any]) -> tuple[Mapping[str, Any], str | None]:
    """Follow local ``$ref`` pointers in ``doc``.

    Returns the target mapping (``{}`` when it is missing, external or cyclic)
    and the first pointer followed, which identifies the node for cycle checks.
    """
    first: str | None = None
    seen: set[str] = set()
    current = node
    while isinstance(current, Mapping) and isinstance(current.get("$ref"), str):
        pointer = current["$ref"]
        if first is None:
            first = pointer
        if not pointer.startswith("#/") or pointer in seen:
            return {}, first
        seen.add(pointer)
        current = _pointer_lookup(doc, pointer)
    return (current if isinstance(current, Mapping) else {}), first


def _pointer_lookup(doc: Any, pointer: str) -> Any:
    current: Any = doc
    for part in pointer[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            return None
    return current


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _required(node: Mapping[str, Any]) -> set[str]:
    return {name for name in _sequence(node.get("required")) if isinstance(name, str)}


def _is_true(node: Mapping[str, Any], key: str) -> bool:
    return node.get(key) is True


def _stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
