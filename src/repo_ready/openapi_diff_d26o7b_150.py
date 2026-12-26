"""Compare two OpenAPI 3.x documents and classify API changes.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
OpenAPI document (already-parsed dicts) and reports every difference it
understands, each as an :class:`OpenApiChange` classified as ``"breaking"``
or ``"non_breaking"``.  The result is an :class:`OpenApiDiffReport` whose
``has_breaking_changes`` flag is the gate verdict.

Scope (an OpenAPI subset):

- paths, HTTP methods (operations), and path-level parameters merged into
  each operation;
- operation parameters, keyed by ``(name, in)``;
- request bodies and response status codes, with their media types;
- schemas: ``type``, ``enum``, object ``properties`` / ``required`` and
  ``items``, recursively.  Local ``$ref`` pointers (``#/...``) are followed.
  ``allOf`` / ``oneOf`` / ``anyOf`` and ``additionalProperties`` are not
  compared.

Classification.  Direction matters for schemas: a *request* schema describes
what clients may send, a *response* schema what the server may return.

Breaking:

``path_removed``, ``operation_removed``, ``response_status_removed``,
``media_type_removed``, ``request_body_removed``
    An endpoint, status code or media type clients may rely on is gone.
``parameter_added_required``, ``parameter_became_required``
    Clients must now send a parameter they did not have to send before.
``request_body_added_required``, ``request_body_became_required``
    Clients must now send a body they did not have to send before.
``request_field_added_required``, ``request_field_became_required``
    Clients must now send a request field they did not have to send before.
``response_property_removed``
    Clients reading a response property no longer receive it.
``type_changed``
    The type of a parameter, field or body changed.
``enum_value_removed``, ``enum_introduced``
    The set of allowed values narrowed.  This applies to request and response
    schemas alike.

Non-breaking:

``path_added``, ``operation_added``, ``response_status_added``,
``media_type_added``, ``response_property_added``
    Something new is offered; existing clients are unaffected.
``parameter_added``, ``request_body_added``, ``request_field_added``
    A new optional input; clients need not send it.
``parameter_removed``, ``request_field_removed``
    An input clients may still send is no longer read.
``parameter_became_optional``, ``request_body_became_optional``,
``request_field_became_optional``
    Clients are required to send less than before.
``enum_value_added``, ``enum_removed``
    The set of allowed values widened.

Changes are returned sorted by ``(location, kind, detail)``, so the same two
documents always produce the same report.  Locations are readable strings
such as ``GET /users/{id} parameters[id:path]`` or
``POST /users requestBody[application/json].address.zip``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

HTTP_METHODS = (
    "delete",
    "get",
    "head",
    "options",
    "patch",
    "post",
    "put",
    "trace",
)

_REQUEST = "request"
_RESPONSE = "response"
_MAX_REF_DEPTH = 32

_SEVERITY_BY_KIND = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "parameter_added": NON_BREAKING,
    "parameter_added_required": BREAKING,
    "parameter_became_required": BREAKING,
    "parameter_became_optional": NON_BREAKING,
    "request_body_removed": BREAKING,
    "request_body_added": NON_BREAKING,
    "request_body_added_required": BREAKING,
    "request_body_became_required": BREAKING,
    "request_body_became_optional": NON_BREAKING,
    "media_type_removed": BREAKING,
    "media_type_added": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "request_field_added": NON_BREAKING,
    "request_field_added_required": BREAKING,
    "request_field_became_required": BREAKING,
    "request_field_became_optional": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "type_changed": BREAKING,
    "enum_value_removed": BREAKING,
    "enum_introduced": BREAKING,
    "enum_value_added": NON_BREAKING,
    "enum_removed": NON_BREAKING,
}


@dataclass(frozen=True)
class OpenApiChange:
    """One classified difference between two OpenAPI documents."""

    kind: str
    severity: str
    location: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "has_breaking_changes",
            any(change.severity == BREAKING for change in self.changes),
        )

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Collector:
    """Accumulates changes for one comparison."""

    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]):
        self.base_doc = base
        self.cand_doc = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, kind: str, location: str, detail: str = "") -> None:
        self.changes.append(
            OpenApiChange(
                kind=kind,
                severity=_SEVERITY_BY_KIND[kind],
                location=location,
                detail=detail,
            )
        )


def compare_openapi(
    base: Mapping[str, Any], candidate: Mapping[str, Any]
) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Both arguments must be mappings (parsed OpenAPI documents).  A document
    without ``paths`` is treated as having none.  Raises :class:`TypeError`
    for anything else.
    """
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    collector = _Collector(base, candidate)
    base_paths = _mapping(base.get("paths"), "paths")
    cand_paths = _mapping(candidate.get("paths"), "paths")

    for path in sorted(base_paths):
        if path not in cand_paths:
            collector.add("path_removed", path)
            continue
        base_item = _mapping(base_paths[path], f"paths[{path}]")
        cand_item = _mapping(cand_paths[path], f"paths[{path}]")
        base_ops = _operations(base_item)
        cand_ops = _operations(cand_item)
        for method in sorted(base_ops):
            location = f"{method.upper()} {path}"
            if method not in cand_ops:
                collector.add("operation_removed", location)
                continue
            _diff_operation(
                collector,
                location,
                base_item,
                base_ops[method],
                cand_item,
                cand_ops[method],
            )
        for method in sorted(cand_ops):
            if method not in base_ops:
                collector.add("operation_added", f"{method.upper()} {path}")

    for path in sorted(cand_paths):
        if path not in base_paths:
            collector.add("path_added", path)

    changes = sorted(
        collector.changes, key=lambda c: (c.location, c.kind, c.detail)
    )
    return OpenApiDiffReport(changes=tuple(changes))


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _operations(path_item: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    ops: dict[str, Mapping[str, Any]] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            ops[method] = _mapping(path_item[method], method)
    return ops


def _resolve(obj: Any, doc: Mapping[str, Any]) -> Any:
    """Follow local ``$ref`` pointers.  Returns ``None`` if unresolvable."""
    for _ in range(_MAX_REF_DEPTH):
        if not isinstance(obj, Mapping):
            return None
        ref = obj.get("$ref")
        if not isinstance(ref, str):
            return obj
        if not ref.startswith("#/"):
            return None
        node: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or part not in node:
                return None
            node = node[part]
        obj = node
    return None


def _effective_parameters(
    path_item: Mapping[str, Any],
    operation: Mapping[str, Any],
    doc: Mapping[str, Any],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Path-level parameters overridden by operation-level ones."""
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            param = _resolve(raw, doc)
            if not isinstance(param, Mapping):
                continue
            name, where = param.get("name"), param.get("in")
            if isinstance(name, str) and isinstance(where, str):
                params[(name, where)] = param
    return params


def _diff_operation(
    collector: _Collector,
    location: str,
    base_item: Mapping[str, Any],
    base_op: Mapping[str, Any],
    cand_item: Mapping[str, Any],
    cand_op: Mapping[str, Any],
) -> None:
    _diff_parameters(
        collector,
        location,
        _effective_parameters(base_item, base_op, collector.base_doc),
        _effective_parameters(cand_item, cand_op, collector.cand_doc),
    )
    _diff_request_body(
        collector,
        location,
        _resolve(base_op.get("requestBody"), collector.base_doc),
        _resolve(cand_op.get("requestBody"), collector.cand_doc),
    )
    _diff_responses(
        collector,
        location,
        _mapping(base_op.get("responses"), "responses"),
        _mapping(cand_op.get("responses"), "responses"),
    )


def _diff_parameters(
    collector: _Collector,
    location: str,
    base: Mapping[tuple[str, str], Mapping[str, Any]],
    cand: Mapping[tuple[str, str], Mapping[str, Any]],
) -> None:
    for key in sorted(base):
        name, where = key
        loc = f"{location} parameters[{name}:{where}]"
        if key not in cand:
            collector.add("parameter_removed", loc)
            continue
        b_req = bool(base[key].get("required", False))
        c_req = bool(cand[key].get("required", False))
        if c_req and not b_req:
            collector.add("parameter_became_required", loc)
        elif b_req and not c_req:
            collector.add("parameter_became_optional", loc)
        _diff_schema(
            collector,
            base[key].get("schema"),
            cand[key].get("schema"),
            _REQUEST,
            loc,
            set(),
        )
    for key in sorted(cand):
        if key not in base:
            name, where = key
            loc = f"{location} parameters[{name}:{where}]"
            if cand[key].get("required", False):
                collector.add("parameter_added_required", loc)
            else:
                collector.add("parameter_added", loc)


def _diff_request_body(
    collector: _Collector,
    location: str,
    base: Any,
    cand: Any,
) -> None:
    loc = f"{location} requestBody"
    if base is None and cand is None:
        return
    if base is None:
        if isinstance(cand, Mapping) and cand.get("required", False):
            collector.add("request_body_added_required", loc)
        else:
            collector.add("request_body_added", loc)
        return
    if cand is None:
        collector.add("request_body_removed", loc)
        return
    b_req = bool(base.get("required", False))
    c_req = bool(cand.get("required", False))
    if c_req and not b_req:
        collector.add("request_body_became_required", loc)
    elif b_req and not c_req:
        collector.add("request_body_became_optional", loc)
    _diff_content(
        collector,
        loc,
        base.get("content"),
        cand.get("content"),
        _REQUEST,
    )


def _diff_responses(
    collector: _Collector,
    location: str,
    base: Mapping[Any, Any],
    cand: Mapping[Any, Any],
) -> None:
    base_codes = {str(k): v for k, v in base.items()}
    cand_codes = {str(k): v for k, v in cand.items()}
    for code in sorted(base_codes):
        loc = f"{location} responses[{code}]"
        if code not in cand_codes:
            collector.add("response_status_removed", loc)
            continue
        base_resp = _resolve(base_codes[code], collector.base_doc)
        cand_resp = _resolve(cand_codes[code], collector.cand_doc)
        _diff_content(
            collector,
            loc,
            base_resp.get("content") if isinstance(base_resp, Mapping) else None,
            cand_resp.get("content") if isinstance(cand_resp, Mapping) else None,
            _RESPONSE,
        )
    for code in sorted(cand_codes):
        if code not in base_codes:
            collector.add("response_status_added", f"{location} responses[{code}]")


def _diff_content(
    collector: _Collector,
    location: str,
    base: Any,
    cand: Any,
    direction: str,
) -> None:
    base_content = base if isinstance(base, Mapping) else {}
    cand_content = cand if isinstance(cand, Mapping) else {}
    for media in sorted(base_content):
        loc = f"{location}[{media}]"
        if media not in cand_content:
            collector.add("media_type_removed", loc)
            continue
        b_media = base_content[media] if isinstance(base_content[media], Mapping) else {}
        c_media = cand_content[media] if isinstance(cand_content[media], Mapping) else {}
        _diff_schema(
            collector,
            b_media.get("schema"),
            c_media.get("schema"),
            direction,
            loc,
            set(),
        )
    for media in sorted(cand_content):
        if media not in base_content:
            collector.add("media_type_added", f"{location}[{media}]")


def _diff_schema(
    collector: _Collector,
    base: Any,
    cand: Any,
    direction: str,
    loc: str,
    stack: set[tuple[int, int]],
) -> None:
    b = _resolve(base, collector.base_doc)
    c = _resolve(cand, collector.cand_doc)
    if b is None or c is None:
        return
    pair = (id(b), id(c))
    if pair in stack:
        return
    stack.add(pair)
    try:
        _diff_schema_pair(collector, b, c, direction, loc, stack)
    finally:
        stack.discard(pair)


def _diff_schema_pair(
    collector: _Collector,
    b: Mapping[str, Any],
    c: Mapping[str, Any],
    direction: str,
    loc: str,
    stack: set[tuple[int, int]],
) -> None:
    b_type, c_type = b.get("type"), c.get("type")
    if b_type is not None and c_type is not None and b_type != c_type:
        collector.add(
            "type_changed", loc, f"{_dump(b_type)} -> {_dump(c_type)}"
        )

    b_enum, c_enum = b.get("enum"), c.get("enum")
    if isinstance(b_enum, list) and isinstance(c_enum, list):
        removed = [v for v in b_enum if v not in c_enum]
        added = [v for v in c_enum if v not in b_enum]
        if removed:
            collector.add("enum_value_removed", loc, _join(removed))
        if added:
            collector.add("enum_value_added", loc, _join(added))
    elif isinstance(c_enum, list):
        collector.add("enum_introduced", loc, _join(c_enum))
    elif isinstance(b_enum, list):
        collector.add("enum_removed", loc, _join(b_enum))

    b_props = _mapping(b.get("properties"), "properties")
    c_props = _mapping(c.get("properties"), "properties")
    b_req = _required_set(b)
    c_req = _required_set(c)
    for name in sorted(b_props):
        field_loc = f"{loc}.{name}"
        if name not in c_props:
            if direction == _REQUEST:
                collector.add("request_field_removed", field_loc)
            else:
                collector.add("response_property_removed", field_loc)
            continue
        if direction == _REQUEST:
            if name in c_req and name not in b_req:
                collector.add("request_field_became_required", field_loc)
            elif name in b_req and name not in c_req:
                collector.add("request_field_became_optional", field_loc)
        _diff_schema(
            collector, b_props[name], c_props[name], direction, field_loc, stack
        )
    for name in sorted(c_props):
        if name in b_props:
            continue
        field_loc = f"{loc}.{name}"
        if direction == _REQUEST:
            if name in c_req:
                collector.add("request_field_added_required", field_loc)
            else:
                collector.add("request_field_added", field_loc)
        else:
            collector.add("response_property_added", field_loc)

    if isinstance(b.get("items"), Mapping) and isinstance(c.get("items"), Mapping):
        _diff_schema(
            collector, b["items"], c["items"], direction, f"{loc}[]", stack
        )


def _required_set(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if isinstance(required, list):
        return {r for r in required if isinstance(r, str)}
    return set()


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _join(values: list[Any]) -> str:
    return ", ".join(sorted(_dump(v) for v in values))
