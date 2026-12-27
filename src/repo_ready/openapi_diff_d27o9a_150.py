"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiffResult` holding one
:class:`ChangeRecord` per difference, sorted deterministically, plus the
boolean gate verdict :attr:`OpenApiDiffResult.has_breaking_changes`.

Compared, in order:

* paths and HTTP methods (``path_added``, ``path_removed``,
  ``operation_added``, ``operation_removed``);
* parameters, matched by ``(in, name)`` with path-level parameters overridden
  by operation-level ones (``parameter_added``, ``parameter_removed``,
  ``parameter_required``, ``parameter_optional``);
* request bodies and their media types (``request_body_added``,
  ``request_body_removed``, ``request_body_required``,
  ``request_body_optional``, ``media_type_added``, ``media_type_removed``);
* response status codes and their media types (``response_added``,
  ``response_removed``, plus the media type kinds above);
* schemas, recursively through ``properties``, ``items``,
  ``additionalProperties`` and ``allOf``/``anyOf``/``oneOf`` (``type_changed``,
  ``enum_added``, ``enum_removed``, ``enum_narrowed``, ``enum_widened``,
  ``property_added``, ``property_removed``, ``property_required``,
  ``property_optional``, ``schema_shape_changed``).

Severity rules.  A change is *breaking* when an existing client may stop
working, and *non-breaking* when it only widens what clients may send or
relies on less of what they receive:

* removed paths, operations, parameters, status codes, media types and
  properties are breaking;
* a parameter, request body or request field that becomes required, or a
  new one that is required, is breaking; one that becomes optional is not;
* a type change is breaking;
* an enum that loses values is breaking (for requests and responses); an
  enum that gains values, or is removed altogether, is not; an enum added to
  a schema that had none is breaking, because it narrows the accepted or
  returned values;
* in a request schema, a property that becomes required or is added as
  required is breaking; in a response schema, a property that becomes
  required is not, and one that becomes optional is breaking because clients
  may rely on it;
* added paths, operations, status codes, media types and optional
  parameters, request bodies or properties are non-breaking.

A schema that is missing on one side is compared as ``{}`` (no constraints),
so a schema's properties are added or removed as a whole.  Combinator lists
(``allOf``/``anyOf``/``oneOf``) of different lengths, or present on only one
side, cannot be matched member by member and are reported as breaking
``schema_shape_changed``.  Local ``$ref`` pointers (``#/...``) are resolved
in each document; other references are compared as strings.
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
    "ChangeRecord",
    "OpenApiDiffResult",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_MAX_REF_DEPTH = 32
_COMBINATORS = ("allOf", "anyOf", "oneOf")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``path`` is the URL template; ``method`` is the lower-case HTTP method or
    ``None`` for path-level records.  ``target`` locates the change inside the
    operation, e.g. ``parameters.query.limit``, ``requestBody[application/json]``
    or ``responses[200][application/json].properties.address.zip``; it is empty
    for path and operation records.  ``detail`` is a human-readable summary.
    """

    kind: str
    severity: str
    path: str
    method: str | None
    target: str
    detail: str


@dataclass(frozen=True)
class OpenApiDiffResult:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one change is breaking."""
        return any(change.severity == BREAKING for change in self.changes)


class _Collector:
    """Accumulates change records for one operation or path."""

    def __init__(self) -> None:
        self.records: list[ChangeRecord] = []

    def add(
        self,
        kind: str,
        severity: str,
        path: str,
        method: str | None,
        target: str,
        detail: str,
    ) -> None:
        self.records.append(ChangeRecord(kind, severity, path, method, target, detail))


class _Context:
    """Per-comparison state: the two document roots and the current location."""

    def __init__(self, base_root: Mapping[str, Any], cand_root: Mapping[str, Any]) -> None:
        self.base_root = base_root
        self.cand_root = cand_root
        self.out = _Collector()
        self.path = ""
        self.method: str | None = None
        self.schema_stack: list[tuple[int, int]] = []


def compare_openapi(base: Mapping[str, Any] | str, candidate: Mapping[str, Any] | str) -> OpenApiDiffResult:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Each document is a mapping, as returned by :func:`json.loads`, or the JSON
    text itself.  Raises :class:`TypeError` for any other input.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    ctx = _Context(base_doc, cand_doc)

    base_paths = _mapping(base_doc.get("paths"))
    cand_paths = _mapping(cand_doc.get("paths"))

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            ctx.out.add("path_removed", BREAKING, path, None, "", f"path {path} was removed")
            continue
        if path not in base_paths:
            ctx.out.add("path_added", NON_BREAKING, path, None, "", f"path {path} was added")
            continue
        _compare_path_item(ctx, path, _mapping(base_paths[path]), _mapping(cand_paths[path]))

    records = sorted(ctx.out.records, key=_sort_key)
    return OpenApiDiffResult(changes=tuple(records))


def _load(document: Mapping[str, Any] | str, label: str) -> Mapping[str, Any]:
    if isinstance(document, str):
        document = json.loads(document)
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} document must be a mapping or JSON object text")
    return document


def _sort_key(record: ChangeRecord) -> tuple[str, int, str, str, str, str]:
    method_rank = -1 if record.method is None else _METHOD_ORDER[record.method]
    return (record.path, method_rank, record.target, record.kind, record.severity, record.detail)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _resolve(value: Any, root: Mapping[str, Any]) -> Any:
    """Follow local ``#/...`` ``$ref`` pointers; unresolvable refs are returned as-is."""
    for _ in range(_MAX_REF_DEPTH):
        if not isinstance(value, Mapping) or not isinstance(value.get("$ref"), str):
            return value
        ref = value["$ref"]
        if not ref.startswith("#/"):
            return value
        node: Any = root
        for segment in ref[2:].split("/"):
            segment = segment.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or segment not in node:
                return value
            node = node[segment]
        value = node
    return value


def _compare_path_item(ctx: _Context, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]) -> None:
    ctx.path = path
    base_shared = _resolve_list(base_item.get("parameters"), ctx.base_root)
    cand_shared = _resolve_list(cand_item.get("parameters"), ctx.cand_root)

    for method in HTTP_METHODS:
        in_base = method in base_item
        in_cand = method in cand_item
        if in_base and not in_cand:
            ctx.out.add("operation_removed", BREAKING, path, method, "", f"{method.upper()} {path} was removed")
        elif in_cand and not in_base:
            ctx.out.add("operation_added", NON_BREAKING, path, method, "", f"{method.upper()} {path} was added")
        elif in_base and in_cand:
            ctx.method = method
            _compare_operation(
                ctx,
                _mapping(base_item[method]),
                _mapping(cand_item[method]),
                _effective_parameters(base_shared, base_item[method], ctx.base_root),
                _effective_parameters(cand_shared, cand_item[method], ctx.cand_root),
            )
    ctx.method = None


def _resolve_list(value: Any, root: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [_mapping(_resolve(item, root)) for item in value]


def _effective_parameters(shared: list[Mapping[str, Any]], operation: Any, root: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Path-level parameters overridden by the operation's own, keyed by ``(in, name)``."""
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for param in shared + _resolve_list(_mapping(operation).get("parameters"), root):
        name, location = param.get("name"), param.get("in")
        if isinstance(name, str) and isinstance(location, str):
            params[(location, name)] = param
    return params


def _compare_operation(
    ctx: _Context,
    base_op: Mapping[str, Any],
    cand_op: Mapping[str, Any],
    base_params: dict[tuple[str, str], Mapping[str, Any]],
    cand_params: dict[tuple[str, str], Mapping[str, Any]],
) -> None:
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        target = f"parameters.{location}.{name}"
        base_param, cand_param = base_params.get(key), cand_params.get(key)
        if base_param is None:
            required = _param_required(cand_param)
            ctx.out.add(
                "parameter_added",
                BREAKING if required else NON_BREAKING,
                ctx.path,
                ctx.method,
                target,
                f"{'required' if required else 'optional'} parameter {name} ({location}) was added",
            )
        elif cand_param is None:
            ctx.out.add("parameter_removed", BREAKING, ctx.path, ctx.method, target, f"parameter {name} ({location}) was removed")
        else:
            base_req, cand_req = _param_required(base_param), _param_required(cand_param)
            if cand_req and not base_req:
                ctx.out.add("parameter_required", BREAKING, ctx.path, ctx.method, target, f"parameter {name} ({location}) became required")
            elif base_req and not cand_req:
                ctx.out.add("parameter_optional", NON_BREAKING, ctx.path, ctx.method, target, f"parameter {name} ({location}) became optional")
            _compare_schema(
                ctx,
                _mapping(base_param.get("schema")),
                _mapping(cand_param.get("schema")),
                "request",
                target,
            )

    _compare_request_body(ctx, base_op, cand_op)
    _compare_responses(ctx, base_op, cand_op)


def _param_required(param: Mapping[str, Any] | None) -> bool:
    if param is None:
        return False
    return param.get("in") == "path" or param.get("required") is True


def _compare_request_body(ctx: _Context, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
    base_body = _mapping(_resolve(base_op.get("requestBody"), ctx.base_root))
    cand_body = _mapping(_resolve(cand_op.get("requestBody"), ctx.cand_root))
    target = "requestBody"
    has_base, has_cand = "requestBody" in base_op, "requestBody" in cand_op
    if has_base and not has_cand:
        ctx.out.add("request_body_removed", BREAKING, ctx.path, ctx.method, target, "request body was removed")
        return
    if has_cand and not has_base:
        required = cand_body.get("required") is True
        ctx.out.add(
            "request_body_added",
            BREAKING if required else NON_BREAKING,
            ctx.path,
            ctx.method,
            target,
            f"{'required' if required else 'optional'} request body was added",
        )
        return
    if not has_base:
        return

    base_req, cand_req = base_body.get("required") is True, cand_body.get("required") is True
    if cand_req and not base_req:
        ctx.out.add("request_body_required", BREAKING, ctx.path, ctx.method, target, "request body became required")
    elif base_req and not cand_req:
        ctx.out.add("request_body_optional", NON_BREAKING, ctx.path, ctx.method, target, "request body became optional")
    _compare_content(ctx, target, base_body.get("content"), cand_body.get("content"), "request")


def _compare_responses(ctx: _Context, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
    base_responses = _mapping(base_op.get("responses"))
    cand_responses = _mapping(cand_op.get("responses"))
    for status in sorted(set(base_responses) | set(cand_responses)):
        target = f"responses[{status}]"
        if status not in cand_responses:
            ctx.out.add("response_removed", BREAKING, ctx.path, ctx.method, target, f"response {status} was removed")
        elif status not in base_responses:
            ctx.out.add("response_added", NON_BREAKING, ctx.path, ctx.method, target, f"response {status} was added")
        else:
            base_resp = _mapping(_resolve(base_responses[status], ctx.base_root))
            cand_resp = _mapping(_resolve(cand_responses[status], ctx.cand_root))
            _compare_content(ctx, target, base_resp.get("content"), cand_resp.get("content"), "response")


def _compare_content(ctx: _Context, target: str, base_content: Any, cand_content: Any, direction: str) -> None:
    base_types = _mapping(base_content)
    cand_types = _mapping(cand_content)
    for media in sorted(set(base_types) | set(cand_types)):
        media_target = f"{target}[{media}]"
        if media not in cand_types:
            ctx.out.add("media_type_removed", BREAKING, ctx.path, ctx.method, media_target, f"media type {media} was removed")
        elif media not in base_types:
            ctx.out.add("media_type_added", NON_BREAKING, ctx.path, ctx.method, media_target, f"media type {media} was added")
        else:
            _compare_schema(
                ctx,
                _mapping(_mapping(base_types[media]).get("schema")),
                _mapping(_mapping(cand_types[media]).get("schema")),
                direction,
                media_target,
            )


def _compare_schema(ctx: _Context, base: Any, cand: Any, direction: str, target: str) -> None:
    """Diff two schemas; ``direction`` is ``"request"`` or ``"response"``."""
    base = _resolve(base, ctx.base_root)
    cand = _resolve(cand, ctx.cand_root)
    base = base if isinstance(base, Mapping) else {}
    cand = cand if isinstance(cand, Mapping) else {}

    if "$ref" in base or "$ref" in cand:
        if base.get("$ref") != cand.get("$ref"):
            ctx.out.add("schema_shape_changed", BREAKING, ctx.path, ctx.method, target, "unresolved schema reference changed")
        return

    pair = (id(base), id(cand))
    if pair in ctx.schema_stack:
        return
    ctx.schema_stack.append(pair)
    try:
        _compare_schema_node(ctx, base, cand, direction, target)
    finally:
        ctx.schema_stack.pop()


def _compare_schema_node(ctx: _Context, base: Mapping[str, Any], cand: Mapping[str, Any], direction: str, target: str) -> None:
    if "type" in base and "type" in cand and base["type"] != cand["type"]:
        ctx.out.add(
            "type_changed",
            BREAKING,
            ctx.path,
            ctx.method,
            target,
            f"type changed from {_dump(base['type'])} to {_dump(cand['type'])}",
        )

    _compare_enum(ctx, base, cand, target)
    _compare_properties(ctx, base, cand, direction, target)

    if "items" in base or "items" in cand:
        _compare_schema(ctx, base.get("items"), cand.get("items"), direction, f"{target}.items")
    if isinstance(base.get("additionalProperties"), Mapping) or isinstance(cand.get("additionalProperties"), Mapping):
        _compare_schema(
            ctx,
            base.get("additionalProperties"),
            cand.get("additionalProperties"),
            direction,
            f"{target}.additionalProperties",
        )

    for keyword in _COMBINATORS:
        base_members = base.get(keyword)
        cand_members = cand.get(keyword)
        if base_members is None and cand_members is None:
            continue
        if not (isinstance(base_members, list) and isinstance(cand_members, list)) or len(base_members) != len(cand_members):
            ctx.out.add(
                "schema_shape_changed",
                BREAKING,
                ctx.path,
                ctx.method,
                f"{target}.{keyword}",
                f"{keyword} members cannot be matched between versions",
            )
            continue
        for index, (base_member, cand_member) in enumerate(zip(base_members, cand_members)):
            _compare_schema(ctx, base_member, cand_member, direction, f"{target}.{keyword}[{index}]")


def _compare_enum(ctx: _Context, base: Mapping[str, Any], cand: Mapping[str, Any], target: str) -> None:
    if "enum" not in base and "enum" not in cand:
        return
    if "enum" not in base:
        ctx.out.add("enum_added", BREAKING, ctx.path, ctx.method, target, f"enum {_dump(cand['enum'])} was added")
        return
    if "enum" not in cand:
        ctx.out.add("enum_removed", NON_BREAKING, ctx.path, ctx.method, target, "enum was removed")
        return
    base_values = _as_list(base["enum"])
    cand_values = _as_list(cand["enum"])
    removed = [value for value in base_values if value not in cand_values]
    added = [value for value in cand_values if value not in base_values]
    if removed:
        ctx.out.add("enum_narrowed", BREAKING, ctx.path, ctx.method, target, f"enum lost values {_dump(removed)}")
    if added:
        ctx.out.add("enum_widened", NON_BREAKING, ctx.path, ctx.method, target, f"enum gained values {_dump(added)}")


def _compare_properties(ctx: _Context, base: Mapping[str, Any], cand: Mapping[str, Any], direction: str, target: str) -> None:
    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_required = _required_names(base)
    cand_required = _required_names(cand)

    for name in sorted(set(base_props) | set(cand_props) | base_required | cand_required):
        field_target = f"{target}.properties.{name}"
        in_base, in_cand = name in base_props, name in cand_props
        base_req, cand_req = name in base_required, name in cand_required
        if in_base and not in_cand:
            ctx.out.add("property_removed", BREAKING, ctx.path, ctx.method, field_target, f"property {name} was removed")
            continue
        if in_cand and not in_base:
            severity = BREAKING if (direction == "request" and cand_req) else NON_BREAKING
            ctx.out.add(
                "property_added",
                severity,
                ctx.path,
                ctx.method,
                field_target,
                f"{'required' if cand_req else 'optional'} property {name} was added",
            )
            continue
        if cand_req and not base_req:
            severity = BREAKING if direction == "request" else NON_BREAKING
            ctx.out.add("property_required", severity, ctx.path, ctx.method, field_target, f"property {name} became required")
        elif base_req and not cand_req:
            severity = NON_BREAKING if direction == "request" else BREAKING
            ctx.out.add("property_optional", severity, ctx.path, ctx.method, field_target, f"property {name} became optional")
        if in_base and in_cand:
            _compare_schema(ctx, base_props[name], cand_props[name], direction, field_target)


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True)
