"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, or the JSON text of one) and returns an
:class:`ApiDiffReport` holding one :class:`ApiChange` per difference in:

- paths and HTTP methods (operations);
- parameters, keyed by ``(in, name)``; path-level parameters are merged
  into each operation's own, and a path parameter is always required;
- request bodies: presence, ``required`` flag, media types and schemas;
- responses: status codes, media types and schemas.

Schemas are compared recursively through ``properties`` and ``items``.
``allOf`` members are merged into the schema they belong to.  Local
``$ref`` pointers (``#/...``) are resolved on both sides, and a pair of
references already being compared is not descended into again, so
recursive schemas terminate.  ``oneOf``/``anyOf`` are not compared, and
neither are headers, ``content`` on parameters, callbacks or links.

Classification (``breaking`` is ``True`` for the kinds in
:data:`BREAKING_KINDS`, ``False`` for those in :data:`NON_BREAKING_KINDS`):

- Breaking: removed paths, operations, status codes, response media types
  and response properties; a removed request media type; a parameter or
  request body that is newly required, or a required parameter and request
  field newly declared; a request field, parameter or body that became
  required; a response property that became optional; a type change; an
  enum that narrowed, or that was added where there was none.
- Non-breaking: added paths, operations, status codes, media types and
  properties; a removed parameter, request body or request field; a
  parameter, body or field that became optional; a response property that
  became required; an enum that gained a value or was removed altogether.

The request and response rules differ only for properties, required flags
and the presence of a response property.  Changes come back sorted by path,
HTTP method (in :data:`HTTP_METHODS` order), status code, location, target,
kind and message, so the report depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "ApiChange",
    "ApiDiffReport",
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "compare_openapi",
]

#: Kinds of change that break existing clients.
BREAKING_KINDS = (
    "path_removed",
    "operation_removed",
    "response_removed",
    "response_media_type_removed",
    "request_media_type_removed",
    "required_parameter_added",
    "parameter_became_required",
    "request_body_required_added",
    "request_body_became_required",
    "request_field_required_added",
    "request_field_became_required",
    "response_field_removed",
    "response_field_became_optional",
    "enum_narrowed",
    "type_changed",
)

#: Kinds of change that leave existing clients working.
NON_BREAKING_KINDS = (
    "path_added",
    "operation_added",
    "response_added",
    "response_media_type_added",
    "request_media_type_added",
    "parameter_added",
    "parameter_removed",
    "parameter_became_optional",
    "request_body_added",
    "request_body_removed",
    "request_body_became_optional",
    "request_field_added",
    "request_field_removed",
    "request_field_became_optional",
    "response_field_added",
    "response_field_became_required",
    "enum_widened",
    "enum_removed",
)

#: Every change kind, in the order the kinds are documented above.
CHANGE_KINDS = BREAKING_KINDS + NON_BREAKING_KINDS

_BREAKING = {kind: True for kind in BREAKING_KINDS} | {kind: False for kind in NON_BREAKING_KINDS}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_SCHEMA_KEYS = ("type", "enum", "items")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``location`` is ``path``, ``operation``, ``parameter``, ``request`` or
    ``response``.  ``method`` is set for operation-level and below, ``status``
    for responses.  ``target`` names the thing that changed: ``in:name`` for a
    parameter, a media type for a media-type change, and
    ``<media type>#<field path>`` for a schema field (``#`` alone for the root
    schema of a media type).  Fields use dots, and ``[]`` marks array items.
    """

    kind: str
    breaking: bool
    location: str
    path: str
    method: str | None
    status: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ApiDiffReport:
    """Sorted changes between two documents, with the gate verdict."""

    changes: tuple[ApiChange, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass
class _Ctx:
    """Where a comparison happens and where its changes go."""

    base_root: Mapping
    cand_root: Mapping
    path: str
    method: str | None
    location: str
    out: list[ApiChange]
    status: str | None = None

    def add(self, kind: str, target: str | None, message: str) -> None:
        self.out.append(
            ApiChange(
                kind=kind,
                breaking=_BREAKING[kind],
                location=self.location,
                path=self.path,
                method=self.method,
                status=self.status,
                target=target,
                message=message,
            )
        )


def compare_openapi(base: object, candidate: object) -> ApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted report.

    Each argument is a mapping or the JSON text of an OpenAPI document.
    Raises :class:`ValueError` for text that is not JSON, a document that is
    not a mapping, or a malformed or unresolvable part, and :class:`TypeError`
    for any other argument type.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    base_paths = _paths(base_doc, "base")
    cand_paths = _paths(cand_doc, "candidate")

    out: list[ApiChange] = []
    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            out.append(_path_change("path_removed", path, f"path {path} was removed"))
        elif path not in base_paths:
            out.append(_path_change("path_added", path, f"path {path} was added"))
        else:
            _compare_path_item(base_paths[path], cand_paths[path], path, base_doc, cand_doc, out)

    changes = tuple(sorted(out, key=_sort_key))
    return ApiDiffReport(changes=changes)


def _path_change(kind: str, path: str, message: str) -> ApiChange:
    return ApiChange(
        kind=kind,
        breaking=_BREAKING[kind],
        location="path",
        path=path,
        method=None,
        status=None,
        target=None,
        message=message,
    )


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1) if change.method else -1,
        change.method or "",
        change.status or "",
        change.location,
        change.target or "",
        change.kind,
        change.message,
    )


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
        if not isinstance(document, Mapping):
            raise ValueError(f"{label} must be an OpenAPI mapping, not {type(document).__name__}")
    elif not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping or JSON text, not {type(document).__name__}")
    return document


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths") or {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} paths must be a mapping")
    return paths


def _mapping(value: object, what: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping")
    return value


def _pointer(root: Mapping, ref: str) -> object:
    node: object = root
    for raw in ref[2:].split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or key not in node:
            raise ValueError(f"unresolvable $ref {ref}")
        node = node[key]
    return node


def _resolve(node: object, root: Mapping) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last reference."""
    ref: str | None = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        target = node["$ref"]
        if not isinstance(target, str) or not target.startswith("#/"):
            raise ValueError(f"unsupported $ref {target!r}: only local #/ pointers are supported")
        if target in seen:
            raise ValueError(f"circular $ref {target}")
        seen.add(target)
        ref = target
        node = _pointer(root, target)
    return node, ref


def _flatten(schema: object, root: Mapping, seen: frozenset = frozenset()) -> dict:
    """Return the schema's own keywords with ``allOf`` members merged in."""
    node, ref = _resolve(schema, root)
    if ref is not None:
        if ref in seen:
            raise ValueError(f"circular allOf through {ref}")
        seen = seen | {ref}
    if not isinstance(node, Mapping):
        return {"properties": {}, "required": set()}

    result: dict = {key: node[key] for key in _SCHEMA_KEYS if key in node}
    properties: dict = dict(_mapping(node.get("properties"), "properties"))
    required = set(node.get("required") or [])
    for member in node.get("allOf") or []:
        flat = _flatten(member, root, seen)
        for key in _SCHEMA_KEYS:
            if key in flat and key not in result:
                result[key] = flat[key]
        for name, sub in flat["properties"].items():
            if name in properties:
                properties[name] = {"allOf": [properties[name], sub]}
            else:
                properties[name] = sub
        required |= flat["required"]
    result["properties"] = properties
    result["required"] = required
    return result


def _type_of(flat: dict) -> tuple | None:
    value = flat.get("type")
    if value is None:
        return None
    return tuple(sorted(value)) if isinstance(value, (list, tuple)) else (value,)


def _enum_values(flat: dict) -> set[str] | None:
    if "enum" not in flat:
        return None
    return {json.dumps(value, sort_keys=True) for value in flat["enum"] or []}


def _join(dotted: str | None, name: str) -> str:
    return name if not dotted else f"{dotted}.{name}"


def _compare_schema(
    base: object,
    cand: object,
    ctx: _Ctx,
    container: str,
    dotted: str | None,
    request: bool,
    stack: frozenset = frozenset(),
) -> None:
    """Compare two schemas; ``request`` selects the client-sends or client-reads rules."""
    base_raw, base_ref = _resolve(base, ctx.base_root)
    cand_raw, cand_ref = _resolve(cand, ctx.cand_root)
    if base_ref is not None or cand_ref is not None:
        key = (base_ref, cand_ref)
        if key in stack:
            return
        stack = stack | {key}

    base_flat = _flatten(base_raw, ctx.base_root)
    cand_flat = _flatten(cand_raw, ctx.cand_root)
    target = container if dotted is None else f"{container}#{dotted}"

    base_type, cand_type = _type_of(base_flat), _type_of(cand_flat)
    if base_type != cand_type:
        ctx.add(
            "type_changed",
            target,
            f"{target}: type changed from {_show(base_type)} to {_show(cand_type)}",
        )

    base_enum, cand_enum = _enum_values(base_flat), _enum_values(cand_flat)
    if base_enum is None and cand_enum is not None:
        ctx.add("enum_narrowed", target, f"{target}: enum constraint added")
    elif base_enum is not None and cand_enum is None:
        ctx.add("enum_removed", target, f"{target}: enum constraint removed")
    elif base_enum is not None and cand_enum is not None:
        removed = sorted(base_enum - cand_enum)
        added = sorted(cand_enum - base_enum)
        if removed:
            ctx.add("enum_narrowed", target, f"{target}: enum values removed {removed}")
        elif added:
            ctx.add("enum_widened", target, f"{target}: enum values added {added}")

    base_props, cand_props = base_flat["properties"], cand_flat["properties"]
    base_req, cand_req = base_flat["required"], cand_flat["required"]

    for name in sorted(set(base_props) - set(cand_props)):
        field_path = _join(dotted, name)
        if request:
            ctx.add(
                "request_field_removed",
                f"{container}#{field_path}",
                f"{container}#{field_path}: request field removed",
            )
        else:
            ctx.add(
                "response_field_removed",
                f"{container}#{field_path}",
                f"{container}#{field_path}: response property removed",
            )

    for name in sorted(set(cand_props) - set(base_props)):
        field_path = _join(dotted, name)
        if request and name in cand_req:
            ctx.add(
                "request_field_required_added",
                f"{container}#{field_path}",
                f"{container}#{field_path}: required request field added",
            )
        elif request:
            ctx.add(
                "request_field_added",
                f"{container}#{field_path}",
                f"{container}#{field_path}: optional request field added",
            )
        else:
            ctx.add(
                "response_field_added",
                f"{container}#{field_path}",
                f"{container}#{field_path}: response property added",
            )

    for name in sorted(set(base_props) & set(cand_props)):
        field_path = _join(dotted, name)
        was_required, now_required = name in base_req, name in cand_req
        if was_required != now_required:
            if request:
                if now_required:
                    ctx.add(
                        "request_field_became_required",
                        f"{container}#{field_path}",
                        f"{container}#{field_path}: request field became required",
                    )
                else:
                    ctx.add(
                        "request_field_became_optional",
                        f"{container}#{field_path}",
                        f"{container}#{field_path}: request field became optional",
                    )
            else:
                if now_required:
                    ctx.add(
                        "response_field_became_required",
                        f"{container}#{field_path}",
                        f"{container}#{field_path}: response property became required",
                    )
                else:
                    ctx.add(
                        "response_field_became_optional",
                        f"{container}#{field_path}",
                        f"{container}#{field_path}: response property became optional",
                    )
        _compare_schema(
            base_props[name], cand_props[name], ctx, container, field_path, request, stack
        )

    if "items" in base_flat and "items" in cand_flat:
        _compare_schema(
            base_flat["items"],
            cand_flat["items"],
            ctx,
            container,
            f"{dotted or ''}[]",
            request,
            stack,
        )


def _show(value: tuple | None) -> str:
    return "unspecified" if value is None else "/".join(value)


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _parameters(item: Mapping, operation: Mapping, root: Mapping) -> dict:
    """Effective parameters keyed by ``(in, name)``; operation overrides path level."""
    result: dict = {}
    for source in (item.get("parameters") or [], operation.get("parameters") or []):
        for raw in source:
            parameter, _ = _resolve(raw, root)
            if not isinstance(parameter, Mapping) or "name" not in parameter or "in" not in parameter:
                raise ValueError("parameter must be a mapping with name and in")
            result[(parameter["in"], parameter["name"])] = parameter
    return result


def _content(body: Mapping, what: str) -> Mapping:
    return _mapping(body.get("content"), f"{what} content")


def _compare_content(
    base_body: Mapping,
    cand_body: Mapping,
    ctx: _Ctx,
    request: bool,
    removed_kind: str,
    added_kind: str,
) -> None:
    base_content = _content(base_body, "base")
    cand_content = _content(cand_body, "candidate")
    for media in sorted(set(base_content) - set(cand_content)):
        ctx.add(removed_kind, media, f"{media}: media type removed")
    for media in sorted(set(cand_content) - set(base_content)):
        ctx.add(added_kind, media, f"{media}: media type added")
    for media in sorted(set(base_content) & set(cand_content)):
        base_media = _mapping(base_content[media], f"{media} media type")
        cand_media = _mapping(cand_content[media], f"{media} media type")
        if "schema" not in base_media and "schema" not in cand_media:
            continue
        _compare_schema(
            base_media.get("schema", {}),
            cand_media.get("schema", {}),
            ctx,
            media,
            None,
            request,
        )


def _compare_path_item(
    base_item: object,
    cand_item: object,
    path: str,
    base_doc: Mapping,
    cand_doc: Mapping,
    out: list[ApiChange],
) -> None:
    base_item = _mapping(base_item, f"path {path}")
    cand_item = _mapping(cand_item, f"path {path}")
    base_methods = {method for method in HTTP_METHODS if method in base_item}
    cand_methods = {method for method in HTTP_METHODS if method in cand_item}

    for method in sorted(base_methods - cand_methods, key=_METHOD_ORDER.get):
        out.append(
            _operation_change("operation_removed", path, method, f"{method.upper()} {path} was removed")
        )
    for method in sorted(cand_methods - base_methods, key=_METHOD_ORDER.get):
        out.append(
            _operation_change("operation_added", path, method, f"{method.upper()} {path} was added")
        )
    for method in sorted(base_methods & cand_methods, key=_METHOD_ORDER.get):
        base_op = _mapping(base_item[method], f"{method.upper()} {path}")
        cand_op = _mapping(cand_item[method], f"{method.upper()} {path}")
        _compare_operation(base_item, cand_item, base_op, cand_op, path, method, base_doc, cand_doc, out)


def _operation_change(kind: str, path: str, method: str, message: str) -> ApiChange:
    return ApiChange(
        kind=kind,
        breaking=_BREAKING[kind],
        location="operation",
        path=path,
        method=method,
        status=None,
        target=None,
        message=message,
    )


def _compare_operation(
    base_item: Mapping,
    cand_item: Mapping,
    base_op: Mapping,
    cand_op: Mapping,
    path: str,
    method: str,
    base_doc: Mapping,
    cand_doc: Mapping,
    out: list[ApiChange],
) -> None:
    def ctx_for(location: str, status: str | None = None) -> _Ctx:
        return _Ctx(
            base_root=base_doc,
            cand_root=cand_doc,
            path=path,
            method=method,
            location=location,
            out=out,
            status=status,
        )

    _compare_parameters(
        _parameters(base_item, base_op, base_doc),
        _parameters(cand_item, cand_op, cand_doc),
        ctx_for("parameter"),
    )
    _compare_request_body(base_op, cand_op, ctx_for("request"))
    _compare_responses(base_op, cand_op, ctx_for("response"))


def _compare_parameters(base: dict, cand: dict, ctx: _Ctx) -> None:
    for key in sorted(set(base) - set(cand)):
        where = f"{key[0]}:{key[1]}"
        ctx.add("parameter_removed", where, f"{where}: parameter removed")
    for key in sorted(set(cand) - set(base)):
        where = f"{key[0]}:{key[1]}"
        if _is_required(cand[key]):
            ctx.add("required_parameter_added", where, f"{where}: required parameter added")
        else:
            ctx.add("parameter_added", where, f"{where}: optional parameter added")
    for key in sorted(set(base) & set(cand)):
        where = f"{key[0]}:{key[1]}"
        was, now = _is_required(base[key]), _is_required(cand[key])
        if was != now:
            if now:
                ctx.add("parameter_became_required", where, f"{where}: parameter became required")
            else:
                ctx.add("parameter_became_optional", where, f"{where}: parameter became optional")
        base_schema = base[key].get("schema")
        cand_schema = cand[key].get("schema")
        if base_schema is None and cand_schema is None:
            continue
        _compare_schema(
            {} if base_schema is None else base_schema,
            {} if cand_schema is None else cand_schema,
            ctx,
            where,
            None,
            True,
        )


def _compare_request_body(base_op: Mapping, cand_op: Mapping, ctx: _Ctx) -> None:
    base_body, _ = _resolve(base_op.get("requestBody"), ctx.base_root)
    cand_body, _ = _resolve(cand_op.get("requestBody"), ctx.cand_root)
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        if _mapping(cand_body, "requestBody").get("required") is True:
            ctx.add("request_body_required_added", None, "request body added and required")
        else:
            ctx.add("request_body_added", None, "optional request body added")
        return
    if cand_body is None:
        ctx.add("request_body_removed", None, "request body removed")
        return
    base_body = _mapping(base_body, "requestBody")
    cand_body = _mapping(cand_body, "requestBody")
    was, now = base_body.get("required") is True, cand_body.get("required") is True
    if was != now:
        if now:
            ctx.add("request_body_became_required", None, "request body became required")
        else:
            ctx.add("request_body_became_optional", None, "request body became optional")
    _compare_content(
        base_body,
        cand_body,
        ctx,
        request=True,
        removed_kind="request_media_type_removed",
        added_kind="request_media_type_added",
    )


def _compare_responses(base_op: Mapping, cand_op: Mapping, ctx: _Ctx) -> None:
    base_responses = _mapping(base_op.get("responses"), "responses")
    cand_responses = _mapping(cand_op.get("responses"), "responses")
    base_codes = {str(code): code for code in base_responses}
    cand_codes = {str(code): code for code in cand_responses}

    for status in sorted(set(base_codes) - set(cand_codes)):
        ctx.status = status
        ctx.add("response_removed", None, f"response {status} removed")
    for status in sorted(set(cand_codes) - set(base_codes)):
        ctx.status = status
        ctx.add("response_added", None, f"response {status} added")
    for status in sorted(set(base_codes) & set(cand_codes)):
        ctx.status = status
        base_resp, _ = _resolve(base_responses[base_codes[status]], ctx.base_root)
        cand_resp, _ = _resolve(cand_responses[cand_codes[status]], ctx.cand_root)
        _compare_content(
            _mapping(base_resp, f"response {status}"),
            _mapping(cand_resp, f"response {status}"),
            ctx,
            request=False,
            removed_kind="response_media_type_removed",
            added_kind="response_media_type_added",
        )
    ctx.status = None
