"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi_specs` takes a base and a
candidate document (mappings, or their JSON text) and returns an
:class:`OpenApiDiffReport`: a tuple of :class:`ChangeRecord` sorted
deterministically, plus the boolean gate verdict ``has_breaking_changes``.

Compared, per path and HTTP method:

- paths and methods (added or removed);
- parameters, merged from path-level and operation-level ``parameters``
  and identified by ``(name, in)``; ``$ref`` parameters are resolved;
- request body (presence, ``required``, media types and schemas);
- responses by status code (presence, media types and schemas);
- schemas, recursively through ``properties``, ``items`` and local
  ``$ref`` pointers (``#/...``), including enums.

Classification (``breaking`` is true for the first group only):

Breaking
    ``path_removed``, ``operation_removed``, ``parameter_added_required``,
    ``parameter_became_required``, ``request_body_added_required``,
    ``request_body_became_required``, ``media_type_removed``,
    ``status_code_removed``, ``required_field_added`` (a request field that
    is new and required), ``field_became_required``, ``property_removed``
    (a response property), ``type_changed``, ``enum_added`` (an enum on a
    schema that had none), ``enum_narrowed`` (enum values removed; applies
    to requests and responses alike).
Non-breaking
    ``path_added``, ``operation_added``, ``parameter_added``,
    ``parameter_removed``, ``parameter_became_optional``,
    ``request_body_added``, ``request_body_removed``,
    ``request_body_became_optional``, ``media_type_added``,
    ``status_code_added``, ``field_added`` (an optional request field),
    ``field_removed`` (a request field), ``field_became_optional``,
    ``property_added`` (a response property), ``enum_removed``,
    ``enum_widened``.

Changes are sorted by path, method, target, kind and message, so the report
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: HTTP methods that an OpenAPI path item may declare operations under.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_added_required",
        "parameter_became_required",
        "request_body_added_required",
        "request_body_became_required",
        "media_type_removed",
        "status_code_removed",
        "required_field_added",
        "field_became_required",
        "property_removed",
        "type_changed",
        "enum_added",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` names the element inside the operation, such as
    ``parameter:query:limit``, ``request_body``, ``response:404`` or
    ``request_body[application/json].address.zip``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "breaking": self.breaking,
            "path": self.path,
            "method": self.method,
            "target": self.target,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records and the gate verdict for one comparison."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Context:
    """Documents being compared and the change list being built."""

    def __init__(self, base_doc: Mapping, cand_doc: Mapping) -> None:
        self.base_doc = base_doc
        self.cand_doc = cand_doc
        self.records: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, target: str | None, message: str) -> None:
        self.records.append(
            ChangeRecord(
                kind=kind,
                breaking=kind in BREAKING_KINDS,
                path=self.path,
                method=self.method,
                target=target,
                message=message,
            )
        )


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping or JSON text, not {type(document).__name__}")
    return document


def _resolve(node: object, document: Mapping) -> object:
    """Follow local ``$ref`` pointers until a node without one is reached."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            raise ValueError(f"unsupported or circular $ref: {ref!r}")
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref: {ref!r}")
            target = target[token]
        node = target
    return node


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _value_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _enum_changes(ctx: _Context, base: Mapping, cand: Mapping, target: str) -> None:
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        ctx.add("enum_added", target, f"{target}: enum restriction added")
        return
    if cand_enum is None:
        ctx.add("enum_removed", target, f"{target}: enum restriction removed")
        return
    base_keys = {_value_key(v): v for v in base_enum}
    cand_keys = {_value_key(v): v for v in cand_enum}
    removed = sorted(k for k in base_keys if k not in cand_keys)
    added = sorted(k for k in cand_keys if k not in base_keys)
    if removed:
        ctx.add(
            "enum_narrowed",
            target,
            f"{target}: enum values removed: {', '.join(removed)}",
        )
    if added:
        ctx.add(
            "enum_widened",
            target,
            f"{target}: enum values added: {', '.join(added)}",
        )


def _compare_schema(
    ctx: _Context,
    base_node: object,
    cand_node: object,
    target: str,
    side: str,
    stack: frozenset = frozenset(),
) -> None:
    """Compare two schemas; ``side`` is ``"request"`` or ``"response"``."""
    base = _mapping(_resolve(base_node if base_node is not None else {}, ctx.base_doc))
    cand = _mapping(_resolve(cand_node if cand_node is not None else {}, ctx.cand_doc))
    key = (id(base), id(cand))
    if key in stack:
        return
    stack = stack | {key}

    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        ctx.add("type_changed", target, f"{target}: type changed from {base_type} to {cand_type}")

    _enum_changes(ctx, base, cand, target)

    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_req = set(base.get("required") or [])
    cand_req = set(cand.get("required") or [])

    if side == "request":
        for name in sorted(cand_props):
            if name in base_props:
                continue
            if name in cand_req:
                ctx.add("required_field_added", f"{target}.{name}", f"{target}.{name}: required field added")
            else:
                ctx.add("field_added", f"{target}.{name}", f"{target}.{name}: optional field added")
        for name in sorted(base_props):
            if name not in cand_props:
                ctx.add("field_removed", f"{target}.{name}", f"{target}.{name}: field removed")
            elif name in cand_req and name not in base_req:
                ctx.add(
                    "field_became_required",
                    f"{target}.{name}",
                    f"{target}.{name}: field became required",
                )
            elif name in base_req and name not in cand_req:
                ctx.add(
                    "field_became_optional",
                    f"{target}.{name}",
                    f"{target}.{name}: field became optional",
                )
    else:
        for name in sorted(base_props):
            if name not in cand_props:
                ctx.add("property_removed", f"{target}.{name}", f"{target}.{name}: property removed")
        for name in sorted(cand_props):
            if name not in base_props:
                ctx.add("property_added", f"{target}.{name}", f"{target}.{name}: property added")

    for name in sorted(set(base_props) & set(cand_props)):
        _compare_schema(
            ctx, base_props[name], cand_props[name], f"{target}.{name}", side, stack
        )

    if "items" in base or "items" in cand:
        _compare_schema(ctx, base.get("items"), cand.get("items"), f"{target}[]", side, stack)


def _compare_content(
    ctx: _Context,
    base_content: object,
    cand_content: object,
    target: str,
    side: str,
) -> None:
    base_map = _mapping(base_content)
    cand_map = _mapping(cand_content)
    for media in sorted(set(base_map) - set(cand_map)):
        ctx.add(
            "media_type_removed",
            f"{target}[{media}]",
            f"{target}[{media}]: media type removed",
        )
    for media in sorted(set(cand_map) - set(base_map)):
        ctx.add("media_type_added", f"{target}[{media}]", f"{target}[{media}]: media type added")
    for media in sorted(set(base_map) & set(cand_map)):
        _compare_schema(
            ctx,
            _mapping(base_map[media]).get("schema"),
            _mapping(cand_map[media]).get("schema"),
            f"{target}[{media}]",
            side,
        )


def _parameters(path_item: Mapping, operation: Mapping, document: Mapping) -> dict:
    merged: dict = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for raw in source or []:
            param = _mapping(_resolve(raw, document))
            name = param.get("name")
            location = param.get("in")
            if name is None or location is None:
                continue
            required = bool(param.get("required")) or location == "path"
            merged[(location, name)] = (required, param)
    return merged


def _compare_parameters(ctx: _Context, base_op: dict, cand_op: dict) -> None:
    for location, name in sorted(set(base_op) | set(cand_op)):
        target = f"parameter:{location}:{name}"
        if (location, name) not in cand_op:
            ctx.add("parameter_removed", target, f"{target}: parameter removed")
            continue
        cand_req, cand_param = cand_op[(location, name)]
        if (location, name) not in base_op:
            if cand_req:
                ctx.add("parameter_added_required", target, f"{target}: required parameter added")
            else:
                ctx.add("parameter_added", target, f"{target}: optional parameter added")
            continue
        base_req, base_param = base_op[(location, name)]
        if cand_req and not base_req:
            ctx.add("parameter_became_required", target, f"{target}: parameter became required")
        elif base_req and not cand_req:
            ctx.add("parameter_became_optional", target, f"{target}: parameter became optional")
        _compare_schema(ctx, base_param.get("schema"), cand_param.get("schema"), target, "request")


def _request_body(operation: Mapping, document: Mapping) -> Mapping | None:
    body = operation.get("requestBody")
    if body is None:
        return None
    return _mapping(_resolve(body, document))


def _compare_request_body(ctx: _Context, base_op: Mapping, cand_op: Mapping) -> None:
    base_body = _request_body(base_op, ctx.base_doc)
    cand_body = _request_body(cand_op, ctx.cand_doc)
    target = "request_body"
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        if cand_body.get("required"):
            ctx.add("request_body_added_required", target, "request_body: required body added")
        else:
            ctx.add("request_body_added", target, "request_body: optional body added")
        return
    if cand_body is None:
        ctx.add("request_body_removed", target, "request_body: body removed")
        return
    if cand_body.get("required") and not base_body.get("required"):
        ctx.add("request_body_became_required", target, "request_body: body became required")
    elif base_body.get("required") and not cand_body.get("required"):
        ctx.add("request_body_became_optional", target, "request_body: body became optional")
    _compare_content(ctx, base_body.get("content"), cand_body.get("content"), target, "request")


def _responses(operation: Mapping, document: Mapping) -> dict:
    responses = _mapping(operation.get("responses"))
    return {str(code): _mapping(_resolve(resp, document)) for code, resp in responses.items()}


def _compare_responses(ctx: _Context, base_op: Mapping, cand_op: Mapping) -> None:
    base_resp = _responses(base_op, ctx.base_doc)
    cand_resp = _responses(cand_op, ctx.cand_doc)
    for code in sorted(set(base_resp) - set(cand_resp)):
        ctx.add("status_code_removed", f"response:{code}", f"response:{code}: status code removed")
    for code in sorted(set(cand_resp) - set(base_resp)):
        ctx.add("status_code_added", f"response:{code}", f"response:{code}: status code added")
    for code in sorted(set(base_resp) & set(cand_resp)):
        _compare_content(
            ctx,
            base_resp[code].get("content"),
            cand_resp[code].get("content"),
            f"response:{code}",
            "response",
        )


def _operations(path_item: Mapping) -> dict:
    return {m: path_item[m] for m in HTTP_METHODS if isinstance(path_item.get(m), Mapping)}


def _compare_operation(
    ctx: _Context, base_path: Mapping, cand_path: Mapping, base_op: Mapping, cand_op: Mapping
) -> None:
    _compare_parameters(
        ctx,
        _parameters(base_path, base_op, ctx.base_doc),
        _parameters(cand_path, cand_op, ctx.cand_doc),
    )
    _compare_request_body(ctx, base_op, cand_op)
    _compare_responses(ctx, base_op, cand_op)


def _compare_paths(ctx: _Context, base_paths: Mapping, cand_paths: Mapping) -> None:
    for path in sorted(set(base_paths) | set(cand_paths)):
        ctx.path = path
        ctx.method = None
        if path not in cand_paths:
            ctx.add("path_removed", None, f"{path}: path removed")
            continue
        if path not in base_paths:
            ctx.add("path_added", None, f"{path}: path added")
            continue
        base_path = _mapping(_resolve(base_paths[path], ctx.base_doc))
        cand_path = _mapping(_resolve(cand_paths[path], ctx.cand_doc))
        base_ops = _operations(base_path)
        cand_ops = _operations(cand_path)
        for method in HTTP_METHODS:
            ctx.method = method
            if method in base_ops and method not in cand_ops:
                ctx.add("operation_removed", None, f"{method.upper()} {path}: operation removed")
            elif method in cand_ops and method not in base_ops:
                ctx.add("operation_added", None, f"{method.upper()} {path}: operation added")
            elif method in base_ops:
                _compare_operation(
                    ctx, base_path, cand_path, base_ops[method], cand_ops[method]
                )
        ctx.method = None


def compare_openapi_specs(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the classified changes.

    Both arguments are OpenAPI 3.x documents as mappings or JSON text.  A
    non-mapping raises :class:`TypeError`, invalid JSON or an unresolvable
    local ``$ref`` raises :class:`ValueError`.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    ctx = _Context(base_doc, cand_doc)
    _compare_paths(ctx, _mapping(base_doc.get("paths")), _mapping(cand_doc.get("paths")))
    changes = tuple(
        sorted(
            ctx.records,
            key=lambda c: (c.path, c.method or "", c.target or "", c.kind, c.message),
        )
    )
    return OpenApiDiffReport(
        changes=changes,
        has_breaking_changes=any(c.breaking for c in changes),
    )
