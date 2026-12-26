"""Compare two OpenAPI 3.x documents and classify API changes as breaking.

Pure standard library.  :func:`compare_openapi` walks the subset of an
OpenAPI document that clients depend on:

* ``paths`` and the HTTP methods declared under each path,
* parameters (path-level ones overridden by operation-level ones, keyed by
  ``in`` and ``name``), including their ``required`` flag and schema,
* ``requestBody`` (its ``required`` flag, media types and schema),
* ``responses`` (status codes, media types and schema),
* schemas: ``type``, ``enum``, object ``properties`` / ``required`` and
  ``items``, recursively.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per pair of references.  ``allOf``, ``oneOf``,
``anyOf`` and external references are not expanded.

The result is an :class:`OpenApiDiffReport` holding one
:class:`ChangeRecord` per difference, sorted deterministically, and the
gate verdict :attr:`OpenApiDiffReport.has_breaking_changes`.

Classification (client's point of view):

Breaking
    removed path or method; removed status code; removed response media
    type; parameter that is newly required (added required, or optional
    turned required); request body that is added required, or turned
    required; request media type removed; request schema field that is
    added required or turned required; response property removed or turned
    optional; ``type`` changed; enum narrowed (values removed, or an enum
    added where there was none) on a parameter, request field or response
    field.

Non-breaking
    added path, method, status code or response media type; optional
    parameter or request body added; parameter removed or relaxed to
    optional; request body removed or relaxed to optional; optional request
    field added; request field removed (servers ignore unknown input);
    response property added or made required; enum widened (values added,
    or enum removed).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_RANK = {method: index for index, method in enumerate(HTTP_METHODS)}

_MAX_REF_HOPS = 64


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``path`` is the API path, ``method`` the lower-case HTTP method or
    ``None`` for path-level changes.  ``location`` names the element inside
    the operation (for example ``parameter query:limit`` or
    ``requestBody[application/json].user.name``); it is empty for path-level
    changes.  ``kind`` is a stable identifier such as ``enum_narrowed``.
    """

    path: str
    method: str | None
    location: str
    kind: str
    severity: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple:
        return (
            self.path,
            _METHOD_RANK.get(self.method, -1) if self.method else -1,
            self.method or "",
            self.location,
            self.kind,
            self.detail,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default=())

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Both arguments are OpenAPI documents as mappings (for example from
    :func:`json.loads`).  Input ordering does not affect the result.
    """

    base_doc = _as_document(base, "base")
    cand_doc = _as_document(candidate, "candidate")
    changes: list[ChangeRecord] = []
    base_paths = _mapping(base_doc.get("paths"))
    cand_paths = _mapping(cand_doc.get("paths"))

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            changes.append(ChangeRecord(path, None, "", "path_removed", BREAKING, "path removed"))
            continue
        if path not in base_paths:
            changes.append(ChangeRecord(path, None, "", "path_added", NON_BREAKING, "path added"))
            continue
        _diff_path_item(base_doc, cand_doc, path, base_paths[path], cand_paths[path], changes)

    changes.sort(key=ChangeRecord.sort_key)
    return OpenApiDiffReport(tuple(changes))


# ---------------------------------------------------------------------------
# Input handling and reference resolution
# ---------------------------------------------------------------------------


def _as_document(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} OpenAPI document must be a mapping, not {type(document).__name__}")
    return document


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the node and the first ref used."""

    key: str | None = None
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str):
            raise ValueError(f"$ref must be a string, not {ref!r}")
        if key is None:
            key = ref
        if not ref.startswith("#/"):
            # External documents are not loaded; compare the reference as opaque.
            return {}, key
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long at {key}")
        target: object = document
        for segment in ref[2:].split("/"):
            segment = segment.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or segment not in target:
                raise ValueError(f"unresolvable $ref {ref}")
            target = target[segment]
        node = target
    return _mapping(node), key


# ---------------------------------------------------------------------------
# Context shared by one comparison
# ---------------------------------------------------------------------------


class _Context:
    def __init__(self, base: Mapping, candidate: Mapping, path: str, method: str | None,
                 changes: list[ChangeRecord]) -> None:
        self.base = base
        self.candidate = candidate
        self.path = path
        self.method = method
        self.changes = changes
        self.expanding: set[tuple[str, str]] = set()

    def add(self, location: str, kind: str, severity: str, detail: str) -> None:
        self.changes.append(ChangeRecord(self.path, self.method, location, kind, severity, detail))


def _severity(breaking: bool) -> str:
    return BREAKING if breaking else NON_BREAKING


# ---------------------------------------------------------------------------
# Path items and operations
# ---------------------------------------------------------------------------


def _diff_path_item(base_doc: Mapping, cand_doc: Mapping, path: str,
                    base_item: object, cand_item: object, changes: list[ChangeRecord]) -> None:
    base_item_map, _ = _resolve(base_doc, base_item)
    cand_item_map, _ = _resolve(cand_doc, cand_item)
    for method in HTTP_METHODS:
        in_base = method in base_item_map
        in_cand = method in cand_item_map
        if in_base and not in_cand:
            changes.append(ChangeRecord(path, method, "", "operation_removed", BREAKING,
                                        f"{method.upper()} removed"))
        elif in_cand and not in_base:
            changes.append(ChangeRecord(path, method, "", "operation_added", NON_BREAKING,
                                        f"{method.upper()} added"))
        elif in_base and in_cand:
            ctx = _Context(base_doc, cand_doc, path, method, changes)
            _diff_operation(ctx, base_item_map, cand_item_map,
                            _mapping(base_item_map[method]), _mapping(cand_item_map[method]))


def _diff_operation(ctx: _Context, base_item: Mapping, cand_item: Mapping,
                    base_op: Mapping, cand_op: Mapping) -> None:
    _diff_parameters(ctx, _effective_parameters(ctx.base, base_item, base_op),
                     _effective_parameters(ctx.candidate, cand_item, cand_op))
    _diff_request_body(ctx, base_op.get("requestBody"), cand_op.get("requestBody"))
    _diff_responses(ctx, base_op.get("responses"), cand_op.get("responses"))


def _effective_parameters(document: Mapping, item: Mapping, op: Mapping) -> dict[tuple, Mapping]:
    """Path-level parameters overridden by operation-level ones, keyed by (in, name)."""

    merged: dict[tuple, Mapping] = {}
    for raw_list in (item.get("parameters"), op.get("parameters")):
        if not isinstance(raw_list, list):
            continue
        for raw in raw_list:
            param, _ = _resolve(document, raw)
            merged[(param.get("in"), param.get("name"))] = param
    return merged


def _param_label(key: tuple) -> str:
    return f"parameter {key[0]}:{key[1]}"


def _diff_parameters(ctx: _Context, base: dict[tuple, Mapping], cand: dict[tuple, Mapping]) -> None:
    for key in sorted(set(base) | set(cand), key=lambda k: (str(k[0]), str(k[1]))):
        label = _param_label(key)
        if key not in cand:
            ctx.add(label, "parameter_removed", NON_BREAKING, f"{label} removed")
            continue
        if key not in base:
            required = _param_required(key, cand[key])
            ctx.add(label, "parameter_added", _severity(required),
                    f"{label} added ({'required' if required else 'optional'})")
            continue
        base_req = _param_required(key, base[key])
        cand_req = _param_required(key, cand[key])
        if cand_req and not base_req:
            ctx.add(label, "parameter_became_required", BREAKING, f"{label} became required")
        elif base_req and not cand_req:
            ctx.add(label, "parameter_became_optional", NON_BREAKING, f"{label} became optional")
        _diff_schema(ctx, "request", base[key].get("schema"), cand[key].get("schema"), label)


def _param_required(key: tuple, param: Mapping) -> bool:
    # Path parameters are always required by the OpenAPI specification.
    return key[0] == "path" or param.get("required") is True


def _diff_request_body(ctx: _Context, base_raw: object, cand_raw: object) -> None:
    label = "requestBody"
    if base_raw is None and cand_raw is None:
        return
    if base_raw is None:
        required = _body_required(ctx.candidate, cand_raw)
        ctx.add(label, "request_body_added", _severity(required),
                f"request body added ({'required' if required else 'optional'})")
        return
    if cand_raw is None:
        ctx.add(label, "request_body_removed", NON_BREAKING, "request body removed")
        return
    base_req = _body_required(ctx.base, base_raw)
    cand_req = _body_required(ctx.candidate, cand_raw)
    if cand_req and not base_req:
        ctx.add(label, "request_body_became_required", BREAKING, "request body became required")
    elif base_req and not cand_req:
        ctx.add(label, "request_body_became_optional", NON_BREAKING, "request body became optional")
    _diff_media_types(ctx, "request", label, ctx.base, base_raw, ctx.candidate, cand_raw)


def _body_required(document: Mapping, raw: object) -> bool:
    body, _ = _resolve(document, raw)
    return body.get("required") is True


def _diff_responses(ctx: _Context, base_raw: object, cand_raw: object) -> None:
    base = _mapping(base_raw)
    cand = _mapping(cand_raw)
    for status in sorted(set(base) | set(cand), key=str):
        label = f"responses[{status}]"
        if status not in cand:
            ctx.add(label, "response_removed", BREAKING, f"status {status} removed")
            continue
        if status not in base:
            ctx.add(label, "response_added", NON_BREAKING, f"status {status} added")
            continue
        _diff_media_types(ctx, "response", label, ctx.base, base[status], ctx.candidate, cand[status])


def _diff_media_types(ctx: _Context, side: str, label: str, base_doc: Mapping, base_raw: object,
                      cand_doc: Mapping, cand_raw: object) -> None:
    base_body, _ = _resolve(base_doc, base_raw)
    cand_body, _ = _resolve(cand_doc, cand_raw)
    base_content = _mapping(base_body.get("content"))
    cand_content = _mapping(cand_body.get("content"))
    for media in sorted(set(base_content) | set(cand_content)):
        media_label = f"{label}[{media}]"
        if media not in cand_content:
            ctx.add(media_label, "media_type_removed", BREAKING, f"{media} removed")
            continue
        if media not in base_content:
            ctx.add(media_label, "media_type_added", NON_BREAKING, f"{media} added")
            continue
        base_media, _ = _resolve(base_doc, base_content[media])
        cand_media, _ = _resolve(cand_doc, cand_content[media])
        _diff_schema_nodes(ctx, side, base_doc, cand_doc, base_media.get("schema"),
                           cand_media.get("schema"), media_label)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


def _diff_schema(ctx: _Context, side: str, base_raw: object, cand_raw: object, where: str) -> None:
    _diff_schema_nodes(ctx, side, ctx.base, ctx.candidate, base_raw, cand_raw, where)


def _diff_schema_nodes(ctx: _Context, side: str, base_doc: Mapping, cand_doc: Mapping,
                       base_raw: object, cand_raw: object, where: str) -> None:
    """Compare two schema nodes.  ``side`` is ``request`` or ``response``.

    Input schemas (parameters and request bodies) are checked against what a
    client may send; output schemas (responses) against what a client may
    rely on receiving.
    """

    base, base_key = _resolve(base_doc, base_raw)
    cand, cand_key = _resolve(cand_doc, cand_raw)
    if base_key is not None and cand_key is not None:
        pair = (base_key, cand_key)
        if pair in ctx.expanding:
            return  # recursive schema already being compared on this path
        ctx.expanding.add(pair)
        try:
            _compare_schema(ctx, side, base_doc, cand_doc, base, cand, where)
        finally:
            ctx.expanding.discard(pair)
    else:
        _compare_schema(ctx, side, base_doc, cand_doc, base, cand, where)


def _compare_schema(ctx: _Context, side: str, base_doc: Mapping, cand_doc: Mapping,
                    base: Mapping, cand: Mapping, where: str) -> None:
    _diff_type(ctx, base, cand, where)
    _diff_enum(ctx, base, cand, where)
    if _schema_type_matches(base, cand):
        _diff_object(ctx, side, base_doc, cand_doc, base, cand, where)
        base_items = base.get("items")
        cand_items = cand.get("items")
        if base_items is not None and cand_items is not None:
            _diff_schema_nodes(ctx, side, base_doc, cand_doc, base_items, cand_items, f"{where}[]")


def _schema_type_matches(base: Mapping, cand: Mapping) -> bool:
    return "type" not in base or "type" not in cand or base["type"] == cand["type"]


def _diff_type(ctx: _Context, base: Mapping, cand: Mapping, where: str) -> None:
    has_base = "type" in base
    has_cand = "type" in cand
    if has_base and has_cand and base["type"] != cand["type"]:
        ctx.add(where, "type_changed", BREAKING,
                f"type {_dump(base['type'])} -> {_dump(cand['type'])}")
    elif has_cand and not has_base:
        ctx.add(where, "type_added", BREAKING, f"type {_dump(cand['type'])} added")
    elif has_base and not has_cand:
        ctx.add(where, "type_removed", NON_BREAKING, f"type {_dump(base['type'])} removed")


def _diff_enum(ctx: _Context, base: Mapping, cand: Mapping, where: str) -> None:
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if isinstance(base_enum, list) and isinstance(cand_enum, list):
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            ctx.add(where, "enum_narrowed", BREAKING, f"enum values removed: {_dump(removed)}")
        if added:
            ctx.add(where, "enum_widened", NON_BREAKING, f"enum values added: {_dump(added)}")
    elif isinstance(cand_enum, list):
        ctx.add(where, "enum_narrowed", BREAKING, f"enum added: {_dump(cand_enum)}")
    elif isinstance(base_enum, list):
        ctx.add(where, "enum_widened", NON_BREAKING, "enum removed")


def _diff_object(ctx: _Context, side: str, base_doc: Mapping, cand_doc: Mapping,
                 base: Mapping, cand: Mapping, where: str) -> None:
    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_req = _names(base.get("required"))
    cand_req = _names(cand.get("required"))

    for name in sorted(set(base_props) | set(cand_props) | base_req | cand_req):
        label = f"{where}.{name}"
        in_base = name in base_props or name in base_req
        in_cand = name in cand_props or name in cand_req
        if in_base and in_cand:
            if name in base_props and name in cand_props:
                _diff_schema_nodes(ctx, side, base_doc, cand_doc, base_props[name],
                                   cand_props[name], label)
            _diff_requiredness(ctx, side, name in base_req, name in cand_req, label)
        elif in_base:
            breaking = side == "response"
            ctx.add(label, "property_removed", _severity(breaking), f"{name} removed")
        else:
            breaking = side == "request" and name in cand_req
            ctx.add(label, "property_added", _severity(breaking),
                    f"{name} added ({'required' if name in cand_req else 'optional'})")


def _diff_requiredness(ctx: _Context, side: str, base_req: bool, cand_req: bool, label: str) -> None:
    if cand_req and not base_req:
        breaking = side == "request"
        ctx.add(label, "property_became_required", _severity(breaking), "became required")
    elif base_req and not cand_req:
        breaking = side == "response"
        ctx.add(label, "property_became_optional", _severity(breaking), "became optional")


def _names(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _dump(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)
