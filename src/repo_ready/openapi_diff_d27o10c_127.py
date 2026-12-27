"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` takes a *base* and a *candidate*
document (mappings, or the JSON text of one) and compares the subset of the
specification listed below.  It returns an :class:`OpenApiDiffReport` holding
one :class:`ApiChange` per difference, sorted deterministically, and the
gate verdict ``has_breaking_changes``.

Compared, per path (``paths`` keys, exact match) and HTTP method:

- paths and methods added or removed;
- parameters (``in`` + ``name``; path-level parameters are merged with
  operation-level ones): added, removed, required-ness, ``type`` and ``enum``;
- ``requestBody``: added, removed, required-ness, media types, and the
  schema's ``type``, ``enum``, ``required`` fields and nested
  ``properties``/``items``;
- ``responses``: status codes added or removed, media types, and the schema's
  ``type``, ``enum``, ``required`` fields and nested ``properties``/``items``.

Local ``$ref`` pointers (``#/components/...``) are resolved; a recursive
schema is compared once per pair of references.  Not compared: ``allOf``,
``oneOf``, ``anyOf``, ``format``, ``additionalProperties`` and other keywords.

Classification.  Adding a constraint on input (a required field, an enum, a
type) breaks clients, and so does removing a value a client may receive.
Concretely:

- breaking: removed path, method, status code, media type or response
  property; newly required parameter, request field or request body; optional
  request field, parameter or request body becoming required; enum narrowed
  or added where none existed (any side); any ``type`` change; a response
  property becoming optional.
- non-breaking: added path, method, status code, media type, optional
  parameter, optional request field or response property; removed parameter
  or request field; enum widened or removed; request field, parameter or body
  becoming optional; response property becoming required.

Changes are sorted by path, method, status, location, name, kind and message,
so the report depends only on the content of the two documents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_MAX_REF_CHAIN = 50


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``breaking`` is the classification.  ``method``, ``status``, ``location``
    (the parameter's ``in``) and ``name`` (parameter name, or dotted field
    path with ``[]`` for array items) are ``None`` when they do not apply.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[ApiChange, ...] = ()

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Site:
    """Where a comparison happens; copied into every change it produces."""

    def __init__(
        self,
        path: str,
        method: str | None = None,
        status: str | None = None,
        location: str | None = None,
    ) -> None:
        self.path = path
        self.method = method
        self.status = status
        self.location = location


class _Context:
    def __init__(self, base_doc: Mapping, cand_doc: Mapping) -> None:
        self.base_doc = base_doc
        self.cand_doc = cand_doc
        self.changes: list[ApiChange] = []
        self.active_pairs: set[tuple[str | None, str | None]] = set()

    def emit(
        self,
        site: _Site,
        kind: str,
        breaking: bool,
        name: str | None,
        message: str,
    ) -> None:
        self.changes.append(
            ApiChange(
                kind=kind,
                breaking=breaking,
                path=site.path,
                method=site.method,
                status=site.status,
                location=site.location,
                name=name,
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
        raise ValueError(f"{label} must be an OpenAPI mapping")
    return document


def _deref(node: object, doc: Mapping) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers.

    Returns the target mapping and the first reference used (``None`` when the
    node is not a reference).  A missing node yields ``{}``.
    """
    if node is None:
        return {}, None
    if not isinstance(node, Mapping):
        raise ValueError(f"expected an object, found {type(node).__name__}")
    first_ref = node.get("$ref") if isinstance(node.get("$ref"), str) else None
    current: Mapping = node
    for _ in range(_MAX_REF_CHAIN):
        ref = current.get("$ref")
        if not isinstance(ref, str):
            return current, first_ref
        if not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local pointers are resolved")
        target: object = doc
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolved $ref {ref!r}")
            target = target[token]
        if not isinstance(target, Mapping):
            raise ValueError(f"$ref {ref!r} does not point to an object")
        current = target
    raise ValueError("$ref chain is too long or cyclic")


def _diff_type(
    ctx: _Context, site: _Site, scope: str, name: str | None, base: Mapping, cand: Mapping
) -> None:
    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type != cand_type:
        ctx.emit(
            site,
            f"{scope}_type_changed",
            True,
            name,
            f"{name or 'value'} type changed from {base_type!r} to {cand_type!r}",
        )


def _diff_enum(ctx: _Context, site: _Site, scope: str, name: str | None, base: Mapping, cand: Mapping) -> None:
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    label = name or "value"
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        ctx.emit(site, f"{scope}_enum_added", True, name, f"{label} gained an enum constraint")
        return
    if cand_enum is None:
        ctx.emit(site, f"{scope}_enum_removed", False, name, f"{label} no longer has an enum")
        return
    removed = [value for value in base_enum if value not in cand_enum]
    added = [value for value in cand_enum if value not in base_enum]
    if removed:
        ctx.emit(
            site,
            f"{scope}_enum_narrowed",
            True,
            name,
            f"{label} enum lost values {json.dumps(removed, sort_keys=True, default=str)}",
        )
    if added:
        ctx.emit(
            site,
            f"{scope}_enum_widened",
            False,
            name,
            f"{label} enum gained values {json.dumps(added, sort_keys=True, default=str)}",
        )


def _diff_schema(
    ctx: _Context,
    site: _Site,
    side: str,
    name: str,
    base_node: object,
    cand_node: object,
) -> None:
    """Compare two body schemas (a missing schema counts as ``{}``).

    ``side`` is ``"request"`` or ``"response"``; it decides whether a field
    addition, removal or required-ness change breaks clients.  ``name`` is the
    dotted field path, empty for the body itself.  Fields and items added or
    removed as a whole are reported once, not per nested field.
    """
    base, base_ref = _deref(base_node, ctx.base_doc)
    cand, cand_ref = _deref(cand_node, ctx.cand_doc)
    pair = (base_ref, cand_ref)
    if (base_ref or cand_ref) and pair in ctx.active_pairs:
        return  # recursive schema already being compared for this pair
    ctx.active_pairs.add(pair)
    try:
        scope = f"{side}_field"
        field_name = name or None
        _diff_type(ctx, site, scope, field_name, base, cand)
        _diff_enum(ctx, site, scope, field_name, base, cand)

        base_props = base.get("properties") or {}
        cand_props = cand.get("properties") or {}
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        for prop in sorted(set(base_props) | set(cand_props)):
            full = f"{name}.{prop}" if name else prop
            if prop not in cand_props:
                if side == "request":
                    ctx.emit(site, "request_field_removed", False, full, f"request field {full} removed")
                else:
                    ctx.emit(site, "response_field_removed", True, full, f"response property {full} removed")
                continue
            if prop not in base_props:
                if side == "request":
                    required = prop in cand_required
                    kind = "request_field_added_required" if required else "request_field_added_optional"
                    ctx.emit(site, kind, required, full, f"request field {full} added ({'required' if required else 'optional'})")
                else:
                    ctx.emit(site, "response_field_added", False, full, f"response property {full} added")
                continue
            was_required = prop in base_required
            now_required = prop in cand_required
            if now_required and not was_required:
                if side == "request":
                    ctx.emit(site, "request_field_became_required", True, full, f"request field {full} became required")
                else:
                    ctx.emit(site, "response_field_became_required", False, full, f"response property {full} became required")
            elif was_required and not now_required:
                if side == "request":
                    ctx.emit(site, "request_field_became_optional", False, full, f"request field {full} became optional")
                else:
                    ctx.emit(site, "response_field_became_optional", True, full, f"response property {full} became optional")
            _diff_schema(ctx, site, side, full, base_props[prop], cand_props[prop])

        if "items" in base or "items" in cand:
            _diff_schema(ctx, site, side, f"{name}[]", base.get("items"), cand.get("items"))
    finally:
        ctx.active_pairs.discard(pair)


def _diff_parameter(ctx: _Context, site: _Site, key_name: str, base: Mapping, cand: Mapping) -> None:
    base_required = base.get("required") is True or base.get("in") == "path"
    cand_required = cand.get("required") is True or cand.get("in") == "path"
    if not base_required and cand_required:
        ctx.emit(site, "parameter_became_required", True, key_name, f"parameter {key_name} became required")
    elif base_required and not cand_required:
        ctx.emit(site, "parameter_became_optional", False, key_name, f"parameter {key_name} became optional")
    base_schema, _ = _deref(base.get("schema"), ctx.base_doc)
    cand_schema, _ = _deref(cand.get("schema"), ctx.cand_doc)
    _diff_type(ctx, site, "parameter", key_name, base_schema, cand_schema)
    _diff_enum(ctx, site, "parameter", key_name, base_schema, cand_schema)


def _parameters(item: Mapping, operation: Mapping, doc: Mapping) -> dict[tuple[str, str], Mapping]:
    """Effective parameters: path-level ones overridden by operation-level ones."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters") or [], operation.get("parameters") or []):
        for raw in source:
            param, _ = _deref(raw, doc)
            merged[(str(param.get("in")), str(param.get("name")))] = param
    return merged


def _diff_content(
    ctx: _Context,
    site: _Site,
    side: str,
    base_content: Mapping,
    cand_content: Mapping,
) -> None:
    for media in sorted(set(base_content) | set(cand_content)):
        if media not in cand_content:
            ctx.emit(site, f"{side}_media_type_removed", True, media, f"{side} media type {media} removed")
            continue
        if media not in base_content:
            ctx.emit(site, f"{side}_media_type_added", False, media, f"{side} media type {media} added")
            continue
        base_media = base_content[media] if isinstance(base_content[media], Mapping) else {}
        cand_media = cand_content[media] if isinstance(cand_content[media], Mapping) else {}
        _diff_schema(ctx, site, side, "", base_media.get("schema"), cand_media.get("schema"))


def _diff_operation(
    ctx: _Context,
    path: str,
    method: str,
    base_item: Mapping,
    cand_item: Mapping,
    base_op: Mapping,
    cand_op: Mapping,
) -> None:
    site = _Site(path, method=method)

    base_params = _parameters(base_item, base_op, ctx.base_doc)
    cand_params = _parameters(cand_item, cand_op, ctx.cand_doc)
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        psite = _Site(path, method=method, location=location)
        if key not in cand_params:
            ctx.emit(psite, "parameter_removed", False, name, f"parameter {location}:{name} removed")
        elif key not in base_params:
            required = cand_params[key].get("required") is True or location == "path"
            kind = "parameter_added_required" if required else "parameter_added_optional"
            ctx.emit(psite, kind, required, name, f"parameter {location}:{name} added ({'required' if required else 'optional'})")
        else:
            _diff_parameter(ctx, psite, name, base_params[key], cand_params[key])

    base_has_body = base_op.get("requestBody") is not None
    cand_has_body = cand_op.get("requestBody") is not None
    base_body, _ = _deref(base_op.get("requestBody"), ctx.base_doc)
    cand_body, _ = _deref(cand_op.get("requestBody"), ctx.cand_doc)
    if cand_has_body and not base_has_body:
        required = cand_body.get("required") is True
        kind = "request_body_added_required" if required else "request_body_added_optional"
        ctx.emit(site, kind, required, "body", f"request body added ({'required' if required else 'optional'})")
    elif base_has_body and not cand_has_body:
        ctx.emit(site, "request_body_removed", False, "body", "request body removed")
    elif base_has_body:
        was_required = base_body.get("required") is True
        now_required = cand_body.get("required") is True
        if now_required and not was_required:
            ctx.emit(site, "request_body_became_required", True, "body", "request body became required")
        elif was_required and not now_required:
            ctx.emit(site, "request_body_became_optional", False, "body", "request body became optional")
        _diff_content(ctx, site, "request", base_body.get("content") or {}, cand_body.get("content") or {})

    base_responses = base_op.get("responses") or {}
    cand_responses = cand_op.get("responses") or {}
    for status in sorted(set(base_responses) | set(cand_responses), key=str):
        status_key = str(status)
        rsite = _Site(path, method=method, status=status_key)
        if status not in cand_responses:
            ctx.emit(rsite, "response_status_removed", True, None, f"response status {status_key} removed")
            continue
        if status not in base_responses:
            ctx.emit(rsite, "response_status_added", False, None, f"response status {status_key} added")
            continue
        base_resp, _ = _deref(base_responses[status], ctx.base_doc)
        cand_resp, _ = _deref(cand_responses[status], ctx.cand_doc)
        _diff_content(ctx, rsite, "response", base_resp.get("content") or {}, cand_resp.get("content") or {})


def diff_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` and ``candidate`` OpenAPI documents.

    Each document is a mapping (as from :func:`json.loads`) or its JSON text.
    Raises :class:`ValueError` for malformed JSON, non-mapping documents, or
    references that cannot be resolved locally.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    ctx = _Context(base_doc, cand_doc)
    base_paths = base_doc.get("paths") or {}
    cand_paths = cand_doc.get("paths") or {}

    for path in sorted(set(base_paths) | set(cand_paths)):
        site = _Site(path)
        if path not in cand_paths:
            ctx.emit(site, "path_removed", True, None, f"path {path} removed")
            continue
        if path not in base_paths:
            ctx.emit(site, "path_added", False, None, f"path {path} added")
            continue
        base_item, _ = _deref(base_paths[path], base_doc)
        cand_item, _ = _deref(cand_paths[path], cand_doc)
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            msite = _Site(path, method=method)
            if in_base and not in_cand:
                ctx.emit(msite, "method_removed", True, None, f"{method.upper()} {path} removed")
            elif in_cand and not in_base:
                ctx.emit(msite, "method_added", False, None, f"{method.upper()} {path} added")
            elif in_base and in_cand:
                base_op, _ = _deref(base_item[method], base_doc)
                cand_op, _ = _deref(cand_item[method], cand_doc)
                _diff_operation(ctx, path, method, base_item, cand_item, base_op, cand_op)

    changes = sorted(
        ctx.changes,
        key=lambda c: (
            c.path,
            HTTP_METHODS.index(c.method) if c.method in HTTP_METHODS else -1,
            c.status or "",
            c.location or "",
            c.name or "",
            c.kind,
            c.message,
        ),
    )
    return OpenApiDiffReport(changes=tuple(changes))
