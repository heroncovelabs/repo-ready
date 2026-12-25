"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, as returned by :func:`json.loads`) and returns an
:class:`OpenApiDiffReport`.  The report holds one :class:`OpenApiChange` per
difference, sorted deterministically, and the gate verdict
:attr:`OpenApiDiffReport.has_breaking_changes`.

The comparison covers paths, HTTP methods, parameters, request and response
schemas (including nested object properties and array items) and response
status codes.  Each change has a fixed kind, and the kind fixes whether it is
breaking (see :data:`CHANGE_BREAKING`):

Breaking
    ``endpoint_removed`` (a path or method that is gone),
    ``required_parameter_added``, ``parameter_required`` (an optional
    parameter became required), ``request_field_required`` (a request field
    is new and required, or was optional and became required),
    ``request_body_required`` (an optional request body became required),
    ``request_media_type_removed``, ``response_media_type_removed``,
    ``response_status_removed``, ``response_property_removed``,
    ``type_changed`` (both sides declare a ``type`` and they differ, in a
    request or a response) and ``enum_narrowed`` (a request or response
    value set lost values, or an enum was added where none was declared).
Non-breaking
    ``endpoint_added``, ``parameter_added``, ``parameter_removed``,
    ``parameter_optional`` (a required parameter became optional),
    ``request_field_added`` (an optional request field), ``request_field_optional``,
    ``request_field_removed``, ``request_media_type_added``,
    ``response_media_type_added``, ``response_status_added``,
    ``response_property_added``, ``enum_widened`` (values were added, or the
    enum constraint was dropped) and ``request_body_optional`` (a required
    request body became optional).

Each change records the method and path, a ``location`` (``parameter``,
``request:<media type>`` or ``response:<status>:<media type>``, or the bare
``request`` / ``response`` for media type and status changes) and a
``subject`` (a parameter as ``in:name``, a field as a dotted path with
``[]`` for array items, or a status or media type).

Local ``$ref`` pointers (``#/components/...``) are resolved in both
documents; a recursive schema is compared once per pair of references.  A
non-local or missing ``$ref`` raises :class:`ValueError`; a document or
``paths`` value that is not a mapping raises :class:`TypeError`.  Inputs are
not modified.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "CHANGE_BREAKING",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

HTTP_METHODS: tuple[str, ...] = (
    "delete",
    "get",
    "head",
    "options",
    "patch",
    "post",
    "put",
    "trace",
)

# Every change kind and whether it is breaking.  The kind alone decides.
CHANGE_BREAKING: dict[str, bool] = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "parameter_added": False,
    "required_parameter_added": True,
    "parameter_removed": False,
    "parameter_required": True,
    "parameter_optional": False,
    "request_body_required": True,
    "request_body_optional": False,
    "request_media_type_added": False,
    "request_media_type_removed": True,
    "request_field_added": False,
    "request_field_required": True,
    "request_field_optional": False,
    "request_field_removed": False,
    "response_media_type_added": False,
    "response_media_type_removed": True,
    "response_status_added": False,
    "response_status_removed": True,
    "response_property_added": False,
    "response_property_removed": True,
    "type_changed": True,
    "enum_narrowed": True,
    "enum_widened": False,
}

_MAX_REF_HOPS = 32


@dataclass(frozen=True, order=True)
class OpenApiChange:
    """One difference between the base and the candidate document."""

    path: str
    method: str
    location: str
    subject: str
    kind: str
    message: str = ""

    @property
    def breaking(self) -> bool:
        return CHANGE_BREAKING[self.kind]


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents, with the breaking-change gate."""

    changes: tuple[OpenApiChange, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


@dataclass
class _Ctx:
    base_doc: Mapping
    cand_doc: Mapping
    path: str
    method: str
    location: str
    out: list[OpenApiChange]

    def emit(self, kind: str, subject: str, message: str, location: str | None = None) -> None:
        self.out.append(
            OpenApiChange(
                path=self.path,
                method=self.method,
                location=self.location if location is None else location,
                subject=subject,
                kind=kind,
                message=message,
            )
        )


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted change report."""
    base_doc = _document(base, "base")
    cand_doc = _document(candidate, "candidate")
    out: list[OpenApiChange] = []

    base_paths = _mapping(base_doc.get("paths"), "base paths")
    cand_paths = _mapping(cand_doc.get("paths"), "candidate paths")

    for path in sorted(set(base_paths) | set(cand_paths)):
        base_item = _mapping(base_paths.get(path), f"path {path!r}") if path in base_paths else None
        cand_item = _mapping(cand_paths.get(path), f"path {path!r}") if path in cand_paths else None
        base_ops = _operations(base_item)
        cand_ops = _operations(cand_item)

        if base_item is not None and cand_item is None:
            if not base_ops:
                _Ctx(base_doc, cand_doc, path, "", "path", out).emit(
                    "endpoint_removed", path, f"path {path} was removed"
                )
            for method in sorted(base_ops):
                ctx = _Ctx(base_doc, cand_doc, path, method, "operation", out)
                ctx.emit("endpoint_removed", method, f"{method.upper()} {path} was removed")
            continue
        if cand_item is not None and base_item is None:
            if not cand_ops:
                _Ctx(base_doc, cand_doc, path, "", "path", out).emit(
                    "endpoint_added", path, f"path {path} was added"
                )
            for method in sorted(cand_ops):
                ctx = _Ctx(base_doc, cand_doc, path, method, "operation", out)
                ctx.emit("endpoint_added", method, f"{method.upper()} {path} was added")
            continue

        for method in sorted(set(base_ops) | set(cand_ops)):
            ctx = _Ctx(base_doc, cand_doc, path, method, "operation", out)
            if method not in cand_ops:
                ctx.emit("endpoint_removed", method, f"{method.upper()} {path} was removed")
                continue
            if method not in base_ops:
                ctx.emit("endpoint_added", method, f"{method.upper()} {path} was added")
                continue
            _compare_operation(ctx, base_item, base_ops[method], cand_item, cand_ops[method])

    out.sort()
    return OpenApiDiffReport(changes=tuple(out))


# ---------------------------------------------------------------- helpers


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} document must be a mapping, got {type(value).__name__}")
    return value


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _operations(item: Mapping | None) -> dict[str, Mapping]:
    if item is None:
        return {}
    return {
        method: _mapping(item[method], f"operation {method}")
        for method in HTTP_METHODS
        if method in item
    }


def _resolve(doc: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last reference used."""
    ref_key: str | None = None
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long at {ref!r}")
        target: object = doc
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        ref_key = ref
        node = target
    if node is None:
        return {}, ref_key
    if not isinstance(node, Mapping):
        # Boolean schemas (OpenAPI 3.1) and other non-object schemas carry no constraints.
        return {}, ref_key
    return node, ref_key


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _type_key(value: object) -> object:
    if isinstance(value, list):
        return tuple(sorted(str(item) for item in value))
    return value


def _fmt(value: object) -> str:
    return repr(value)


# ------------------------------------------------------- operation compare


def _compare_operation(
    ctx: _Ctx,
    base_item: Mapping,
    base_op: Mapping,
    cand_item: Mapping,
    cand_op: Mapping,
) -> None:
    _compare_parameters(ctx, base_item, base_op, cand_item, cand_op)
    _compare_request(ctx, base_op, cand_op)
    _compare_responses(ctx, base_op, cand_op)


def _parameters(doc: Mapping, item: Mapping, op: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map (location, name) to the resolved parameter; operation entries override path-level ones."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if source is None:
            continue
        if not isinstance(source, list):
            raise TypeError("parameters must be a list")
        for raw in source:
            param, _ = _resolve(doc, raw)
            if "name" not in param or "in" not in param:
                raise ValueError("parameter must declare 'name' and 'in'")
            merged[(str(param["in"]), str(param["name"]))] = param
    return merged


def _compare_parameters(
    ctx: _Ctx,
    base_item: Mapping,
    base_op: Mapping,
    cand_item: Mapping,
    cand_op: Mapping,
) -> None:
    base_params = _parameters(ctx.base_doc, base_item, base_op)
    cand_params = _parameters(ctx.cand_doc, cand_item, cand_op)
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        subject = f"{location}:{name}"
        if key not in cand_params:
            ctx.emit("parameter_removed", subject, f"parameter {subject} was removed", "parameter")
            continue
        cand = cand_params[key]
        if key not in base_params:
            if _required_param(cand):
                ctx.emit(
                    "required_parameter_added",
                    subject,
                    f"required parameter {subject} was added",
                    "parameter",
                )
            else:
                ctx.emit("parameter_added", subject, f"parameter {subject} was added", "parameter")
            continue
        base = base_params[key]
        was_required = _required_param(base)
        is_required = _required_param(cand)
        if not was_required and is_required:
            ctx.emit("parameter_required", subject, f"parameter {subject} became required", "parameter")
        elif was_required and not is_required:
            ctx.emit("parameter_optional", subject, f"parameter {subject} became optional", "parameter")
        _compare_schema(
            ctx,
            ctx.base_doc,
            ctx.cand_doc,
            base.get("schema"),
            cand.get("schema"),
            subject,
            "request",
            (),
            location="parameter",
        )


def _required_param(param: Mapping) -> bool:
    if param.get("in") == "path":
        return True
    return param.get("required") is True


def _compare_request(ctx: _Ctx, base_op: Mapping, cand_op: Mapping) -> None:
    base_body, _ = _resolve(ctx.base_doc, base_op.get("requestBody"))
    cand_body, _ = _resolve(ctx.cand_doc, cand_op.get("requestBody"))
    if base_body and cand_body:
        was = base_body.get("required") is True
        now = cand_body.get("required") is True
        if not was and now:
            ctx.emit("request_body_required", "requestBody", "request body became required", "request")
        elif was and not now:
            ctx.emit("request_body_optional", "requestBody", "request body became optional", "request")
    base_media = _content(ctx.base_doc, base_body)
    cand_media = _content(ctx.cand_doc, cand_body)
    for media in sorted(set(base_media) | set(cand_media)):
        location = f"request:{media}"
        if media not in cand_media:
            ctx.emit(
                "request_media_type_removed",
                media,
                f"request media type {media} was removed",
                "request",
            )
        elif media not in base_media:
            ctx.emit(
                "request_media_type_added",
                media,
                f"request media type {media} was added",
                "request",
            )
        _compare_schema(
            ctx,
            ctx.base_doc,
            ctx.cand_doc,
            base_media.get(media),
            cand_media.get(media),
            "",
            "request",
            (),
            location=location,
        )


def _compare_responses(ctx: _Ctx, base_op: Mapping, cand_op: Mapping) -> None:
    base_responses = _mapping(base_op.get("responses"), "responses")
    cand_responses = _mapping(cand_op.get("responses"), "responses")
    for status in sorted(set(base_responses) | set(cand_responses), key=str):
        status = str(status)
        if status not in cand_responses:
            ctx.emit("response_status_removed", status, f"response {status} was removed", "response")
            continue
        if status not in base_responses:
            ctx.emit("response_status_added", status, f"response {status} was added", "response")
            continue
        base_resp, _ = _resolve(ctx.base_doc, base_responses[status])
        cand_resp, _ = _resolve(ctx.cand_doc, cand_responses[status])
        base_media = _content(ctx.base_doc, base_resp)
        cand_media = _content(ctx.cand_doc, cand_resp)
        for media in sorted(set(base_media) | set(cand_media)):
            location = f"response:{status}:{media}"
            if media not in cand_media:
                ctx.emit(
                    "response_media_type_removed",
                    f"{status}:{media}",
                    f"response {status} media type {media} was removed",
                    f"response:{status}",
                )
                continue
            if media not in base_media:
                ctx.emit(
                    "response_media_type_added",
                    f"{status}:{media}",
                    f"response {status} media type {media} was added",
                    f"response:{status}",
                )
                continue
            _compare_schema(
                ctx,
                ctx.base_doc,
                ctx.cand_doc,
                base_media[media],
                cand_media[media],
                "",
                "response",
                (),
                location=location,
            )


def _content(doc: Mapping, node: Mapping) -> dict[str, object]:
    content = _mapping(node.get("content"), "content") if node else {}
    result: dict[str, object] = {}
    for media, value in content.items():
        media_obj, _ = _resolve(doc, value) if isinstance(value, Mapping) else ({}, None)
        result[str(media)] = media_obj.get("schema") if media_obj else None
    return result


# ----------------------------------------------------------- schema compare


def _compare_schema(
    ctx: _Ctx,
    base_doc: Mapping,
    cand_doc: Mapping,
    base_node: object,
    cand_node: object,
    field_path: str,
    side: str,
    stack: tuple[tuple[str | None, str | None], ...],
    location: str | None = None,
) -> None:
    """Compare two schemas; ``side`` is ``request`` or ``response``."""
    base_s, base_ref = _resolve(base_doc, base_node)
    cand_s, cand_ref = _resolve(cand_doc, cand_node)
    if base_ref is not None or cand_ref is not None:
        key = (base_ref, cand_ref)
        if key in stack:
            return
        stack = stack + (key,)

    loc = ctx.location if location is None else location
    subject_field = field_path

    base_type = _type_key(base_s.get("type"))
    cand_type = _type_key(cand_s.get("type"))
    if base_type is not None and cand_type is not None and base_type != cand_type:
        ctx.emit(
            "type_changed",
            subject_field,
            f"type of {subject_field or 'value'} changed from {_fmt(base_s.get('type'))} "
            f"to {_fmt(cand_s.get('type'))}",
            loc,
        )

    _compare_enum(ctx, base_s, cand_s, subject_field, loc)

    base_props = _mapping(base_s.get("properties"), "properties")
    cand_props = _mapping(cand_s.get("properties"), "properties")
    base_req = set(_str_list(base_s.get("required")))
    cand_req = set(_str_list(cand_s.get("required")))
    for name in sorted(set(base_props) | set(cand_props)):
        sub = _join(field_path, str(name))
        if name not in cand_props:
            if side == "request":
                ctx.emit("request_field_removed", sub, f"request field {sub} was removed", loc)
            else:
                ctx.emit("response_property_removed", sub, f"response property {sub} was removed", loc)
            continue
        if name not in base_props:
            if side == "request":
                if name in cand_req:
                    ctx.emit(
                        "request_field_required",
                        sub,
                        f"new required request field {sub} was added",
                        loc,
                    )
                else:
                    ctx.emit("request_field_added", sub, f"optional request field {sub} was added", loc)
            else:
                ctx.emit("response_property_added", sub, f"response property {sub} was added", loc)
            continue
        if side == "request":
            if name in cand_req and name not in base_req:
                ctx.emit(
                    "request_field_required",
                    sub,
                    f"request field {sub} became required",
                    loc,
                )
            elif name in base_req and name not in cand_req:
                ctx.emit(
                    "request_field_optional",
                    sub,
                    f"request field {sub} became optional",
                    loc,
                )
        _compare_schema(
            ctx, base_doc, cand_doc, base_props[name], cand_props[name], sub, side, stack, location
        )

    if "items" in base_s and "items" in cand_s:
        _compare_schema(
            ctx,
            base_doc,
            cand_doc,
            base_s["items"],
            cand_s["items"],
            f"{field_path}[]",
            side,
            stack,
            location,
        )


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _compare_enum(ctx: _Ctx, base_s: Mapping, cand_s: Mapping, subject: str, loc: str) -> None:
    base_enum = base_s.get("enum")
    cand_enum = cand_s.get("enum")
    label = subject or "value"
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        ctx.emit("enum_narrowed", subject, f"{label} is now restricted to an enum", loc)
        return
    if cand_enum is None:
        ctx.emit("enum_widened", subject, f"enum constraint on {label} was removed", loc)
        return
    base_values = list(base_enum) if isinstance(base_enum, list) else [base_enum]
    cand_values = list(cand_enum) if isinstance(cand_enum, list) else [cand_enum]
    removed = [value for value in base_values if value not in cand_values]
    added = [value for value in cand_values if value not in base_values]
    if removed:
        ctx.emit(
            "enum_narrowed",
            subject,
            f"enum on {label} lost values {[_fmt(v) for v in removed]}",
            loc,
        )
    if added:
        ctx.emit(
            "enum_widened",
            subject,
            f"enum on {label} gained values {[_fmt(v) for v in added]}",
            loc,
        )

