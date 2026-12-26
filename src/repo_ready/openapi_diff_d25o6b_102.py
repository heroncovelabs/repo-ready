"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
``base`` and a ``candidate`` document and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference, sorted deterministically, and
a ``has_breaking_changes`` gate verdict.

Compared (OpenAPI 3.x subset):

* paths and HTTP methods (operations);
* operation parameters (path-level parameters are merged with operation
  parameters by ``(in, name)``), their ``required`` flag and schema;
* request body ``required`` flag, media types and schema;
* response status codes, their media types and schema;
* schema ``type``, ``enum``, object ``properties`` / ``required`` and
  ``items``, recursively.

Local ``$ref`` pointers (``#/components/...``) are resolved against the
document they came from.  Schema combinators (``allOf``, ``oneOf``,
``anyOf``) are not expanded.

Classification (``breaking`` is ``True`` for the first group only):

Breaking
    ``removed`` for a path, an operation, a response status, a response
    media type, a request body or a response property; ``required_added``
    or ``became_required`` for a request parameter, request body or request
    field; ``became_optional`` for a response property; ``type_changed``,
    ``type_narrowed`` (a type constraint added where there was none),
    ``enum_narrowed`` (enum values removed) and ``enum_added`` (an enum added
    where there was none), in request and response schemas alike.

Non-breaking
    ``added`` for anything; ``removed`` for a parameter or request field
    (servers ignore unknown input); ``required_added`` for a response
    property; ``became_required`` for a response property; ``became_optional``
    for a request parameter, request body or request field; ``type_widened``
    (type constraint removed), ``enum_widened`` (enum values added) and
    ``enum_removed`` (enum constraint removed).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "ApiChange",
    "HTTP_METHODS",
    "LOCATIONS",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Where a change happens.
LOCATIONS = (
    "path",
    "operation",
    "parameter",
    "request_body",
    "request_field",
    "response",
    "response_field",
)

_REQUEST_LOCATIONS = frozenset({"parameter", "request_body", "request_field"})
_RESPONSE_LOCATIONS = frozenset({"response", "response_field"})
_REMOVED_BREAKING = frozenset({"path", "operation", "response", "response_field", "request_body"})
_MAX_REF_HOPS = 64


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``kind`` is one of ``added``, ``removed``, ``required_added``,
    ``became_required``, ``became_optional``, ``type_changed``,
    ``type_narrowed``, ``type_widened``, ``enum_narrowed``, ``enum_widened``,
    ``enum_added``, ``enum_removed``.  ``location`` is one of
    :data:`LOCATIONS`.  ``method`` is the lower-case HTTP method for
    operation-level and below, else ``None``.  ``subject`` names the thing
    that changed (parameter ``in:name``, status code, media type, dotted field
    path such as ``body (application/json).address.zip``), ``None`` for a
    path.
    """

    kind: str
    location: str
    path: str
    method: str | None
    subject: str | None
    breaking: bool
    detail: str

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        return (
            self.path,
            self.method or "",
            self.location,
            self.subject or "",
            self.kind,
            self.detail,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "location": self.location,
            "path": self.path,
            "method": self.method,
            "subject": self.subject,
            "breaking": self.breaking,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes plus the gate verdict ``has_breaking_changes``."""

    changes: tuple[ApiChange, ...] = ()
    has_breaking_changes: bool = field(default=False)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _is_breaking(kind: str, location: str) -> bool:
    if kind == "added":
        return False
    if kind == "removed":
        return location in _REMOVED_BREAKING
    if kind in ("required_added", "became_required"):
        return location in _REQUEST_LOCATIONS
    if kind == "became_optional":
        return location in _RESPONSE_LOCATIONS
    if kind in ("type_widened", "enum_widened", "enum_removed"):
        return False
    # type_changed, type_narrowed, enum_narrowed, enum_added
    return True


class _Context:
    """Holds the two documents and collects changes for one comparison."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def record(
        self,
        kind: str,
        location: str,
        path: str,
        method: str | None,
        subject: str | None,
        detail: str = "",
    ) -> None:
        self.changes.append(
            ApiChange(
                kind=kind,
                location=location,
                path=path,
                method=method,
                subject=subject,
                breaking=_is_breaking(kind, location),
                detail=detail,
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
    """Follow local ``$ref`` pointers; unresolvable references are returned as-is."""
    for _ in range(_MAX_REF_HOPS):
        if not isinstance(node, Mapping) or not isinstance(node.get("$ref"), str):
            return node
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return node
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
    return node


def _as_map(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _types(schema: Mapping) -> frozenset[str] | None:
    declared = schema.get("type")
    if declared is None:
        return None
    if isinstance(declared, str):
        return frozenset({declared})
    return frozenset(str(item) for item in declared)


def _enum(schema: Mapping) -> dict[str, object] | None:
    values = schema.get("enum")
    if values is None:
        return None
    return {json.dumps(value, sort_keys=True, default=str): value for value in values}


def _compare_schema(
    ctx: _Context,
    base: object,
    candidate: object,
    *,
    location: str,
    path: str,
    method: str | None,
    subject: str,
    stack: frozenset[tuple[str | None, str | None]] = frozenset(),
) -> None:
    """Compare two schema nodes, recursing into properties and items."""
    ref_key = (
        base.get("$ref") if isinstance(base, Mapping) else None,
        candidate.get("$ref") if isinstance(candidate, Mapping) else None,
    )
    if ref_key != (None, None):
        if ref_key in stack:
            return  # recursive schema already being compared
        stack = stack | {ref_key}
    b = _as_map(_resolve(base, ctx.base))
    c = _as_map(_resolve(candidate, ctx.candidate))

    def record(kind: str, detail: str = "") -> None:
        ctx.record(kind, location, path, method, subject, detail)

    base_types, cand_types = _types(b), _types(c)
    if base_types != cand_types:
        if base_types is None:
            record("type_narrowed", f"type constrained to {sorted(cand_types or ())}")
        elif cand_types is None:
            record("type_widened", f"type constraint removed (was {sorted(base_types)})")
        else:
            record(
                "type_changed",
                f"type {sorted(base_types)} changed to {sorted(cand_types)}",
            )

    base_enum, cand_enum = _enum(b), _enum(c)
    if base_enum != cand_enum:
        if base_enum is None:
            record("enum_added", "enum constraint added")
        elif cand_enum is None:
            record("enum_removed", "enum constraint removed")
        else:
            removed = sorted(k for k in base_enum if k not in cand_enum)
            added = sorted(k for k in cand_enum if k not in base_enum)
            if removed:
                record("enum_narrowed", f"enum values removed: {', '.join(removed)}")
            if added:
                record("enum_widened", f"enum values added: {', '.join(added)}")

    base_props = _as_map(b.get("properties"))
    cand_props = _as_map(c.get("properties"))
    base_required = set(b.get("required") or [])
    cand_required = set(c.get("required") or [])
    names = set(base_props) | set(cand_props) | base_required | cand_required
    for name in sorted(names):
        sub = f"{subject}.{name}"
        in_base = name in base_props or name in base_required
        in_cand = name in cand_props or name in cand_required
        if in_base and not in_cand:
            ctx.record("removed", location, path, method, sub)
            continue
        if in_cand and not in_base:
            ctx.record("added", location, path, method, sub)
            if name in cand_required:
                ctx.record("required_added", location, path, method, sub)
            continue
        if name in cand_required and name not in base_required:
            ctx.record("became_required", location, path, method, sub)
        elif name in base_required and name not in cand_required:
            ctx.record("became_optional", location, path, method, sub)
        _compare_schema(
            ctx,
            base_props.get(name, {}),
            cand_props.get(name, {}),
            location=location,
            path=path,
            method=method,
            subject=sub,
            stack=stack,
        )

    if "items" in b or "items" in c:
        _compare_schema(
            ctx,
            b.get("items", {}),
            c.get("items", {}),
            location=location,
            path=path,
            method=method,
            subject=f"{subject}[]",
            stack=stack,
        )


def _merged_parameters(item: Mapping, operation: Mapping, document: Mapping) -> dict:
    """Path-level parameters overridden by operation parameters, keyed by (in, name)."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item, operation):
        for raw in source.get("parameters") or []:
            param = _as_map(_resolve(raw, document))
            if "name" in param and "in" in param:
                merged[(str(param["in"]), str(param["name"]))] = param
    return merged


def _is_required_param(param: Mapping) -> bool:
    return param.get("required") is True or param.get("in") == "path"


def _compare_parameters(
    ctx: _Context, base_item: Mapping, cand_item: Mapping,
    base_op: Mapping, cand_op: Mapping, path: str, method: str,
) -> None:
    base_params = _merged_parameters(base_item, base_op, ctx.base)
    cand_params = _merged_parameters(cand_item, cand_op, ctx.candidate)
    for key in sorted(set(base_params) | set(cand_params)):
        location_in, name = key
        subject = f"{location_in}:{name}"
        if key not in cand_params:
            ctx.record("removed", "parameter", path, method, subject)
            continue
        cand_param = cand_params[key]
        if key not in base_params:
            ctx.record("added", "parameter", path, method, subject)
            if _is_required_param(cand_param):
                ctx.record("required_added", "parameter", path, method, subject)
            continue
        base_param = base_params[key]
        was, now = _is_required_param(base_param), _is_required_param(cand_param)
        if now and not was:
            ctx.record("became_required", "parameter", path, method, subject)
        elif was and not now:
            ctx.record("became_optional", "parameter", path, method, subject)
        _compare_schema(
            ctx,
            base_param.get("schema", {}),
            cand_param.get("schema", {}),
            location="parameter",
            path=path,
            method=method,
            subject=subject,
        )


def _compare_content(
    ctx: _Context, base_content: object, cand_content: object, *,
    removed_location: str, schema_location: str, path: str, method: str,
    subject_prefix: str,
) -> None:
    base_map = _as_map(base_content)
    cand_map = _as_map(cand_content)
    for media in sorted(set(base_map) | set(cand_map)):
        if media not in cand_map:
            ctx.record("removed", removed_location, path, method, media)
        elif media not in base_map:
            ctx.record("added", removed_location, path, method, media)
        else:
            _compare_schema(
                ctx,
                _as_map(base_map[media]).get("schema", {}),
                _as_map(cand_map[media]).get("schema", {}),
                location=schema_location,
                path=path,
                method=method,
                subject=f"{subject_prefix} ({media})",
            )


def _compare_request_body(
    ctx: _Context, base_op: Mapping, cand_op: Mapping, path: str, method: str,
) -> None:
    base_body = _as_map(_resolve(base_op.get("requestBody"), ctx.base))
    cand_body = _as_map(_resolve(cand_op.get("requestBody"), ctx.candidate))
    if not base_body and not cand_body:
        return
    subject = "requestBody"
    if not base_body:
        ctx.record("added", "request_body", path, method, subject)
        if cand_body.get("required") is True:
            ctx.record("required_added", "request_body", path, method, subject)
        return
    if not cand_body:
        ctx.record("removed", "request_body", path, method, subject)
        return
    was, now = base_body.get("required") is True, cand_body.get("required") is True
    if now and not was:
        ctx.record("became_required", "request_body", path, method, subject)
    elif was and not now:
        ctx.record("became_optional", "request_body", path, method, subject)
    _compare_content(
        ctx, base_body.get("content"), cand_body.get("content"),
        removed_location="request_body", schema_location="request_field",
        path=path, method=method, subject_prefix="body",
    )


def _compare_responses(
    ctx: _Context, base_op: Mapping, cand_op: Mapping, path: str, method: str,
) -> None:
    base_responses = _as_map(base_op.get("responses"))
    cand_responses = _as_map(cand_op.get("responses"))
    for status in sorted(set(base_responses) | set(cand_responses), key=str):
        status = str(status)
        if status not in cand_responses:
            ctx.record("removed", "response", path, method, status)
            continue
        if status not in base_responses:
            ctx.record("added", "response", path, method, status)
            continue
        base_resp = _as_map(_resolve(base_responses[status], ctx.base))
        cand_resp = _as_map(_resolve(cand_responses[status], ctx.candidate))
        _compare_content(
            ctx, base_resp.get("content"), cand_resp.get("content"),
            removed_location="response", schema_location="response_field",
            path=path, method=method, subject_prefix=status,
        )


def compare_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Both arguments are OpenAPI documents as mappings or JSON text.  Returns an
    :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
    location, subject, kind and detail, and whose ``has_breaking_changes`` is
    ``True`` when at least one change is breaking.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    ctx = _Context(base_doc, cand_doc)
    base_paths = _as_map(base_doc.get("paths"))
    cand_paths = _as_map(cand_doc.get("paths"))

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            ctx.record("removed", "path", path, None, None)
            continue
        if path not in base_paths:
            ctx.record("added", "path", path, None, None)
            continue
        base_item = _as_map(_resolve(base_paths[path], base_doc))
        cand_item = _as_map(_resolve(cand_paths[path], cand_doc))
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                ctx.record("removed", "operation", path, method, None)
            elif in_cand and not in_base:
                ctx.record("added", "operation", path, method, None)
            elif in_base and in_cand:
                base_op = _as_map(_resolve(base_item[method], base_doc))
                cand_op = _as_map(_resolve(cand_item[method], cand_doc))
                _compare_parameters(ctx, base_item, cand_item, base_op, cand_op, path, method)
                _compare_request_body(ctx, base_op, cand_op, path, method)
                _compare_responses(ctx, base_op, cand_op, path, method)

    changes = tuple(sorted(ctx.changes, key=ApiChange.sort_key))
    return OpenApiDiff(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
