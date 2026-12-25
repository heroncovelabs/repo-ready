"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApiSpecs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiDiffReport` that
holds one :class:`OpenApiChange` per difference, plus the boolean
:attr:`OpenApiDiffReport.has_breaking_changes` gate verdict.

Breaking kinds (see :data:`BREAKING_KINDS`):

``endpoint_removed``
    A path, or one HTTP method of a kept path, is gone.
``parameter_required_added``
    A parameter is new and required, or an existing one became required.
``request_field_required_added``
    A request body field is new and required, or an existing one became required.
``response_status_removed``
    A response status code that the operation declared is gone.
``response_property_removed``
    A response body property that the operation declared is gone.
``enum_narrowed``
    An ``enum`` lost values, or was introduced where none existed.

Non-breaking kinds: ``endpoint_added``, ``parameter_added``,
``parameter_removed``, ``request_field_added``, ``request_field_removed``,
``response_status_added``, ``response_property_added`` and ``enum_widened``.

Operations are matched by path key and HTTP method.  An operation's
parameters are the path-level ``parameters`` overridden by its own, keyed by
``in`` and ``name``; path parameters are always required.  Request and
response bodies are read from ``application/json`` when present, otherwise
from the first media type by name.  Schemas are compared through their
``properties``, ``required``, ``enum`` and ``items``.  Local ``$ref``
pointers such as ``#/components/schemas/Pet`` are resolved; other
references are not.  Recursion is capped at :data:`MAX_DEPTH` levels.

Changes are sorted by path, method (paths first), kind in
:data:`CHANGE_KINDS` order, location, name and detail, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "MAX_DEPTH",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compareOpenApiSpecs",
]

#: Every kind of change, in the order changes with the same path and method are reported.
CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "parameter_required_added",
    "parameter_added",
    "parameter_removed",
    "request_field_required_added",
    "request_field_added",
    "request_field_removed",
    "response_status_removed",
    "response_status_added",
    "response_property_removed",
    "response_property_added",
    "enum_narrowed",
    "enum_widened",
)
#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_required_added",
        "request_field_required_added",
        "response_status_removed",
        "response_property_removed",
        "enum_narrowed",
    }
)
#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
#: Maximum schema nesting and ``$ref`` chain length followed.
MAX_DEPTH = 32

_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is the parameter's ``in`` value, ``"request"`` for request
    bodies, or ``"response <code>"`` for responses; ``None`` otherwise.
    ``name`` is the parameter name, the status code, or the dotted field path
    (``address.zip``, ``items[].id``); ``None`` when not applicable.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    name: str | None
    detail: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents, with the gate verdict."""

    changes: list[OpenApiChange] = field(default_factory=list)

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> list[OpenApiChange]:
        """The breaking changes, in report order."""
        return [change for change in self.changes if change.breaking]


@dataclass
class _Scope:
    base_root: Mapping
    cand_root: Mapping
    path: str
    changes: list
    active: set = field(default_factory=set)


def compareOpenApiSpecs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``base`` and ``candidate`` OpenAPI documents.

    Raises :class:`TypeError` when either document is not a mapping, and
    :class:`ValueError` when a document's ``paths`` is not a mapping.
    """
    base_paths = _paths(base, "base")
    cand_paths = _paths(candidate, "candidate")
    changes: list[OpenApiChange] = []
    for path in sorted(set(base_paths) | set(cand_paths)):
        scope = _Scope(base, candidate, path, changes)
        if path not in cand_paths:
            _emit(scope, "endpoint_removed", f"path {path} removed")
            continue
        if path not in base_paths:
            _emit(scope, "endpoint_added", f"path {path} added")
            continue
        bitem = _mapping(base_paths[path])
        citem = _mapping(cand_paths[path])
        for method in HTTP_METHODS:
            bop = _operation(bitem, method)
            cop = _operation(citem, method)
            if bop is None and cop is None:
                continue
            label = f"{method.upper()} {path}"
            if cop is None:
                _emit(scope, "endpoint_removed", f"{label} removed", method=method)
            elif bop is None:
                _emit(scope, "endpoint_added", f"{label} added", method=method)
            else:
                _diff_operation(scope, method, bitem, citem, bop, cop)
    changes.sort(key=_sort_key)
    return OpenApiDiffReport(changes=changes)


def _require_mapping(value: object, label: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")


def _paths(document: Mapping, label: str) -> Mapping:
    _require_mapping(document, label)
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be a mapping")
    return paths


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return value if isinstance(value, list) else []


def _operation(item: Mapping, method: str) -> Mapping | None:
    op = item.get(method)
    return op if isinstance(op, Mapping) else None


def _emit(
    scope: _Scope,
    kind: str,
    detail: str,
    *,
    method: str | None = None,
    name: str | None = None,
    location: str | None = None,
) -> None:
    scope.changes.append(
        OpenApiChange(
            kind=kind,
            breaking=kind in BREAKING_KINDS,
            path=scope.path,
            method=method,
            location=location,
            name=name,
            detail=detail,
        )
    )


def _pointer(root: Mapping, ref: str) -> object:
    if not ref.startswith("#/"):
        return None
    node: object = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _resolve(node: object, root: Mapping) -> object:
    for _ in range(MAX_DEPTH):
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if not isinstance(ref, str):
            return node
        node = _pointer(root, ref)
        if node is None:
            return {}
    return {}


def _parameters(item: Mapping, op: Mapping, root: Mapping) -> dict:
    """Map ``(in, name)`` to whether the parameter is required; operation wins."""
    result: dict = {}
    for source in (item.get("parameters"), op.get("parameters")):
        for raw in _list(source):
            param = _resolve(raw, root)
            if not isinstance(param, Mapping) or "name" not in param or "in" not in param:
                continue
            location = str(param["in"])
            required = location == "path" or param.get("required") is True
            result[(location, str(param["name"]))] = required
    return result


def _body_schema(node: object, root: Mapping) -> object:
    node = _resolve(node, root)
    content = _mapping(node.get("content") if isinstance(node, Mapping) else None)
    if not content:
        return None
    media = content.get("application/json")
    if media is None:
        media = content[sorted(content, key=str)[0]]
    return _mapping(media).get("schema")


def _diff_operation(
    scope: _Scope, method: str, bitem: Mapping, citem: Mapping, bop: Mapping, cop: Mapping
) -> None:
    bparams = _parameters(bitem, bop, scope.base_root)
    cparams = _parameters(citem, cop, scope.cand_root)
    for key in sorted(set(bparams) | set(cparams)):
        location, name = key
        label = f"{location} parameter {name}"
        if key not in cparams:
            _emit(scope, "parameter_removed", f"{label} removed",
                  method=method, name=name, location=location)
        elif key not in bparams:
            kind = "parameter_required_added" if cparams[key] else "parameter_added"
            _emit(scope, kind, f"{label} added", method=method, name=name, location=location)
        elif cparams[key] and not bparams[key]:
            _emit(scope, "parameter_required_added", f"{label} became required",
                  method=method, name=name, location=location)

    bbody = _body_schema(bop.get("requestBody"), scope.base_root)
    cbody = _body_schema(cop.get("requestBody"), scope.cand_root)
    if bbody is not None and cbody is not None:
        _diff_schema(bbody, cbody, scope, method, "request", "request", None, 0)

    bresp = {str(code): value for code, value in _mapping(bop.get("responses")).items()}
    cresp = {str(code): value for code, value in _mapping(cop.get("responses")).items()}
    for code in sorted(set(bresp) | set(cresp)):
        location = f"response {code}"
        if code not in cresp:
            _emit(scope, "response_status_removed", f"status {code} removed",
                  method=method, name=code, location=location)
        elif code not in bresp:
            _emit(scope, "response_status_added", f"status {code} added",
                  method=method, name=code, location=location)
        else:
            bschema = _body_schema(bresp[code], scope.base_root)
            cschema = _body_schema(cresp[code], scope.cand_root)
            if bschema is not None and cschema is not None:
                _diff_schema(bschema, cschema, scope, method, "response", location, None, 0)


def _diff_schema(
    base: object,
    cand: object,
    scope: _Scope,
    method: str,
    direction: str,
    location: str,
    field: str | None,
    depth: int,
) -> None:
    """Diff two schemas; ``direction`` is ``"request"`` or ``"response"``."""
    if depth > MAX_DEPTH:
        return
    bschema = _resolve(base, scope.base_root)
    cschema = _resolve(cand, scope.cand_root)
    if not isinstance(bschema, Mapping) or not isinstance(cschema, Mapping):
        return
    key = (id(bschema), id(cschema))
    if key in scope.active:  # a $ref cycle: this pair is already being compared
        return
    scope.active.add(key)
    try:
        _diff_resolved(bschema, cschema, scope, method, direction, location, field, depth)
    finally:
        scope.active.discard(key)


def _diff_resolved(
    bschema: Mapping,
    cschema: Mapping,
    scope: _Scope,
    method: str,
    direction: str,
    location: str,
    field: str | None,
    depth: int,
) -> None:
    _diff_enum(bschema, cschema, scope, method, location, field)

    bprops = _mapping(bschema.get("properties"))
    cprops = _mapping(cschema.get("properties"))
    brequired = _list(bschema.get("required"))
    crequired = _list(cschema.get("required"))
    for prop in sorted(set(bprops) | set(cprops)):
        sub = f"{field}.{prop}" if field else prop
        if prop not in cprops:
            kind = "request_field_removed" if direction == "request" else "response_property_removed"
            _emit(scope, kind, f"field {sub} removed",
                  method=method, name=sub, location=location)
        elif prop not in bprops:
            if direction == "response":
                _emit(scope, "response_property_added", f"field {sub} added",
                      method=method, name=sub, location=location)
            elif prop in crequired:
                _emit(scope, "request_field_required_added", f"required field {sub} added",
                      method=method, name=sub, location=location)
            else:
                _emit(scope, "request_field_added", f"optional field {sub} added",
                      method=method, name=sub, location=location)
        else:
            if direction == "request" and prop in crequired and prop not in brequired:
                _emit(scope, "request_field_required_added", f"field {sub} became required",
                      method=method, name=sub, location=location)
            _diff_schema(bprops[prop], cprops[prop], scope, method, direction,
                         location, sub, depth + 1)

    bitems = bschema.get("items")
    citems = cschema.get("items")
    if isinstance(bitems, Mapping) and isinstance(citems, Mapping):
        sub = f"{field}[]" if field else "[]"
        _diff_schema(bitems, citems, scope, method, direction, location, sub, depth + 1)


def _diff_enum(
    bschema: Mapping,
    cschema: Mapping,
    scope: _Scope,
    method: str,
    location: str,
    field: str | None,
) -> None:
    benum = bschema.get("enum")
    cenum = cschema.get("enum")
    if not isinstance(benum, list) and not isinstance(cenum, list):
        return
    where = field or "value"
    if not isinstance(benum, list):
        _emit(scope, "enum_narrowed", f"enum introduced on {where}",
              method=method, name=field, location=location)
        return
    if not isinstance(cenum, list):
        _emit(scope, "enum_widened", f"enum dropped from {where}",
              method=method, name=field, location=location)
        return
    removed = [value for value in benum if value not in cenum]
    added = [value for value in cenum if value not in benum]
    if removed:
        _emit(scope, "enum_narrowed", f"enum values removed from {where}: {removed!r}",
              method=method, name=field, location=location)
    if added:
        _emit(scope, "enum_widened", f"enum values added to {where}: {added!r}",
              method=method, name=field, location=location)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method or "", -1),
        _KIND_ORDER[change.kind],
        change.location or "",
        change.name or "",
        change.detail,
    )
