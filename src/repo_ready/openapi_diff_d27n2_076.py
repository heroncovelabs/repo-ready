"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns a :class:`DiffReport` holding one
:class:`ChangeRecord` per difference, sorted deterministically.  Each record
has a ``breaking`` flag; :attr:`DiffReport.has_breaking_changes` is the gate
verdict.

Compared (OpenAPI subset):

* paths and HTTP operations (``get`` ... ``trace``);
* parameters, merged from path level and operation level and identified by
  ``(in, name)``; path parameters are always required;
* request bodies and response objects, with their media types;
* JSON schemas: ``type``, ``enum``, ``properties``, ``required``, ``items``,
  recursively.  Local ``$ref`` pointers are resolved.

Not compared: ``allOf``/``oneOf``/``anyOf``, ``additionalProperties``,
callbacks, links, headers and security.

Classification:

===========================================  ==========  ============
Change                                       Breaking?   Kind
===========================================  ==========  ============
path or operation removed                    yes         path_removed, operation_removed
path or operation added                      no          path_added, operation_added
parameter added, required                    yes         parameter_added
parameter added, optional                    no          parameter_added
parameter removed                            no          parameter_removed
parameter optional -> required               yes         parameter_required
parameter required -> optional               no          parameter_optional
request body added, required / optional      yes / no    request_body_added
request body removed                         no          request_body_removed
request body optional -> required            yes         request_body_required
request body required -> optional            no          request_body_optional
request media type removed / added           yes / no    request_media_removed / _added
request field added, required / optional     yes / no    request_field_added
request field removed                        no          request_field_removed
request field optional -> required           yes         request_field_required
request field required -> optional           no          request_field_optional
response status removed / added              yes / no    response_status_removed / _added
response media type removed / added          yes / no    response_media_removed / _added
response property removed                    yes         response_property_removed
response property added                      no          response_property_added
response property optional -> required       no          response_property_required
response property required -> optional       yes         response_property_optional
schema ``type`` changed                      yes         type_changed
enum added where none, or values removed     yes         enum_narrowed
enum removed, or values added                no          enum_widened
===========================================  ==========  ============

Enum and type rules apply the same way to parameters, request fields and
response properties.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["HTTP_METHODS", "ChangeRecord", "DiffReport", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` and ``status`` are ``None`` when the change is not scoped to
    an operation or response.  ``location`` names the parameter
    (``query:limit``), the body (``body``), or a schema field
    (``body.address.zip``, ``body.items[]``).
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All differences, sorted by path, method, status, location, kind, message."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)


@dataclass
class _Walk:
    """Walk state: both documents, the current site and the collected records."""

    base: Mapping
    candidate: Mapping
    path: str = ""
    method: str | None = None
    status: str | None = None
    changes: list[ChangeRecord] = field(default_factory=list)
    active: set = field(default_factory=set)

    def add(self, kind: str, breaking: bool, location: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(kind, breaking, self.path, self.method, self.status, location, message)
        )


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node``."""
    seen: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.append(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _node(document: Mapping, node: object, label: str) -> Mapping | None:
    """Resolve ``node`` to a mapping; ``None`` stays ``None`` (absent)."""
    resolved = _resolve(document, node, label)
    if resolved is None:
        return None
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label}: expected an object, got {resolved!r}")
    return resolved


def _children(document: Mapping, value: object, label: str) -> dict[str, Mapping]:
    """Map the entries of a ``properties``/``content``/``responses`` object by name."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label}: expected an object, got {value!r}")
    result: dict[str, Mapping] = {}
    for name, entry in value.items():
        resolved = _node(document, entry, f"{label} {name}")
        result[str(name)] = resolved if resolved is not None else {}
    return result


def _required_names(schema: Mapping) -> set[str]:
    names = schema.get("required")
    return {name for name in names if isinstance(name, str)} if isinstance(names, list) else set()


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    return values if isinstance(values, list) else None


def _check_schema(w: _Walk, ctx: str, base: object, cand: object, loc: str) -> None:
    """Compare two schema nodes at ``loc``; ``ctx`` is ``request`` or ``response``."""
    b = _node(w.base, base, f"base {loc}") or {}
    c = _node(w.candidate, cand, f"candidate {loc}") or {}
    key = (id(b), id(c))
    if key in w.active:
        return
    w.active.add(key)
    try:
        if "type" in b and "type" in c and _key(b["type"]) != _key(c["type"]):
            w.add(
                "type_changed", True, loc,
                f"type of {loc} changed from {json.dumps(b['type'])} to {json.dumps(c['type'])}",
            )

        be, ce = _enum_values(b), _enum_values(c)
        if ce is not None and be is None:
            w.add("enum_narrowed", True, loc, f"enum added to {loc}")
        elif be is not None and ce is None:
            w.add("enum_widened", False, loc, f"enum removed from {loc}")
        elif be is not None and ce is not None:
            base_keys = {_key(v) for v in be}
            cand_keys = {_key(v) for v in ce}
            removed = sorted(base_keys - cand_keys)
            added = sorted(cand_keys - base_keys)
            if removed:
                w.add(
                    "enum_narrowed", True, loc,
                    f"enum of {loc} lost values {', '.join(removed)}",
                )
            if added:
                w.add(
                    "enum_widened", False, loc,
                    f"enum of {loc} gained values {', '.join(added)}",
                )

        request = ctx == "request"
        bp = _children(w.base, b.get("properties"), f"base {loc} properties")
        cp = _children(w.candidate, c.get("properties"), f"candidate {loc} properties")
        bq, cq = _required_names(b), _required_names(c)
        for name in sorted(set(bp) | set(cp)):
            field_loc = f"{loc}.{name}"
            if name not in cp:
                if request:
                    w.add("request_field_removed", False, field_loc, f"request field {field_loc} was removed")
                else:
                    w.add("response_property_removed", True, field_loc, f"response property {field_loc} was removed")
            elif name not in bp:
                required = name in cq
                if request:
                    w.add(
                        "request_field_added", required, field_loc,
                        f"{'required' if required else 'optional'} request field {field_loc} was added",
                    )
                else:
                    w.add("response_property_added", False, field_loc, f"response property {field_loc} was added")
            else:
                was, now = name in bq, name in cq
                if was != now:
                    if request:
                        if now:
                            w.add("request_field_required", True, field_loc, f"request field {field_loc} became required")
                        else:
                            w.add("request_field_optional", False, field_loc, f"request field {field_loc} became optional")
                    else:
                        if now:
                            w.add("response_property_required", False, field_loc, f"response property {field_loc} became required")
                        else:
                            w.add("response_property_optional", True, field_loc, f"response property {field_loc} became optional")
                _check_schema(w, ctx, bp[name], cp[name], field_loc)

        items_base, items_cand = b.get("items"), c.get("items")
        if items_base is not None and items_cand is not None:
            _check_schema(w, ctx, items_base, items_cand, f"{loc}[]")
    finally:
        w.active.discard(key)


def _check_content(w: _Walk, ctx: str, base: Mapping, cand: Mapping) -> None:
    """Compare the media types of a request body or response object."""
    bm = _children(w.base, base.get("content"), f"base {ctx} content")
    cm = _children(w.candidate, cand.get("content"), f"candidate {ctx} content")
    for media in sorted(set(bm) | set(cm)):
        if media not in cm:
            w.add(f"{ctx}_media_removed", True, "body", f"{ctx} media type {media} was removed")
        elif media not in bm:
            w.add(f"{ctx}_media_added", False, "body", f"{ctx} media type {media} was added")
        else:
            _check_schema(w, ctx, bm[media].get("schema"), cm[media].get("schema"), "body")


def _check_parameters(w: _Walk, base_item: Mapping, base_op: Mapping, cand_item: Mapping, cand_op: Mapping) -> None:
    bp = _effective_parameters(w.base, base_item, base_op, "base")
    cp = _effective_parameters(w.candidate, cand_item, cand_op, "candidate")
    for key in sorted(set(bp) | set(cp)):
        loc = f"{key[0]}:{key[1]}"
        if key not in cp:
            w.add("parameter_removed", False, loc, f"parameter {loc} was removed")
        elif key not in bp:
            required = _is_required(key[0], cp[key])
            w.add(
                "parameter_added", required, loc,
                f"{'required' if required else 'optional'} parameter {loc} was added",
            )
        else:
            was, now = _is_required(key[0], bp[key]), _is_required(key[0], cp[key])
            if was != now:
                if now:
                    w.add("parameter_required", True, loc, f"parameter {loc} became required")
                else:
                    w.add("parameter_optional", False, loc, f"parameter {loc} became optional")
            _check_schema(w, "request", bp[key].get("schema"), cp[key].get("schema"), loc)


def _is_required(location: str, parameter: Mapping) -> bool:
    return location == "path" or parameter.get("required") is True


def _effective_parameters(document: Mapping, item: Mapping, operation: Mapping, label: str) -> dict[tuple[str, str], Mapping]:
    """Path-level parameters overridden by operation-level ones, keyed by ``(in, name)``."""
    result: dict[tuple[str, str], Mapping] = {}
    for source in (item, operation):
        entries = source.get("parameters")
        if entries is None:
            continue
        if not isinstance(entries, list):
            raise ValueError(f"{label}: 'parameters' must be an array")
        for entry in entries:
            parameter = _node(document, entry, f"{label} parameter")
            if parameter is None:
                raise ValueError(f"{label}: parameter must be an object")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = parameter
    return result


def _check_operation(w: _Walk, method: str, base_item: Mapping, cand_item: Mapping, base_op: Mapping, cand_op: Mapping) -> None:
    w.method = method
    _check_parameters(w, base_item, base_op, cand_item, cand_op)

    bb = _node(w.base, base_op.get("requestBody"), "base requestBody")
    cb = _node(w.candidate, cand_op.get("requestBody"), "candidate requestBody")
    if bb is None and cb is not None:
        required = cb.get("required") is True
        w.add(
            "request_body_added", required, "body",
            f"{'required' if required else 'optional'} request body was added",
        )
    elif bb is not None and cb is None:
        w.add("request_body_removed", False, "body", "request body was removed")
    elif bb is not None and cb is not None:
        was, now = bb.get("required") is True, cb.get("required") is True
        if was != now:
            if now:
                w.add("request_body_required", True, "body", "request body became required")
            else:
                w.add("request_body_optional", False, "body", "request body became optional")
        _check_content(w, "request", bb, cb)

    bresp = _children(w.base, base_op.get("responses"), "base responses")
    cresp = _children(w.candidate, cand_op.get("responses"), "candidate responses")
    for status in sorted(set(bresp) | set(cresp)):
        w.status = status
        if status not in cresp:
            w.add("response_status_removed", True, "body", f"response {status} was removed")
        elif status not in bresp:
            w.add("response_status_added", False, "body", f"response {status} was added")
        else:
            _check_content(w, "response", bresp[status], cresp[status])
    w.status = None
    w.method = None


def _paths(document: Mapping, label: str) -> dict[str, Mapping]:
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    result: dict[str, Mapping] = {}
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
        result[str(path)] = item
    return result


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str, str]:
    return (
        change.path,
        change.method or "",
        change.status or "",
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a JSON object (mapping).
        candidate: The new document, as a JSON object (mapping).

    Returns:
        A :class:`DiffReport` whose changes are sorted deterministically and
        whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths``, a path item, an operation, a parameter,
            a schema or a ``$ref`` is malformed or cannot be resolved.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a JSON object, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a JSON object, got {type(candidate).__name__}")

    base_paths = _paths(base, "base")
    cand_paths = _paths(candidate, "candidate")
    w = _Walk(base=base, candidate=candidate)

    for path in sorted(set(base_paths) | set(cand_paths)):
        w.path = path
        if path not in cand_paths:
            w.add("path_removed", True, "path", f"path {path} was removed")
            continue
        if path not in base_paths:
            w.add("path_added", False, "path", f"path {path} was added")
            continue
        base_item, cand_item = base_paths[path], cand_paths[path]
        for method in HTTP_METHODS:
            w.method = method
            in_base, in_cand = method in base_item, method in cand_item
            if in_base and not in_cand:
                w.add("operation_removed", True, "operation", f"operation {method.upper()} {path} was removed")
            elif in_cand and not in_base:
                w.add("operation_added", False, "operation", f"operation {method.upper()} {path} was added")
            elif in_base and in_cand:
                base_op, cand_op = base_item[method], cand_item[method]
                if not isinstance(base_op, Mapping) or not isinstance(cand_op, Mapping):
                    raise ValueError(f"{path}: operation {method} must be an object")
                _check_operation(w, method, base_item, cand_item, base_op, cand_op)
        w.method = None

    return DiffReport(tuple(sorted(w.changes, key=_sort_key)))
