"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document (plain dicts, as produced by ``json.load`` or
``yaml.safe_load``) and compares:

- paths and HTTP operations (``get``, ``put``, ``post``, ...);
- parameters (identity is ``(in, name)``; path-level parameters are merged
  into each operation, operation-level ones win);
- request bodies and response status codes, per media type;
- schemas: ``type``, ``enum``, object ``properties`` (recursively), ``required``
  and array ``items`` (recursively).  Local ``#/...`` ``$ref`` pointers are
  resolved against the document they came from; recursive references are
  compared once per pair.

Every difference becomes a :class:`ChangeRecord`.  Breaking kinds are listed
in :data:`BREAKING_KINDS`; everything else in :data:`NON_BREAKING_KINDS`.
Notable rules:

- removed paths, operations, parameters, status codes, media types, response
  properties and type or enum-value changes are breaking;
- a new required parameter, request body or request field is breaking, a new
  optional one is not;
- an optional-to-required flip on a parameter or request field is breaking;
- adding an enum constraint to a parameter or field that had none is breaking,
  as is removing enum values (for requests and responses alike); adding enum
  values is not;
- additions of paths, operations, status codes, media types, response
  properties and optional fields are non-breaking.

Records are returned sorted by ``(path, method, target, kind, detail)``, so
the output depends only on the document contents, not on key order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "ChangeRecord",
    "OpenApiDiff",
    "compare_openapi",
]

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_removed",
        "parameter_added_required",
        "parameter_became_required",
        "type_changed",
        "enum_added",
        "enum_narrowed",
        "request_field_added_required",
        "request_field_became_required",
        "request_body_added_required",
        "request_body_became_required",
        "response_removed",
        "response_property_removed",
        "response_property_became_optional",
        "media_type_removed",
    }
)

NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "parameter_added",
        "parameter_became_optional",
        "enum_widened",
        "enum_removed",
        "request_field_added",
        "request_field_removed",
        "request_field_became_optional",
        "request_body_added",
        "request_body_removed",
        "request_body_became_optional",
        "response_added",
        "response_property_added",
        "response_property_became_required",
        "media_type_added",
    }
)

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is empty for path-level changes.  ``target`` names the
    parameter, body, response or nested schema field concerned, e.g.
    ``query:limit``, ``body:user.name``, ``response:200:application/json.items[].id``;
    it is empty when the change concerns the whole path or operation.
    """

    kind: str
    path: str
    method: str
    target: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.kind in BREAKING_KINDS

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method, self.target, self.kind, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    """Result of :func:`compare_openapi`: sorted changes and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.breaking for c in self.changes)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare two OpenAPI documents and return the sorted change records."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    out: list[ChangeRecord] = []
    base_paths = _as_dict(base.get("paths"))
    cand_paths = _as_dict(candidate.get("paths"))
    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            _add(out, "path_removed", path, "", "", "path removed")
        elif path not in base_paths:
            _add(out, "path_added", path, "", "", "path added")
        else:
            _compare_path(out, path, base_paths[path], cand_paths[path], base, candidate)
    ordered = sorted(out, key=ChangeRecord.sort_key)
    return OpenApiDiff(changes=tuple(ordered))


# ---------------------------------------------------------------------------
# paths, operations, parameters
# ---------------------------------------------------------------------------


def _compare_path(
    out: list[ChangeRecord],
    path: str,
    bitem: Any,
    citem: Any,
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
) -> None:
    bitem = _as_dict(bitem)
    citem = _as_dict(citem)
    bops = [m for m in HTTP_METHODS if m in bitem]
    cops = [m for m in HTTP_METHODS if m in citem]
    for method in sorted(set(bops) | set(cops)):
        if method not in cops:
            _add(out, "operation_removed", path, method, "", "operation removed")
        elif method not in bops:
            _add(out, "operation_added", path, method, "", "operation added")
        else:
            _compare_operation(
                out, path, method, bitem, citem, _as_dict(bitem[method]),
                _as_dict(citem[method]), bdoc, cdoc,
            )


def _compare_operation(
    out: list[ChangeRecord],
    path: str,
    method: str,
    bitem: Mapping[str, Any],
    citem: Mapping[str, Any],
    bop: Mapping[str, Any],
    cop: Mapping[str, Any],
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
) -> None:
    bparams = _parameters(bitem, bop, bdoc)
    cparams = _parameters(citem, cop, cdoc)
    for key in sorted(set(bparams) | set(cparams)):
        loc, name = key
        target = f"{loc}:{name}"
        if key not in cparams:
            _add(out, "parameter_removed", path, method, target, f"{loc} parameter {name!r} removed")
            continue
        if key not in bparams:
            if cparams[key][0]:
                _add(out, "parameter_added_required", path, method, target,
                     f"new required {loc} parameter {name!r}")
            else:
                _add(out, "parameter_added", path, method, target,
                     f"new optional {loc} parameter {name!r}")
            continue
        b_req, bschema = bparams[key]
        c_req, cschema = cparams[key]
        if b_req != c_req:
            if c_req:
                _add(out, "parameter_became_required", path, method, target,
                     f"{loc} parameter {name!r} is now required")
            else:
                _add(out, "parameter_became_optional", path, method, target,
                     f"{loc} parameter {name!r} is now optional")
        _compare_schema(out, path, method, target, _REQUEST, bschema, cschema,
                        bdoc, cdoc, ())

    _compare_request_body(out, path, method, bop, cop, bdoc, cdoc)
    _compare_responses(out, path, method, bop, cop, bdoc, cdoc)


def _parameters(
    item: Mapping[str, Any], op: Mapping[str, Any], doc: Mapping[str, Any]
) -> dict[tuple[str, str], tuple[bool, Any]]:
    """Map ``(in, name)`` to ``(required, schema)``; operation params win."""
    merged: dict[tuple[str, str], tuple[bool, Any]] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            param = _resolve(raw, doc)
            name = param.get("name")
            loc = param.get("in")
            if not isinstance(name, str) or not isinstance(loc, str):
                continue
            # Path parameters are always required by the OpenAPI spec.
            required = bool(param.get("required", False)) or loc == "path"
            merged[(loc, name)] = (required, param.get("schema"))
    return merged


# ---------------------------------------------------------------------------
# request bodies and responses
# ---------------------------------------------------------------------------


def _compare_request_body(
    out: list[ChangeRecord],
    path: str,
    method: str,
    bop: Mapping[str, Any],
    cop: Mapping[str, Any],
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
) -> None:
    bbody = _resolve(bop.get("requestBody"), bdoc) if "requestBody" in bop else None
    cbody = _resolve(cop.get("requestBody"), cdoc) if "requestBody" in cop else None
    if bbody is None and cbody is None:
        return
    if bbody is None:
        if cbody.get("required"):
            _add(out, "request_body_added_required", path, method, "body", "new required request body")
        else:
            _add(out, "request_body_added", path, method, "body", "new optional request body")
        return
    if cbody is None:
        _add(out, "request_body_removed", path, method, "body", "request body removed")
        return
    b_req = bool(bbody.get("required", False))
    c_req = bool(cbody.get("required", False))
    if c_req and not b_req:
        _add(out, "request_body_became_required", path, method, "body", "request body is now required")
    elif b_req and not c_req:
        _add(out, "request_body_became_optional", path, method, "body", "request body is now optional")
    _compare_content(out, path, method, "body", _REQUEST,
                     bbody.get("content"), cbody.get("content"), bdoc, cdoc)


def _compare_responses(
    out: list[ChangeRecord],
    path: str,
    method: str,
    bop: Mapping[str, Any],
    cop: Mapping[str, Any],
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
) -> None:
    bresp = {str(k): v for k, v in _as_dict(bop.get("responses")).items()}
    cresp = {str(k): v for k, v in _as_dict(cop.get("responses")).items()}
    for code in sorted(set(bresp) | set(cresp)):
        if code not in cresp:
            _add(out, "response_removed", path, method, f"response:{code}",
                 f"status {code} removed")
        elif code not in bresp:
            _add(out, "response_added", path, method, f"response:{code}",
                 f"status {code} added")
        else:
            br = _resolve(bresp[code], bdoc)
            cr = _resolve(cresp[code], cdoc)
            _compare_content(out, path, method, f"response:{code}", _RESPONSE,
                             br.get("content"), cr.get("content"), bdoc, cdoc)


def _compare_content(
    out: list[ChangeRecord],
    path: str,
    method: str,
    root: str,
    direction: str,
    bcontent: Any,
    ccontent: Any,
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
) -> None:
    bmedia = _as_dict(bcontent)
    cmedia = _as_dict(ccontent)
    for media in sorted(set(bmedia) | set(cmedia)):
        target = f"{root}:{media}"
        if media not in cmedia:
            _add(out, "media_type_removed", path, method, target, f"media type {media} removed")
        elif media not in bmedia:
            _add(out, "media_type_added", path, method, target, f"media type {media} added")
        else:
            _compare_schema(out, path, method, target, direction,
                            _as_dict(bmedia[media]).get("schema"),
                            _as_dict(cmedia[media]).get("schema"),
                            bdoc, cdoc, ())


# ---------------------------------------------------------------------------
# schemas
# ---------------------------------------------------------------------------


def _compare_schema(
    out: list[ChangeRecord],
    path: str,
    method: str,
    target: str,
    direction: str,
    bschema: Any,
    cschema: Any,
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
    stack: tuple[tuple[Any, Any], ...],
) -> None:
    bs = _resolve(bschema, bdoc)
    cs = _resolve(cschema, cdoc)
    # Recursive references: compare each (base, candidate) pair only once.
    if any(bs is b and cs is c for b, c in stack):
        return
    stack = stack + ((bs, cs),)

    bt = bs.get("type")
    ct = cs.get("type")
    if bt is not None and ct is not None and bt != ct:
        _add(out, "type_changed", path, method, target, f"type {bt!r} -> {ct!r}")

    _compare_enum(out, path, method, target, bs, cs)

    bprops = _as_dict(bs.get("properties"))
    cprops = _as_dict(cs.get("properties"))
    breq = _names(bs.get("required"))
    creq = _names(cs.get("required"))
    for name in sorted(set(bprops) | set(cprops)):
        child = _join(target, name)
        if name not in cprops:
            if direction == _REQUEST:
                _add(out, "request_field_removed", path, method, child, f"request field {name!r} removed")
            else:
                _add(out, "response_property_removed", path, method, child,
                     f"response property {name!r} removed")
            continue
        if name not in bprops:
            if direction == _REQUEST:
                if name in creq:
                    _add(out, "request_field_added_required", path, method, child,
                         f"new required request field {name!r}")
                else:
                    _add(out, "request_field_added", path, method, child,
                         f"new optional request field {name!r}")
            else:
                _add(out, "response_property_added", path, method, child,
                     f"new response property {name!r}")
            continue
        b_req = name in breq
        c_req = name in creq
        if b_req != c_req:
            _compare_required_flip(out, path, method, child, direction, name, c_req)
        _compare_schema(out, path, method, child, direction, bprops[name], cprops[name],
                        bdoc, cdoc, stack)

    if "items" in bs and "items" in cs:
        _compare_schema(out, path, method, f"{target}[]", direction, bs["items"], cs["items"],
                        bdoc, cdoc, stack)


def _compare_required_flip(
    out: list[ChangeRecord],
    path: str,
    method: str,
    target: str,
    direction: str,
    name: str,
    now_required: bool,
) -> None:
    if direction == _REQUEST:
        if now_required:
            _add(out, "request_field_became_required", path, method, target,
                 f"request field {name!r} is now required")
        else:
            _add(out, "request_field_became_optional", path, method, target,
                 f"request field {name!r} is now optional")
    else:
        if now_required:
            _add(out, "response_property_became_required", path, method, target,
                 f"response property {name!r} is now always present")
        else:
            _add(out, "response_property_became_optional", path, method, target,
                 f"response property {name!r} may be absent")


def _compare_enum(
    out: list[ChangeRecord],
    path: str,
    method: str,
    target: str,
    bs: Mapping[str, Any],
    cs: Mapping[str, Any],
) -> None:
    benum = bs.get("enum")
    cenum = cs.get("enum")
    if benum is None and cenum is None:
        return
    if benum is None:
        _add(out, "enum_added", path, method, target, "enum constraint added")
        return
    if cenum is None:
        _add(out, "enum_removed", path, method, target, "enum constraint removed")
        return
    bkeys = {_canon(v): v for v in benum}
    ckeys = {_canon(v): v for v in cenum}
    removed = sorted(_canon(bkeys[k]) for k in bkeys if k not in ckeys)
    added = sorted(_canon(ckeys[k]) for k in ckeys if k not in bkeys)
    if removed:
        _add(out, "enum_narrowed", path, method, target,
             "enum values removed: " + ", ".join(removed))
    if added:
        _add(out, "enum_widened", path, method, target,
             "enum values added: " + ", ".join(added))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _add(out: list[ChangeRecord], kind: str, path: str, method: str, target: str, detail: str) -> None:
    out.append(ChangeRecord(kind=kind, path=path, method=method, target=target, detail=detail))


def _as_dict(value: Any) -> dict[Any, Any]:
    return value if isinstance(value, dict) else {}


def _names(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {v for v in value if isinstance(v, str)}


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _resolve(obj: Any, doc: Mapping[str, Any]) -> dict[str, Any]:
    """Follow local ``#/...`` references; unresolvable input yields ``{}``."""
    seen: set[str] = set()
    current = obj
    while isinstance(current, dict) and isinstance(current.get("$ref"), str):
        ref = current["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or part not in node:
                return {}
            node = node[part]
        current = node
    return current if isinstance(current, dict) else {}

