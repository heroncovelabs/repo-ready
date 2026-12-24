"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

:func:`diff_openapi` compares paths, HTTP methods, parameters, request body
schemas and response status codes/schemas.  It returns an
:class:`OpenApiDiff` with deterministically sorted :class:`Change` records and
a ``has_breaking_changes`` verdict.  Local ``$ref`` pointers are resolved.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["Change", "HTTP_METHODS", "OpenApiDiff", "diff_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One change; ``location`` is a readable pointer inside the operation."""

    path: str
    method: str
    kind: str
    location: str
    breaking: bool
    detail: str = ""


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _load(doc: object) -> Mapping:
    if isinstance(doc, str):
        doc = json.loads(doc)
    if not isinstance(doc, Mapping):
        raise TypeError("OpenAPI document must be a mapping or JSON text")
    return doc


def _resolve(root: Mapping, node: object, seen: tuple = ()) -> object:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen += (ref,)
        cur: object = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node


def _map(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _params(root: Mapping, path_item: Mapping, op: Mapping) -> dict:
    out: dict = {}
    for src in (path_item.get("parameters"), op.get("parameters")):
        for raw in src if isinstance(src, list) else []:
            p = _map(_resolve(root, raw))
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
    return out


def _is_required(p: Mapping) -> bool:
    return p.get("in") == "path" or p.get("required") is True


def _schema_diff(bs, cs, broot, croot, where, side, emit, depth=0, refs=()):
    """Emit schema changes. ``side`` is 'request' or 'response'."""
    b = _map(_resolve(broot, bs))
    c = _map(_resolve(croot, cs))
    if depth > 20:
        return
    key = (id(bs), id(cs))
    if key in refs:
        return
    refs += (key,)
    if b.get("type") != c.get("type") and "type" in b:
        emit(f"{side}_type_changed", where, True,
             f"{b.get('type')} -> {c.get('type')}")
    be, ce = b.get("enum"), c.get("enum")
    if isinstance(be, list) and isinstance(ce, list):
        removed = [v for v in be if v not in ce]
        added = [v for v in ce if v not in be]
        if removed:
            emit(f"{side}_enum_narrowed", where, True,
                 "removed " + ", ".join(sorted(json.dumps(v) for v in removed)))
        if added:
            emit(f"{side}_enum_widened", where, False,
                 "added " + ", ".join(sorted(json.dumps(v) for v in added)))
    elif isinstance(ce, list) and "enum" not in b:
        emit(f"{side}_enum_narrowed", where, True, "enum constraint added")
    bp, cp = _map(b.get("properties")), _map(c.get("properties"))
    breq = {x for x in _list(b.get("required"))}
    creq = {x for x in _list(c.get("required"))}
    for name in sorted(set(bp) | set(cp), key=str):
        loc = f"{where}.{name}"
        if name not in cp:
            emit(f"{side}_property_removed", loc, side == "response", "")
        elif name not in bp:
            if side == "request" and name in creq:
                emit("request_required_field_added", loc, True, "")
            else:
                emit(f"{side}_property_added", loc, False, "")
        else:
            if side == "request" and name in creq and name not in breq:
                emit("request_required_field_added", loc, True, "")
            elif side == "request" and name in breq and name not in creq:
                emit("request_field_made_optional", loc, False, "")
            elif side == "response" and name in breq and name not in creq:
                emit("response_property_made_optional", loc, True, "")
            _schema_diff(bp[name], cp[name], broot, croot, loc, side, emit,
                         depth + 1, refs)
    if "items" in b or "items" in c:
        _schema_diff(b.get("items", {}), c.get("items", {}), broot, croot,
                     where + "[]", side, emit, depth + 1, refs)


def _list(v: object) -> list:
    return v if isinstance(v, list) else []


def _media_schemas(root: Mapping, container: object) -> dict:
    content = _map(_resolve(root, _map(container).get("content")))
    return {str(k): _map(v).get("schema", {}) for k, v in content.items()}


def diff_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` (mappings or JSON text)."""
    broot, croot = _load(base), _load(candidate)
    changes: list[Change] = []
    bpaths, cpaths = _map(broot.get("paths")), _map(croot.get("paths"))

    for path in sorted(set(bpaths) | set(cpaths), key=str):
        def add(method, kind, loc, breaking, detail="", _p=path):
            changes.append(Change(str(_p), method, kind, loc, breaking, detail))

        if path not in cpaths:
            add("", "path_removed", "", True)
            continue
        if path not in bpaths:
            add("", "path_added", "", False)
            continue
        bitem = _map(_resolve(broot, bpaths[path]))
        citem = _map(_resolve(croot, cpaths[path]))
        for method in HTTP_METHODS:
            bop = bitem.get(method) if isinstance(bitem.get(method), Mapping) else None
            cop = citem.get(method) if isinstance(citem.get(method), Mapping) else None
            if bop is None and cop is None:
                continue
            if cop is None:
                add(method, "operation_removed", "", True)
                continue
            if bop is None:
                add(method, "operation_added", "", False)
                continue

            def emit(kind, loc, breaking, detail, _m=method):
                add(_m, kind, loc, breaking, detail)

            bpar = _params(broot, bitem, bop)
            cpar = _params(croot, citem, cop)
            for key in sorted(set(bpar) | set(cpar)):
                loc = f"parameter:{key[0]}:{key[1]}"
                if key not in cpar:
                    emit("parameter_removed", loc, False, "")
                elif key not in bpar:
                    req = _is_required(cpar[key])
                    emit("required_parameter_added" if req
                         else "optional_parameter_added", loc, req, "")
                else:
                    if _is_required(cpar[key]) and not _is_required(bpar[key]):
                        emit("required_parameter_added", loc, True,
                             "became required")
                    _schema_diff(bpar[key].get("schema", {}),
                                 cpar[key].get("schema", {}), broot, croot,
                                 loc, "request", emit)

            # request body
            brb = _map(_resolve(broot, bop.get("requestBody")))
            crb = _map(_resolve(croot, cop.get("requestBody")))
            if crb.get("required") is True and brb.get("required") is not True:
                emit("request_body_required_added", "requestBody", True, "")
            bm = _media_schemas(broot, brb)
            cm = _media_schemas(croot, crb)
            for mt in sorted(set(bm) | set(cm)):
                loc = f"requestBody:{mt}"
                if mt not in cm:
                    emit("request_media_type_removed", loc, True, "")
                elif mt not in bm:
                    emit("request_media_type_added", loc, False, "")
                else:
                    _schema_diff(bm[mt], cm[mt], broot, croot, loc,
                                 "request", emit)

            # responses
            bres = _map(bop.get("responses"))
            cres = _map(cop.get("responses"))
            for code in sorted(set(bres) | set(cres), key=str):
                loc = f"response:{code}"
                if code not in cres:
                    emit("response_removed", loc, True, "")
                elif code not in bres:
                    emit("response_added", loc, False, "")
                else:
                    br = _map(_resolve(broot, bres[code]))
                    cr = _map(_resolve(croot, cres[code]))
                    bm = _media_schemas(broot, br)
                    cm = _media_schemas(croot, cr)
                    for mt in sorted(set(bm) | set(cm)):
                        mloc = f"{loc}:{mt}"
                        if mt not in cm:
                            emit("response_media_type_removed", mloc, True, "")
                        elif mt not in bm:
                            emit("response_media_type_added", mloc, False, "")
                        else:
                            _schema_diff(bm[mt], cm[mt], broot, croot, mloc,
                                         "response", emit)

    order = {m: i for i, m in enumerate(HTTP_METHODS)}
    changes.sort(key=lambda c: (c.path, order.get(c.method, -1), c.location,
                                c.kind, c.detail))
    return OpenApiDiff(tuple(changes), any(c.breaking for c in changes))
