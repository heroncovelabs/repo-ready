"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

:func:`diff_openapi` returns an :class:`OpenApiDiff` with sorted
:class:`Change` records and a ``has_breaking_changes`` verdict.  Local
``$ref`` pointers are resolved; cycles are cut safely.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {m: i for i, m in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One change. ``location`` is a human-readable pointer inside the operation."""

    path: str
    method: str | None
    kind: str
    location: str
    breaking: bool
    detail: str = ""


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _load(doc: Any) -> Mapping:
    if isinstance(doc, str):
        doc = json.loads(doc)
    if not isinstance(doc, Mapping):
        raise TypeError("OpenAPI document must be a mapping")
    return doc


def _resolve(root: Mapping, node: Any, seen: tuple = ()) -> Any:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return {}
        seen += (ref,)
        cur: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, Mapping) else {}


def _schema_diff(b_root, c_root, b, c, where, emit, in_response, stack=()):
    b = _resolve(b_root, b)
    c = _resolve(c_root, c)
    key = (id(b), id(c))
    if key in stack:
        return
    stack += (key,)
    be, ce = b.get("enum"), c.get("enum")
    if isinstance(be, list) and isinstance(ce, list):
        removed = [v for v in be if v not in ce]
        added = [v for v in ce if v not in be]
        if removed:
            emit("enum_narrowed", where, True, "removed values: " + json.dumps(removed))
        if added:
            emit("enum_widened", where, False, "added values: " + json.dumps(added))
    elif isinstance(ce, list) and not isinstance(be, list):
        emit("enum_narrowed", where, True, "enum constraint added")
    bp = b.get("properties") if isinstance(b.get("properties"), Mapping) else {}
    cp = c.get("properties") if isinstance(c.get("properties"), Mapping) else {}
    br = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
    cr = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
    for name in sorted(set(bp) | set(cp), key=str):
        loc = f"{where}.{name}"
        if name in bp and name not in cp:
            if in_response:
                emit("response_property_removed", loc, True, "")
            else:
                emit("request_property_removed", loc, False, "")
        elif name not in bp:
            if not in_response and name in cr:
                emit("required_field_added", loc, True, "new required field")
            else:
                emit("property_added", loc, False, "")
        else:
            if not in_response and name in cr and name not in br:
                emit("required_field_added", loc, True, "field became required")
            _schema_diff(b_root, c_root, bp[name], cp[name], loc, emit, in_response, stack)
    if "items" in b and "items" in c:
        _schema_diff(b_root, c_root, b["items"], c["items"], where + "[]", emit, in_response, stack)


def _params(root: Mapping, path_item: Mapping, op: Mapping) -> dict:
    out: dict = {}
    for src in (path_item.get("parameters"), op.get("parameters")):
        if not isinstance(src, list):
            continue
        for p in src:
            p = _resolve(root, p)
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
    return out


def _required(p: Mapping) -> bool:
    return p.get("in") == "path" or p.get("required") is True


def _bodies(root: Mapping, op: Mapping, response: bool, code=None) -> dict:
    holder = op
    if response:
        holder = _resolve(root, (op.get("responses") or {}).get(code))
    elif "requestBody" in op:
        holder = _resolve(root, op["requestBody"])
    content = holder.get("content")
    if not isinstance(content, Mapping):
        return {}
    return {str(k): (v.get("schema") if isinstance(v, Mapping) else None) for k, v in content.items()}


def _compare_op(b_root, c_root, bop, cop, path, method, out):
    def emit(kind, loc, breaking, detail=""):
        out.append(Change(path, method, kind, loc, breaking, detail))

    bpar, cpar = _params(b_root, b_root["paths"][path], bop), _params(c_root, c_root["paths"][path], cop)
    for k in sorted(set(bpar) | set(cpar)):
        loc = f"parameter:{k[0]}:{k[1]}"
        if k not in cpar:
            emit("parameter_removed", loc, False)
        elif k not in bpar:
            emit("required_parameter_added" if _required(cpar[k]) else "optional_parameter_added",
                 loc, _required(cpar[k]))
        elif _required(cpar[k]) and not _required(bpar[k]):
            emit("required_parameter_added", loc, True, "parameter became required")
        if k in bpar and k in cpar:
            bs, cs = bpar[k].get("schema"), cpar[k].get("schema")
            if bs is not None and cs is not None:
                _schema_diff(b_root, c_root, bs, cs, loc, emit, False)

    bb, cb = _bodies(b_root, bop, False), _bodies(c_root, cop, False)
    for mt in sorted(set(bb) | set(cb)):
        loc = f"request:{mt}"
        if mt in bb and mt not in cb:
            emit("request_media_type_removed", loc, True)
        elif mt not in bb:
            emit("request_media_type_added", loc, False)
        else:
            _schema_diff(b_root, c_root, bb[mt] or {}, cb[mt] or {}, loc, emit, False)
    bold = _resolve(b_root, bop.get("requestBody"))
    cnew = _resolve(c_root, cop.get("requestBody"))
    if cnew.get("required") is True and bold.get("required") is not True:
        emit("required_request_body_added", "request", True)

    br = bop.get("responses") if isinstance(bop.get("responses"), Mapping) else {}
    cr = cop.get("responses") if isinstance(cop.get("responses"), Mapping) else {}
    for code in sorted(set(map(str, br)) | set(map(str, cr))):
        loc = f"response:{code}"
        if code not in {str(x) for x in cr}:
            emit("response_removed", loc, True)
            continue
        if code not in {str(x) for x in br}:
            emit("response_added", loc, False)
            continue
        bk = next(x for x in br if str(x) == code)
        ck = next(x for x in cr if str(x) == code)
        bm = _bodies(b_root, {"responses": {code: br[bk]}}, True, code)
        cm = _bodies(c_root, {"responses": {code: cr[ck]}}, True, code)
        for mt in sorted(set(bm) | set(cm)):
            mloc = f"{loc}:{mt}"
            if mt in bm and mt not in cm:
                emit("response_media_type_removed", mloc, True)
            elif mt in bm:
                _schema_diff(b_root, c_root, bm[mt] or {}, cm[mt] or {}, mloc, emit, True)


def diff_openapi(base: Any, candidate: Any) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` (mappings or JSON text)."""
    b_root, c_root = _load(base), _load(candidate)
    bpaths = b_root.get("paths") if isinstance(b_root.get("paths"), Mapping) else {}
    cpaths = c_root.get("paths") if isinstance(c_root.get("paths"), Mapping) else {}
    b_root = {**b_root, "paths": bpaths}
    c_root = {**c_root, "paths": cpaths}
    out: list[Change] = []
    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            out.append(Change(path, None, "path_removed", "", True))
            continue
        if path not in bpaths:
            out.append(Change(path, None, "path_added", "", False))
            continue
        bi, ci = _resolve(b_root, bpaths[path]), _resolve(c_root, cpaths[path])
        for m in HTTP_METHODS:
            bo, co = bi.get(m), ci.get(m)
            if isinstance(bo, Mapping) and not isinstance(co, Mapping):
                out.append(Change(path, m, "operation_removed", "", True))
            elif isinstance(co, Mapping) and not isinstance(bo, Mapping):
                out.append(Change(path, m, "operation_added", "", False))
            elif isinstance(bo, Mapping) and isinstance(co, Mapping):
                _compare_op(b_root, c_root, bo, co, path, m, out)
    out.sort(key=lambda c: (c.path, _METHOD_ORDER.get(c.method, -1), c.location, c.kind, c.detail))
    return OpenApiDiff(tuple(out), any(c.breaking for c in out))
