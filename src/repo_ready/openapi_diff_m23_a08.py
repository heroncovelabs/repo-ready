"""Compare two OpenAPI 3.x documents and classify breaking changes.

:func:`diff_openapi` compares paths, HTTP methods, parameters, request body
schemas and response status codes/schemas.  Local ``$ref`` pointers are
resolved.  Changes are returned sorted, with a ``has_breaking_changes`` verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Change", "DiffResult", "HTTP_METHODS", "diff_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_MAX_DEPTH = 32


@dataclass(frozen=True)
class Change:
    path: str
    method: str  # lower-case method, "" for path-level changes
    kind: str
    breaking: bool
    location: str  # parameter / field / status code locator, "" if n/a
    detail: str = ""

    def sort_key(self) -> tuple:
        order = HTTP_METHODS.index(self.method) if self.method in HTTP_METHODS else -1
        return (self.path, order, self.method, self.location, self.kind, self.detail)


@dataclass(frozen=True)
class DiffResult:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _resolve(doc: dict, node: Any, seen: tuple = ()) -> Any:
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen + (ref,)
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, dict) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, dict) else {}


def _params(doc: dict, item: dict, op: dict) -> dict:
    out: dict = {}
    for source in (item.get("parameters"), op.get("parameters")):
        for raw in source if isinstance(source, list) else []:
            p = _resolve(doc, raw)
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = (
                    bool(p.get("required")) or p["in"] == "path"
                )
    return out


def _schema_diff(bdoc, cdoc, b, c, loc, side, emit, depth=0) -> None:
    """side is 'request' or 'response'."""
    if depth > _MAX_DEPTH:
        return
    b = _resolve(bdoc, b)
    c = _resolve(cdoc, c)
    be, ce = b.get("enum"), c.get("enum")
    if isinstance(be, list) and isinstance(ce, list):
        removed = [v for v in be if v not in ce]
        added = [v for v in ce if v not in be]
        if removed:
            emit(f"{side}_enum_narrowed", True, loc, "removed " + ", ".join(map(repr, removed)))
        if added:
            emit(f"{side}_enum_widened", False, loc, "added " + ", ".join(map(repr, added)))
    bp = b.get("properties") if isinstance(b.get("properties"), dict) else {}
    cp = c.get("properties") if isinstance(c.get("properties"), dict) else {}
    breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
    creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
    for name in sorted(set(bp) | set(cp)):
        sub = f"{loc}.{name}" if loc else name
        if name not in cp:
            if side == "response":
                emit("response_property_removed", True, sub, "")
            else:
                emit("request_field_removed", False, sub, "")
        elif name not in bp:
            if side == "request" and name in creq:
                emit("request_field_required_added", True, sub, "")
            else:
                emit(f"{side}_field_added_optional" if side == "request"
                     else "response_property_added", False, sub, "")
        else:
            if side == "request" and name in creq and name not in breq:
                emit("request_field_became_required", True, sub, "")
            _schema_diff(bdoc, cdoc, bp[name], cp[name], sub, side, emit, depth + 1)
    if "items" in b and "items" in c:
        _schema_diff(bdoc, cdoc, b["items"], c["items"], loc + "[]", side, emit, depth + 1)


def _body_schemas(doc: dict, container: dict, body_key: str | None = None) -> dict:
    """Map media type -> schema for a requestBody or response object."""
    obj = _resolve(doc, container)
    content = obj.get("content")
    if not isinstance(content, dict):
        return {}
    return {
        str(mt): v.get("schema", {})
        for mt, v in content.items()
        if isinstance(v, dict)
    }


def _compare_bodies(bdoc, cdoc, bobj, cobj, loc, side, emit) -> None:
    bs = _body_schemas(bdoc, bobj)
    cs = _body_schemas(cdoc, cobj)
    for mt in sorted(set(bs) & set(cs)):
        _schema_diff(bdoc, cdoc, bs[mt], cs[mt], f"{loc}[{mt}]", side, emit)


def diff_openapi(base: dict, candidate: dict) -> DiffResult:
    """Compare ``base`` with ``candidate`` and return sorted changes."""
    for name, doc in (("base", base), ("candidate", candidate)):
        if not isinstance(doc, dict):
            raise TypeError(f"{name} must be a dict")
    changes: list[Change] = []
    bpaths = base.get("paths") if isinstance(base.get("paths"), dict) else {}
    cpaths = candidate.get("paths") if isinstance(candidate.get("paths"), dict) else {}

    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            changes.append(Change(path, "", "path_removed", True, ""))
            continue
        if path not in bpaths:
            changes.append(Change(path, "", "path_added", False, ""))
            continue
        bitem = _resolve(base, bpaths[path])
        citem = _resolve(candidate, cpaths[path])
        for method in HTTP_METHODS:
            bop = bitem.get(method)
            cop = citem.get(method)
            bop = bop if isinstance(bop, dict) else None
            cop = cop if isinstance(cop, dict) else None

            def emit(kind, breaking, loc, detail="", _p=path, _m=method):
                changes.append(Change(_p, _m, kind, breaking, loc, detail))

            if bop is None and cop is None:
                continue
            if cop is None:
                emit("operation_removed", True, "")
                continue
            if bop is None:
                emit("operation_added", False, "")
                continue
            bp = _params(base, bitem, bop)
            cp = _params(candidate, citem, cop)
            for key in sorted(set(bp) | set(cp)):
                loc = f"{key[0]}:{key[1]}"
                if key not in cp:
                    emit("parameter_removed", False, loc)
                elif key not in bp:
                    if cp[key]:
                        emit("required_parameter_added", True, loc)
                    else:
                        emit("optional_parameter_added", False, loc)
                elif cp[key] and not bp[key]:
                    emit("parameter_became_required", True, loc)
            _compare_bodies(base, candidate, bop.get("requestBody", {}),
                            cop.get("requestBody", {}), "requestBody", "request", emit)
            brs = bop.get("responses") if isinstance(bop.get("responses"), dict) else {}
            crs = cop.get("responses") if isinstance(cop.get("responses"), dict) else {}
            for code in sorted(set(brs) | set(crs), key=str):
                code_s = str(code)
                if code not in crs:
                    emit("response_status_removed", True, code_s)
                elif code not in brs:
                    emit("response_status_added", False, code_s)
                else:
                    _compare_bodies(base, candidate, brs[code], crs[code],
                                    f"response {code_s}", "response", emit)
    changes.sort(key=Change.sort_key)
    return DiffResult(tuple(changes), any(c.breaking for c in changes))
