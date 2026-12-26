"""Compare two OpenAPI 3.x documents and classify breaking changes.

:func:`diff_openapi` returns an :class:`OpenApiDiff` with deterministic,
sorted :class:`Change` records and a ``has_breaking_changes`` verdict.
Local ``$ref`` pointers (``#/...``) are resolved; cycles are cut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    kind: str
    breaking: bool
    path: str
    method: str = ""
    location: str = ""
    detail: str = ""

    def _key(self) -> tuple:
        return (self.path, self.method, self.kind, self.location, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple
    has_breaking_changes: bool


def _resolve(doc: dict, node: Any, seen: tuple = ()) -> Any:
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen += (ref,)
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, dict) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, dict) else {}


def _params(doc: dict, path_item: dict, op: dict) -> dict:
    out: dict = {}
    for source in (path_item.get("parameters"), op.get("parameters")):
        for raw in source if isinstance(source, list) else []:
            p = _resolve(doc, raw)
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
    return out


def _is_required(p: dict) -> bool:
    return p.get("in") == "path" or p.get("required") is True


def _schema_diff(bd, cd, b, c, where, request, add, depth=0):
    """Recursively diff schemas ``b`` and ``c`` (already unresolved)."""
    if depth > 20:
        return
    b = _resolve(bd, b)
    c = _resolve(cd, c)
    bp = _resolve_props(bd, b)
    cp = _resolve_props(cd, c)
    breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
    creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
    for name in sorted(set(bp) | set(cp)):
        loc = f"{where}.{name}"
        if name in bp and name not in cp:
            if request:
                add("request_property_removed", False, loc)
            else:
                add("response_property_removed", True, loc)
            continue
        if name not in bp:
            if request:
                if name in creq:
                    add("request_required_field_added", True, loc)
                else:
                    add("request_optional_field_added", False, loc)
            else:
                add("response_property_added", False, loc)
            continue
        if request and name in creq and name not in breq:
            add("request_field_became_required", True, loc)
        _schema_diff(bd, cd, bp[name], cp[name], loc, request, add, depth + 1)
    if request:
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            gone = [v for v in be if v not in ce]
            if gone:
                add("enum_narrowed", True, where,
                    "removed " + ", ".join(sorted(repr(v) for v in gone)))
            if [v for v in ce if v not in be]:
                add("enum_widened", False, where)
        elif ce is not None and isinstance(ce, list) and be is None:
            add("enum_narrowed", True, where, "enum added")
    if "items" in b and "items" in c:
        _schema_diff(bd, cd, b["items"], c["items"], where + "[]", request, add, depth + 1)


def _resolve_props(doc: dict, schema: dict) -> dict:
    props: dict = {}
    for sub in schema.get("allOf") or []:
        props.update(_resolve_props(doc, _resolve(doc, sub)))
    own = schema.get("properties")
    if isinstance(own, dict):
        props.update(own)
    return props


def _media_schemas(doc: dict, container: dict) -> dict:
    out = {}
    content = container.get("content")
    if isinstance(content, dict):
        for mt, body in content.items():
            body = _resolve(doc, body)
            if "schema" in body:
                out[str(mt)] = body["schema"]
    return out


def diff_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be dicts")
    changes: list = []
    bpaths = base.get("paths") if isinstance(base.get("paths"), dict) else {}
    cpaths = candidate.get("paths") if isinstance(candidate.get("paths"), dict) else {}

    for path in set(bpaths) | set(cpaths):
        if path not in cpaths:
            changes.append(Change("endpoint_removed", True, path))
            continue
        if path not in bpaths:
            changes.append(Change("endpoint_added", False, path))
            continue
        bi = _resolve(base, bpaths[path])
        ci = _resolve(candidate, cpaths[path])
        for m in HTTP_METHODS:
            if m in bi and m not in ci:
                changes.append(Change("method_removed", True, path, m))
                continue
            if m in ci and m not in bi:
                changes.append(Change("method_added", False, path, m))
                continue
            if m not in bi:
                continue
            bo = _resolve(base, bi[m])
            co = _resolve(candidate, ci[m])

            def add(kind, breaking, loc="", detail="", _p=path, _m=m):
                changes.append(Change(kind, breaking, _p, _m, loc, detail))

            bpar = _params(base, bi, bo)
            cpar = _params(candidate, ci, co)
            for key in sorted(cpar):
                label = f"{key[0]}:{key[1]}"
                if key not in bpar:
                    if _is_required(cpar[key]):
                        add("required_parameter_added", True, label)
                    else:
                        add("optional_parameter_added", False, label)
                elif _is_required(cpar[key]) and not _is_required(bpar[key]):
                    add("parameter_became_required", True, label)
                if key in bpar and "schema" in bpar[key] and "schema" in cpar[key]:
                    _schema_diff(base, candidate, bpar[key]["schema"],
                                 cpar[key]["schema"], f"param {label}", True, add)
            for key in sorted(bpar):
                if key not in cpar:
                    add("parameter_removed", False, f"{key[0]}:{key[1]}")

            brb = _resolve(base, bo.get("requestBody"))
            crb = _resolve(candidate, co.get("requestBody"))
            if crb.get("required") is True and brb.get("required") is not True:
                add("request_body_required", True, "requestBody")
            bs, cs = _media_schemas(base, brb), _media_schemas(candidate, crb)
            for mt in sorted(set(bs) & set(cs)):
                _schema_diff(base, candidate, bs[mt], cs[mt],
                             f"requestBody[{mt}]", True, add)

            bres = bo.get("responses") if isinstance(bo.get("responses"), dict) else {}
            cres = co.get("responses") if isinstance(co.get("responses"), dict) else {}
            for code in sorted(set(bres) | set(cres), key=str):
                code_s = str(code)
                if code not in cres:
                    add("response_status_removed", True, code_s)
                elif code not in bres:
                    add("response_status_added", False, code_s)
                else:
                    br = _resolve(base, bres[code])
                    cr = _resolve(candidate, cres[code])
                    bms, cms = _media_schemas(base, br), _media_schemas(candidate, cr)
                    for mt in sorted(set(bms) & set(cms)):
                        _schema_diff(base, candidate, bms[mt], cms[mt],
                                     f"response {code_s}[{mt}]", False, add)

    changes.sort(key=lambda c: c._key())
    return OpenApiDiff(tuple(changes), any(c.breaking for c in changes))
