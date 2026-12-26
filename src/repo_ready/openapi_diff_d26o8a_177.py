"""OpenAPI 3.x subset comparator: breaking vs non-breaking API changes.

:func:`diff_openapi` compares a base and a candidate document (mappings) over
paths, HTTP methods, parameters, request body schemas and response schemas
and returns an :class:`OpenApiDiff` with sorted change records and a
``has_breaking_changes`` verdict.  Local ``$ref`` pointers are resolved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "diff_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    """One change record. ``location`` is a stable pointer-like string."""

    path: str
    method: str
    kind: str
    location: str
    severity: str
    detail: str = ""

    def sort_key(self) -> tuple[Any, ...]:
        order = HTTP_METHODS.index(self.method) if self.method in HTTP_METHODS else -1
        return (self.path, order, self.location, self.kind, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)


def _resolve(doc: Mapping[str, Any], node: Any, seen: tuple[str, ...] = ()) -> Any:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen + (ref,)
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _params(doc: Mapping[str, Any], item: Mapping[str, Any], op: Mapping[str, Any]):
    out: dict[tuple[str, str], bool] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        for raw in source if isinstance(source, list) else []:
            p = _map(_resolve(doc, raw))
            name, where = p.get("name"), p.get("in")
            if isinstance(name, str) and isinstance(where, str):
                out[(where, name)] = bool(p.get("required") is True or where == "path")
    return out


def _merged_schema(doc: Mapping[str, Any], schema: Any, depth: int = 0) -> Mapping[str, Any]:
    """Resolve $ref and flatten allOf into one mapping."""
    s = _map(_resolve(doc, schema))
    if depth > 20 or not isinstance(s.get("allOf"), list):
        return s
    merged: dict[str, Any] = {k: v for k, v in s.items() if k != "allOf"}
    props = dict(_map(merged.get("properties")))
    req = list(merged.get("required") or [])
    for part in s["allOf"]:
        m = _merged_schema(doc, part, depth + 1)
        props.update(_map(m.get("properties")))
        req.extend(m.get("required") or [])
        for k, v in m.items():
            if k not in ("properties", "required"):
                merged.setdefault(k, v)
    if props:
        merged["properties"] = props
    if req:
        merged["required"] = req
    return merged


def _diff_schema(
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
    base: Any,
    cand: Any,
    where: str,
    request: bool,
    emit,
    depth: int = 0,
) -> None:
    if depth > 20:
        return
    b = _merged_schema(bdoc, base)
    c = _merged_schema(cdoc, cand)
    if not b and not c:
        return
    bt, ct = b.get("type"), c.get("type")
    if bt is not None and ct is not None and bt != ct:
        emit("type_changed", where, BREAKING, f"{bt} -> {ct}")
        return
    benum, cenum = b.get("enum"), c.get("enum")
    if isinstance(benum, list) and isinstance(cenum, list):
        removed = sorted(repr(v) for v in benum if v not in cenum)
        added = sorted(repr(v) for v in cenum if v not in benum)
        if removed:
            emit("enum_narrowed", where, BREAKING, "removed " + ", ".join(removed))
        if added:
            emit("enum_widened", where, NON_BREAKING, "added " + ", ".join(added))
    elif isinstance(cenum, list) and not isinstance(benum, list):
        emit("enum_narrowed", where, BREAKING, "enum constraint added")
    bprops, cprops = _map(b.get("properties")), _map(c.get("properties"))
    breq = {r for r in b.get("required") or [] if isinstance(r, str)}
    creq = {r for r in c.get("required") or [] if isinstance(r, str)}
    for name in sorted(set(bprops) | set(cprops)):
        loc = f"{where}.{name}"
        if name not in cprops:
            if request:
                emit("property_removed", loc, NON_BREAKING, "request property removed")
            else:
                emit("response_property_removed", loc, BREAKING, "property removed")
        elif name not in bprops:
            if request and name in creq:
                emit("required_property_added", loc, BREAKING, "new required property")
            elif request:
                emit("optional_property_added", loc, NON_BREAKING, "new optional property")
            else:
                emit("response_property_added", loc, NON_BREAKING, "new property")
        else:
            if request and name in creq and name not in breq:
                emit("property_became_required", loc, BREAKING, "now required")
            _diff_schema(bdoc, cdoc, bprops[name], cprops[name], loc, request, emit, depth + 1)
    if "items" in b and "items" in c:
        _diff_schema(bdoc, cdoc, b["items"], c["items"], where + "[]", request, emit, depth + 1)


def _content_schemas(doc: Mapping[str, Any], holder: Any) -> dict[str, Any]:
    h = _map(_resolve(doc, holder))
    return {
        str(mt): _map(body).get("schema")
        for mt, body in sorted(_map(h.get("content")).items())
        if _map(_resolve(doc, body)).get("schema") is not None or _map(body).get("schema") is not None
    }


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare two OpenAPI documents and return sorted change records."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be mappings")
    changes: list[Change] = []
    bpaths, cpaths = _map(base.get("paths")), _map(candidate.get("paths"))

    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            changes.append(Change(path, "", "path_removed", path, BREAKING, "endpoint removed"))
            continue
        if path not in bpaths:
            changes.append(Change(path, "", "path_added", path, NON_BREAKING, "endpoint added"))
            continue
        bitem = _map(_resolve(base, bpaths[path]))
        citem = _map(_resolve(candidate, cpaths[path]))
        bops = {m for m in HTTP_METHODS if isinstance(bitem.get(m), Mapping)}
        cops = {m for m in HTTP_METHODS if isinstance(citem.get(m), Mapping)}
        for method in sorted(bops | cops):

            def emit(kind: str, loc: str, sev: str, detail: str = "", _m=method, _p=path) -> None:
                changes.append(Change(_p, _m, kind, loc, sev, detail))

            if method not in cops:
                emit("method_removed", method, BREAKING, "operation removed")
                continue
            if method not in bops:
                emit("method_added", method, NON_BREAKING, "operation added")
                continue
            bop, cop = _map(bitem[method]), _map(citem[method])

            bp, cp = _params(base, bitem, bop), _params(candidate, citem, cop)
            for key in sorted(set(bp) | set(cp)):
                loc = f"parameters.{key[0]}.{key[1]}"
                if key not in cp:
                    emit("parameter_removed", loc, NON_BREAKING, "parameter removed")
                elif key not in bp:
                    if cp[key]:
                        emit("required_parameter_added", loc, BREAKING, "new required parameter")
                    else:
                        emit("optional_parameter_added", loc, NON_BREAKING, "new optional parameter")
                elif cp[key] and not bp[key]:
                    emit("parameter_became_required", loc, BREAKING, "now required")

            brb = _map(_resolve(base, bop.get("requestBody")))
            crb = _map(_resolve(candidate, cop.get("requestBody")))
            if crb.get("required") is True and brb.get("required") is not True:
                if brb:
                    emit("request_body_became_required", "requestBody", BREAKING, "now required")
                else:
                    emit("request_body_added_required", "requestBody", BREAKING, "new required body")
            bs = _content_schemas(base, brb)
            cs = _content_schemas(candidate, crb)
            for mt in sorted(set(bs) & set(cs)):
                _diff_schema(base, candidate, bs[mt], cs[mt], f"requestBody.{mt}", True, emit)
            for mt in sorted(set(bs) - set(cs)):
                emit("request_media_type_removed", f"requestBody.{mt}", BREAKING, "media type removed")

            bres, cres = _map(bop.get("responses")), _map(cop.get("responses"))
            for code in sorted(set(bres) | set(cres), key=str):
                loc = f"responses.{code}"
                if code not in cres:
                    emit("response_removed", loc, BREAKING, "status code removed")
                elif code not in bres:
                    emit("response_added", loc, NON_BREAKING, "status code added")
                else:
                    bsch = _content_schemas(base, bres[code])
                    csch = _content_schemas(candidate, cres[code])
                    for mt in sorted(set(bsch) & set(csch)):
                        _diff_schema(base, candidate, bsch[mt], csch[mt], f"{loc}.{mt}", False, emit)
                    for mt in sorted(set(bsch) - set(csch)):
                        emit("response_media_type_removed", f"{loc}.{mt}", BREAKING, "media type removed")

    changes.sort(key=Change.sort_key)
    return OpenApiDiff(tuple(changes), any(c.severity == BREAKING for c in changes))
