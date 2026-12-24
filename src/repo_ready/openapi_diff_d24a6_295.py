"""Compare two OpenAPI 3.x documents (subset) and classify API changes.

:func:`diff_openapi` compares paths, HTTP methods, parameters, request body
schemas and response status codes/schemas.  It returns an :class:`OpenApiDiff`
with deterministic sorted :class:`Change` records and a boolean
``has_breaking_changes`` gate verdict.  Local ``$ref`` pointers are resolved.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    severity: str
    kind: str
    path: str
    method: str  # "" for path-level changes
    location: str  # e.g. "parameter query.limit", "request body", "response 200"
    detail: str = ""

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        return (self.path, self.method, self.location, self.kind, self.severity, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...] = field(default_factory=tuple)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _resolve(doc: Mapping[str, Any], node: Any, seen: tuple[str, ...] = ()) -> Any:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen += (ref,)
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


def _params(doc: Mapping[str, Any], path_item: Mapping[str, Any], op: Mapping[str, Any]) -> dict[tuple[str, str], bool]:
    result: dict[tuple[str, str], bool] = {}
    for source in (path_item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            p = _map(_resolve(doc, raw))
            name, loc = p.get("name"), p.get("in")
            if isinstance(name, str) and isinstance(loc, str):
                result[(loc, name)] = p.get("required") is True or loc == "path"
    return result


def _schema_diff(
    out: list[Change],
    bdoc: Mapping[str, Any],
    cdoc: Mapping[str, Any],
    base: Any,
    cand: Any,
    request: bool,
    path: str,
    method: str,
    where: str,
    pointer: str,
    depth: int = 0,
) -> None:
    b = _map(_resolve(bdoc, base))
    c = _map(_resolve(cdoc, cand))
    if depth > 20 or not b or not c:
        return

    def add(sev: str, kind: str, detail: str) -> None:
        out.append(Change(sev, kind, path, method, where, detail))

    loc = pointer or "<root>"
    if b.get("type") != c.get("type") and "type" in b and "type" in c:
        add(BREAKING, "type_changed", f"{loc}: {b['type']} -> {c['type']}")
    be, ce = b.get("enum"), c.get("enum")
    if isinstance(be, list) and isinstance(ce, list):
        removed = [v for v in be if v not in ce]
        if removed:
            add(BREAKING, "enum_narrowed", f"{loc}: removed {sorted(map(repr, removed))}")
        added = [v for v in ce if v not in be]
        if added:
            add(NON_BREAKING, "enum_widened", f"{loc}: added {sorted(map(repr, added))}")
    elif isinstance(be, list) and "enum" not in c:
        add(NON_BREAKING, "enum_removed", loc)
    elif isinstance(ce, list) and "enum" not in b:
        add(BREAKING if request else NON_BREAKING, "enum_added", loc)

    bprops, cprops = _map(b.get("properties")), _map(c.get("properties"))
    breq = {x for x in _list(b.get("required"))}
    creq = {x for x in _list(c.get("required"))}
    for name in sorted(set(bprops) | set(cprops)):
        sub = f"{pointer}/{name}"
        if name not in cprops:
            if not request:
                add(BREAKING, "response_property_removed", sub)
            continue
        if name not in bprops:
            if request and name in creq:
                add(BREAKING, "request_field_required_added", sub)
            else:
                add(NON_BREAKING, "property_added", sub)
            continue
        if request and name in creq and name not in breq:
            add(BREAKING, "request_field_required_added", sub)
        _schema_diff(out, bdoc, cdoc, bprops[name], cprops[name], request, path, method, where, sub, depth + 1)
    if request:
        for name in sorted(creq - breq):
            if name not in cprops and name not in bprops:
                add(BREAKING, "request_field_required_added", f"{pointer}/{name}")
    if "items" in b and "items" in c:
        _schema_diff(out, bdoc, cdoc, b["items"], c["items"], request, path, method, where, pointer + "/[]", depth + 1)


def _list(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _json_schema(doc: Mapping[str, Any], container: Any) -> Any:
    content = _map(_resolve(doc, container)).get("content")
    return {mt: _map(v).get("schema") for mt, v in _map(content).items()}


def _diff_content(out, bdoc, cdoc, bcont, ccont, request, path, method, where) -> None:
    bs, cs = _json_schema(bdoc, bcont), _json_schema(cdoc, ccont)
    for mt in sorted(set(bs) | set(cs)):
        w = f"{where} [{mt}]"
        if mt not in cs:
            if bs[mt] is not None or True:
                out.append(Change(BREAKING, "media_type_removed", path, method, w))
        elif mt not in bs:
            out.append(Change(NON_BREAKING, "media_type_added", path, method, w))
        elif bs[mt] is not None and cs[mt] is not None:
            _schema_diff(out, bdoc, cdoc, bs[mt], cs[mt], request, path, method, w, "")


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted change records."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be mappings")
    out: list[Change] = []
    bpaths, cpaths = _map(base.get("paths")), _map(candidate.get("paths"))
    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            out.append(Change(BREAKING, "path_removed", path, "", "path"))
            continue
        if path not in bpaths:
            out.append(Change(NON_BREAKING, "path_added", path, "", "path"))
            continue
        bitem = _map(_resolve(base, bpaths[path]))
        citem = _map(_resolve(candidate, cpaths[path]))
        for method in HTTP_METHODS:
            if method in bitem and method not in citem:
                out.append(Change(BREAKING, "method_removed", path, method, "operation"))
                continue
            if method not in bitem and method in citem:
                out.append(Change(NON_BREAKING, "method_added", path, method, "operation"))
                continue
            if method not in bitem:
                continue
            bop, cop = _map(bitem[method]), _map(citem[method])
            bp, cp = _params(base, bitem, bop), _params(candidate, citem, cop)
            for key in sorted(set(bp) | set(cp)):
                where = f"parameter {key[0]}.{key[1]}"
                if key not in cp:
                    out.append(Change(NON_BREAKING, "parameter_removed", path, method, where))
                elif key not in bp:
                    if cp[key]:
                        out.append(Change(BREAKING, "required_parameter_added", path, method, where))
                    else:
                        out.append(Change(NON_BREAKING, "optional_parameter_added", path, method, where))
                elif cp[key] and not bp[key]:
                    out.append(Change(BREAKING, "parameter_became_required", path, method, where))
            brb, crb = bop.get("requestBody"), cop.get("requestBody")
            if brb is not None and crb is not None:
                _diff_content(out, base, candidate, brb, crb, True, path, method, "request body")
            elif crb is not None:
                req = _map(_resolve(candidate, crb)).get("required") is True
                out.append(Change(BREAKING if req else NON_BREAKING, "request_body_added", path, method, "request body"))
            elif brb is not None:
                out.append(Change(NON_BREAKING, "request_body_removed", path, method, "request body"))
            bresp, cresp = _map(bop.get("responses")), _map(cop.get("responses"))
            for code in sorted(set(map(str, bresp)) | set(map(str, cresp))):
                bk = next((k for k in bresp if str(k) == code), None)
                ck = next((k for k in cresp if str(k) == code), None)
                where = f"response {code}"
                if ck is None:
                    out.append(Change(BREAKING, "response_removed", path, method, where))
                elif bk is None:
                    out.append(Change(NON_BREAKING, "response_added", path, method, where))
                else:
                    _diff_content(out, base, candidate, bresp[bk], cresp[ck], False, path, method, where)
    return OpenApiDiff(tuple(sorted(out, key=Change.sort_key)))
