"""Compare two OpenAPI 3.x documents and classify breaking changes.

:func:`compare_openapi` returns an :class:`OpenApiDiff` with sorted
:class:`Change` records and a ``has_breaking_changes`` gate verdict.
Local ``$ref`` pointers are resolved; cycles are cut safely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Change", "OpenApiDiff", "compare_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    path: str
    method: str  # lower-case method, "" for path-level changes
    kind: str
    location: str  # e.g. "parameter:query:limit", "request:$.a.b", "response:200:$.id"
    severity: str
    detail: str = ""

    def sort_key(self) -> tuple[str, str, str, str, str, str]:
        return (self.path, self.method, self.kind, self.location, self.severity, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...] = field(default_factory=tuple)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _resolve(doc: dict, node: Any, seen: tuple[str, ...] = ()) -> Any:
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
    return node


def _dict(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _params(doc: dict, path_item: dict, op: dict) -> dict[tuple[str, str], bool]:
    out: dict[tuple[str, str], bool] = {}
    for source in (path_item.get("parameters"), op.get("parameters")):
        for raw in source if isinstance(source, list) else []:
            p = _resolve(doc, raw)
            if not isinstance(p, dict) or "name" not in p or "in" not in p:
                continue
            loc = str(p["in"])
            out[(loc, str(p["name"]))] = bool(p.get("required")) or loc == "path"
    return out


def _json_schema(doc: dict, media: Any) -> dict:
    return _dict(_resolve(doc, _dict(media).get("schema")))


def _body_schemas(doc: dict, body: Any) -> dict[str, dict]:
    body = _dict(_resolve(doc, body))
    content = _dict(body.get("content"))
    return {str(mt): _json_schema(doc, m) for mt, m in content.items()}


class _Ctx:
    def __init__(self, bdoc: dict, cdoc: dict, path: str, method: str, out: list[Change]):
        self.bdoc, self.cdoc, self.path, self.method, self.out = bdoc, cdoc, path, method, out

    def add(self, kind: str, loc: str, severity: str, detail: str = "") -> None:
        self.out.append(Change(self.path, self.method, kind, loc, severity, detail))


def _enum_vals(schema: dict) -> list | None:
    e = schema.get("enum")
    return e if isinstance(e, list) else None


def _diff_schema(
    ctx: _Ctx, prefix: str, where: str, base: dict, cand: dict, request: bool, depth: int = 0
) -> None:
    if depth > 32:
        return
    base = _dict(_resolve(ctx.bdoc, base))
    cand = _dict(_resolve(ctx.cdoc, cand))
    here = f"{where}:{prefix}"

    bt, ct = base.get("type"), cand.get("type")
    if bt is not None and ct is not None and bt != ct:
        ctx.add("type_changed", here, BREAKING, f"{bt} -> {ct}")

    be, ce = _enum_vals(base), _enum_vals(cand)
    if be is not None and ce is None:
        ctx.add("enum_removed", here, NON_BREAKING, "enum constraint removed")
    elif be is None and ce is not None:
        ctx.add("enum_added", here, BREAKING, "enum constraint added")
    elif be is not None and ce is not None:
        bs = {repr(v) for v in be}
        cs = {repr(v) for v in ce}
        removed = sorted(bs - cs)
        added = sorted(cs - bs)
        if removed:
            ctx.add("enum_narrowed", here, BREAKING, "removed " + ", ".join(removed))
        if added:
            ctx.add("enum_widened", here, NON_BREAKING, "added " + ", ".join(added))

    bp, cp = _dict(base.get("properties")), _dict(cand.get("properties"))
    breq = set(base.get("required") or []) if isinstance(base.get("required"), list) else set()
    creq = set(cand.get("required") or []) if isinstance(cand.get("required"), list) else set()
    for name in sorted(set(bp) | set(cp), key=str):
        loc = f"{here}.{name}" if prefix != "$" else f"{where}:$.{name}"
        if name in bp and name not in cp:
            if request:
                ctx.add("request_property_removed", loc, NON_BREAKING)
            else:
                ctx.add("response_property_removed", loc, BREAKING)
        elif name in cp and name not in bp:
            if request and name in creq:
                ctx.add("request_required_property_added", loc, BREAKING)
            else:
                kind = "request_property_added" if request else "response_property_added"
                ctx.add(kind, loc, NON_BREAKING)
        else:
            if request and name in creq and name not in breq:
                ctx.add("request_property_became_required", loc, BREAKING)
            elif request and name in breq and name not in creq:
                ctx.add("request_property_became_optional", loc, NON_BREAKING)
            elif not request and name in breq and name not in creq:
                ctx.add("response_property_became_optional", loc, BREAKING)
            _diff_schema(ctx, loc.split(":", 1)[1] if ":" in loc else loc, where,
                         _dict(bp[name]), _dict(cp[name]), request, depth + 1)

    bi, ci = base.get("items"), cand.get("items")
    if isinstance(bi, dict) and isinstance(ci, dict):
        _diff_schema(ctx, prefix + "[]", where, bi, ci, request, depth + 1)


def _responses(doc: dict, op: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for code, resp in _dict(op.get("responses")).items():
        out[str(code)] = _dict(_resolve(doc, resp))
    return out


def _diff_operation(
    bdoc: dict, cdoc: dict, path: str, method: str, bpi: dict, cpi: dict, out: list[Change]
) -> None:
    bop, cop = _dict(bpi.get(method)), _dict(cpi.get(method))
    ctx = _Ctx(bdoc, cdoc, path, method, out)

    bparams, cparams = _params(bdoc, bpi, bop), _params(cdoc, cpi, cop)
    for key in sorted(set(bparams) | set(cparams)):
        loc = f"parameter:{key[0]}:{key[1]}"
        if key in cparams and key not in bparams:
            if cparams[key]:
                ctx.add("required_parameter_added", loc, BREAKING)
            else:
                ctx.add("optional_parameter_added", loc, NON_BREAKING)
        elif key in bparams and key not in cparams:
            ctx.add("parameter_removed", loc, NON_BREAKING)
        elif cparams[key] and not bparams[key]:
            ctx.add("parameter_became_required", loc, BREAKING)
        elif bparams[key] and not cparams[key]:
            ctx.add("parameter_became_optional", loc, NON_BREAKING)

    bbody = _dict(_resolve(bdoc, bop.get("requestBody")))
    cbody = _dict(_resolve(cdoc, cop.get("requestBody")))
    if cbody.get("required") is True and bbody.get("required") is not True:
        if bbody:
            ctx.add("request_body_became_required", "request", BREAKING)
        else:
            ctx.add("request_body_added", "request", BREAKING)
    bs, cs = _body_schemas(bdoc, bbody), _body_schemas(cdoc, cbody)
    for mt in sorted(set(bs) & set(cs)):
        _diff_schema(ctx, "$", f"request:{mt}", bs[mt], cs[mt], True)

    br, cr = _responses(bdoc, bop), _responses(cdoc, cop)
    for code in sorted(set(br) | set(cr)):
        if code not in cr:
            ctx.add("response_removed", f"response:{code}", BREAKING)
        elif code not in br:
            ctx.add("response_added", f"response:{code}", NON_BREAKING)
        else:
            bsch = _body_schemas(bdoc, {"content": _dict(br[code]).get("content")})
            csch = _body_schemas(cdoc, {"content": _dict(cr[code]).get("content")})
            for mt in sorted(set(bsch) & set(csch)):
                _diff_schema(ctx, "$", f"response:{code}:{mt}", bsch[mt], csch[mt], False)


def compare_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be dicts")
    bpaths, cpaths = _dict(base.get("paths")), _dict(candidate.get("paths"))
    out: list[Change] = []
    for path in sorted(set(bpaths) | set(cpaths), key=str):
        p = str(path)
        if path not in cpaths:
            out.append(Change(p, "", "path_removed", "", BREAKING))
            continue
        if path not in bpaths:
            out.append(Change(p, "", "path_added", "", NON_BREAKING))
            continue
        bpi = _dict(_resolve(base, bpaths[path]))
        cpi = _dict(_resolve(candidate, cpaths[path]))
        for method in HTTP_METHODS:
            inb, inc = isinstance(bpi.get(method), dict), isinstance(cpi.get(method), dict)
            if inb and not inc:
                out.append(Change(p, method, "operation_removed", "", BREAKING))
            elif inc and not inb:
                out.append(Change(p, method, "operation_added", "", NON_BREAKING))
            elif inb and inc:
                _diff_operation(base, candidate, p, method, bpi, cpi, out)
    out = sorted(set(out), key=Change.sort_key)
    return OpenApiDiff(tuple(out))
