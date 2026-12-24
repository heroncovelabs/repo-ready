"""Compare two OpenAPI 3.x documents (plain dicts) and classify the changes.

Pure standard library.  :func:`diff_openapi` returns an :class:`OpenApiDiff`
holding deterministic, sorted :class:`Change` records and a boolean
``has_breaking_changes`` gate verdict.

Breaking: removed paths/methods/response codes, newly required or removed
parameters, newly required request fields, narrowed enums, changed types,
removed response properties.  Non-breaking: everything additive.
"""

from __future__ import annotations

import dataclasses
from typing import Any

BREAKING = "breaking"
NON_BREAKING = "non-breaking"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclasses.dataclass(frozen=True)
class Change:
    location: str
    kind: str
    severity: str
    detail: str = ""

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.location, self.kind, self.severity, self.detail)


@dataclasses.dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)


def _map(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _resolve(doc: dict, schema: Any) -> dict:
    """Resolve local ``#/...`` $ref chains; unresolved refs yield ``{}``."""
    schema = _map(schema)
    seen: set[str] = set()
    while isinstance(schema.get("$ref"), str):
        ref = schema["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return {}
        seen.add(ref)
        node: Any = doc
        for part in ref[2:].split("/"):
            node = _map(node).get(part.replace("~1", "/").replace("~0", "~"))
        schema = _map(node)
    return schema


def _required(schema: dict) -> set:
    req = schema.get("required")
    return {r for r in req if isinstance(r, str)} if isinstance(req, list) else set()


def _diff_schema(out, loc, bdoc, cdoc, base, cand, role, depth=0) -> None:
    """``role`` is ``"request"`` or ``"response"``; it flips what is breaking."""
    if depth > 30:
        return
    b = _resolve(bdoc, base)
    c = _resolve(cdoc, cand)
    if not b and not c:
        return
    request = role == "request"

    bt, ct = b.get("type"), c.get("type")
    if bt is not None and ct is not None and bt != ct:
        out.append(Change(loc, "type-changed", BREAKING, f"{bt} -> {ct}"))
        return

    benum, cenum = b.get("enum"), c.get("enum")
    if isinstance(benum, list) and isinstance(cenum, list):
        bs, cs = {repr(v) for v in benum}, {repr(v) for v in cenum}
        removed, added = sorted(bs - cs), sorted(cs - bs)
        if removed:
            out.append(Change(loc, "enum-narrowed", BREAKING if request else NON_BREAKING,
                              "removed " + ", ".join(removed)))
        if added:
            out.append(Change(loc, "enum-widened", NON_BREAKING if request else BREAKING,
                              "added " + ", ".join(added)))
    elif isinstance(cenum, list):
        out.append(Change(loc, "enum-added", BREAKING if request else NON_BREAKING))
    elif isinstance(benum, list):
        out.append(Change(loc, "enum-removed", NON_BREAKING if request else BREAKING))

    bp, cp = _map(b.get("properties")), _map(c.get("properties"))
    breq, creq = _required(b), _required(c)
    for name in sorted(set(bp) | set(cp)):
        ploc = f"{loc}.{name}"
        if name not in cp:
            out.append(Change(ploc, "property-removed", NON_BREAKING if request else BREAKING))
        elif name not in bp:
            if request and name in creq:
                out.append(Change(ploc, "required-property-added", BREAKING))
            else:
                out.append(Change(ploc, "optional-property-added", NON_BREAKING))
        else:
            _diff_schema(out, ploc, bdoc, cdoc, bp[name], cp[name], role, depth + 1)
            if name in creq and name not in breq:
                out.append(Change(ploc, "property-now-required",
                                  BREAKING if request else NON_BREAKING))
            elif name in breq and name not in creq:
                out.append(Change(ploc, "property-no-longer-required",
                                  NON_BREAKING if request else BREAKING))

    if "items" in b and "items" in c:
        _diff_schema(out, loc + "[]", bdoc, cdoc, b["items"], c["items"], role, depth + 1)


def _param_map(doc: dict, op: dict, item: dict) -> dict:
    result = {}
    for source in (item, op):
        params = source.get("parameters")
        for p in params if isinstance(params, list) else []:
            p = _resolve(doc, p)
            if "name" in p and "in" in p:
                result[(str(p["in"]), str(p["name"]))] = p
    return result


def _json_schema(content: Any) -> Any:
    content = _map(content)
    media = content.get("application/json")
    if media is None and content:
        media = content[sorted(content)[0]]
    return _map(media).get("schema")


def _diff_operation(out, loc, bdoc, cdoc, bop, cop, bitem, citem) -> None:
    bparams = _param_map(bdoc, bop, bitem)
    cparams = _param_map(cdoc, cop, citem)
    for key in sorted(set(bparams) | set(cparams)):
        ploc = f"{loc} param {key[0]}:{key[1]}"
        if key not in cparams:
            out.append(Change(ploc, "parameter-removed", BREAKING))
        elif key not in bparams:
            required = bool(cparams[key].get("required")) or key[0] == "path"
            out.append(Change(ploc,
                              "required-parameter-added" if required else "optional-parameter-added",
                              BREAKING if required else NON_BREAKING))
        else:
            bp, cp = bparams[key], cparams[key]
            if not bp.get("required") and cp.get("required"):
                out.append(Change(ploc, "parameter-now-required", BREAKING))
            elif bp.get("required") and not cp.get("required"):
                out.append(Change(ploc, "parameter-no-longer-required", NON_BREAKING))
            _diff_schema(out, ploc, bdoc, cdoc, bp.get("schema"), cp.get("schema"), "request")

    brb = _resolve(bdoc, bop.get("requestBody")) if "requestBody" in bop else None
    crb = _resolve(cdoc, cop.get("requestBody")) if "requestBody" in cop else None
    rloc = f"{loc} request"
    if brb is None and crb is not None:
        required = bool(crb.get("required"))
        out.append(Change(rloc,
                          "request-body-added" if required else "optional-request-body-added",
                          BREAKING if required else NON_BREAKING))
    elif brb is not None and crb is None:
        out.append(Change(rloc, "request-body-removed", NON_BREAKING))
    elif brb is not None and crb is not None:
        if not brb.get("required") and crb.get("required"):
            out.append(Change(rloc, "request-body-now-required", BREAKING))
        _diff_schema(out, rloc, bdoc, cdoc, _json_schema(brb.get("content")),
                     _json_schema(crb.get("content")), "request")

    bresp = {str(k): v for k, v in _map(bop.get("responses")).items()}
    cresp = {str(k): v for k, v in _map(cop.get("responses")).items()}
    for code in sorted(set(bresp) | set(cresp)):
        sloc = f"{loc} response {code}"
        if code not in cresp:
            out.append(Change(sloc, "response-removed", BREAKING))
        elif code not in bresp:
            out.append(Change(sloc, "response-added", NON_BREAKING))
        else:
            _diff_schema(out, sloc, bdoc, cdoc,
                         _json_schema(_resolve(bdoc, bresp[code]).get("content")),
                         _json_schema(_resolve(cdoc, cresp[code]).get("content")), "response")


def diff_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare ``base`` against ``candidate`` and classify every change."""
    base, candidate = _map(base), _map(candidate)
    out: list[Change] = []
    bpaths, cpaths = _map(base.get("paths")), _map(candidate.get("paths"))
    for path in sorted(set(bpaths) | set(cpaths)):
        if path not in cpaths:
            out.append(Change(path, "path-removed", BREAKING))
            continue
        if path not in bpaths:
            out.append(Change(path, "path-added", NON_BREAKING))
            continue
        bitem, citem = _map(bpaths[path]), _map(cpaths[path])
        for method in HTTP_METHODS:
            loc = f"{method.upper()} {path}"
            if method in bitem and method not in citem:
                out.append(Change(loc, "method-removed", BREAKING))
            elif method in citem and method not in bitem:
                out.append(Change(loc, "method-added", NON_BREAKING))
            elif method in bitem:
                _diff_operation(out, loc, base, candidate, _map(bitem[method]),
                                _map(citem[method]), bitem, citem)
    changes = tuple(sorted(dict.fromkeys(out), key=Change.sort_key))
    return OpenApiDiff(changes, any(c.breaking for c in changes))
