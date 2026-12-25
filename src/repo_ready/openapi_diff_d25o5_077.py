"""OpenAPI 3.x subset comparator separating breaking from non-breaking changes.

:func:`diff_openapi` compares two in-memory OpenAPI documents (dicts) across
paths, HTTP methods, parameters, request body schemas and response schemas
(status codes and properties).  Local ``#/...`` ``$ref`` pointers are
resolved.  Output is a :class:`DiffReport` whose ``changes`` are sorted by
location, kind and detail, and whose ``has_breaking_changes`` is the gate
verdict.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"
_MAX_DEPTH = 32


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate."""

    severity: str
    kind: str
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffReport:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _sort_key(change: Change) -> tuple[str, str, str, str]:
    return (change.location, change.kind, change.message, change.severity)


def _resolve(doc: Mapping, node, seen=()):
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen + (ref,)
        cur = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, cand: Mapping) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[Change] = []

    def add(self, breaking: bool, kind: str, location: str, message: str) -> None:
        self.changes.append(
            Change(BREAKING if breaking else NON_BREAKING, kind, location, message)
        )

    # -- paths / operations -------------------------------------------------
    def run(self) -> None:
        bp = self.base.get("paths") or {}
        cp = self.cand.get("paths") or {}
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(True, "endpoint-removed", path, f"path {path} removed")
            elif path not in bp:
                self.add(False, "endpoint-added", path, f"path {path} added")
            else:
                self.path_item(path, bp[path], cp[path])

    def path_item(self, path, b, c) -> None:
        b = _resolve(self.base, b)
        c = _resolve(self.cand, c)
        for m in HTTP_METHODS:
            loc = f"{m.upper()} {path}"
            if m in b and m not in c:
                self.add(True, "operation-removed", loc, f"operation {loc} removed")
            elif m in c and m not in b:
                self.add(False, "operation-added", loc, f"operation {loc} added")
            elif m in b and m in c:
                self.operation(loc, b, c, m)

    def params(self, doc, path_item, op) -> dict:
        out = {}
        for src in (path_item.get("parameters"), op.get("parameters")):
            for p in src or []:
                p = _resolve(doc, p)
                if "name" in p:
                    out[(p.get("in", ""), p["name"])] = p
        return out

    def operation(self, loc, bpi, cpi, m) -> None:
        bop = _resolve(self.base, bpi[m])
        cop = _resolve(self.cand, cpi[m])
        bpar = self.params(self.base, bpi, bop)
        cpar = self.params(self.cand, cpi, cop)
        for key in sorted(set(bpar) | set(cpar)):
            where, name = key
            ploc = f"{loc} parameter {where}:{name}"
            if key not in cpar:
                self.add(True, "parameter-removed", ploc, f"parameter {name} removed")
            elif key not in bpar:
                req = bool(cpar[key].get("required"))
                self.add(
                    req,
                    "required-parameter-added" if req else "optional-parameter-added",
                    ploc,
                    f"{'required' if req else 'optional'} parameter {name} added",
                )
            else:
                b, c = bpar[key], cpar[key]
                if not b.get("required") and c.get("required"):
                    self.add(True, "parameter-now-required", ploc, f"parameter {name} became required")
                elif b.get("required") and not c.get("required"):
                    self.add(False, "parameter-now-optional", ploc, f"parameter {name} became optional")
                self.schema(
                    f"{ploc} schema",
                    _resolve(self.base, b.get("schema")),
                    _resolve(self.cand, c.get("schema")),
                    "request",
                    0,
                )
        self.request_body(loc, bop, cop)
        self.responses(loc, bop, cop)

    # -- request body -------------------------------------------------------
    def content(self, doc, node) -> dict:
        node = _resolve(doc, node)
        return {
            mt: _resolve(doc, (v or {}).get("schema"))
            for mt, v in (node.get("content") or {}).items()
            if isinstance(v, Mapping)
        }

    def request_body(self, loc, bop, cop) -> None:
        bb, cb = bop.get("requestBody"), cop.get("requestBody")
        rloc = f"{loc} requestBody"
        if bb is None and cb is None:
            return
        if bb is None:
            req = bool(_resolve(self.cand, cb).get("required"))
            self.add(req, "request-body-added", rloc, "request body added" + (" (required)" if req else ""))
            return
        if cb is None:
            self.add(False, "request-body-removed", rloc, "request body removed")
            return
        if not _resolve(self.base, bb).get("required") and _resolve(self.cand, cb).get("required"):
            self.add(True, "request-body-now-required", rloc, "request body became required")
        bc, cc = self.content(self.base, bb), self.content(self.cand, cb)
        for mt in sorted(set(bc) | set(cc)):
            mloc = f"{rloc} {mt}"
            if mt not in cc:
                self.add(True, "media-type-removed", mloc, f"request media type {mt} removed")
            elif mt not in bc:
                self.add(False, "media-type-added", mloc, f"request media type {mt} added")
            else:
                self.schema(mloc, bc[mt], cc[mt], "request", 0)

    # -- responses ----------------------------------------------------------
    def responses(self, loc, bop, cop) -> None:
        br = bop.get("responses") or {}
        cr = cop.get("responses") or {}
        for code in sorted(set(map(str, br)) | set(map(str, cr))):
            rloc = f"{loc} response {code}"
            bk = next((k for k in br if str(k) == code), None)
            ck = next((k for k in cr if str(k) == code), None)
            if ck is None:
                self.add(True, "response-removed", rloc, f"response {code} removed")
            elif bk is None:
                self.add(False, "response-added", rloc, f"response {code} added")
            else:
                bc = self.content(self.base, br[bk])
                cc = self.content(self.cand, cr[ck])
                for mt in sorted(set(bc) | set(cc)):
                    mloc = f"{rloc} {mt}"
                    if mt not in cc:
                        self.add(True, "media-type-removed", mloc, f"response media type {mt} removed")
                    elif mt not in bc:
                        self.add(False, "media-type-added", mloc, f"response media type {mt} added")
                    else:
                        self.schema(mloc, bc[mt], cc[mt], "response", 0)

    # -- schemas ------------------------------------------------------------
    def schema(self, loc, b, c, side, depth) -> None:
        if depth > _MAX_DEPTH:
            return
        b = _resolve(self.base, b)
        c = _resolve(self.cand, c)
        if not b and not c:
            return
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(True, "type-changed", loc, f"type changed from {bt} to {ct}")
            return
        self.enums(loc, b, c, side)
        bprops = b.get("properties") or {}
        cprops = c.get("properties") or {}
        breq = set(b.get("required") or [])
        creq = set(c.get("required") or [])
        for name in sorted(set(bprops) | set(cprops)):
            ploc = f"{loc}.{name}"
            if name not in cprops:
                if side == "response":
                    self.add(True, "response-property-removed", ploc, f"response property {name} removed")
                else:
                    self.add(False, "request-property-removed", ploc, f"request property {name} removed")
            elif name not in bprops:
                if side == "request" and name in creq:
                    self.add(True, "required-request-field-added", ploc, f"required request field {name} added")
                else:
                    self.add(False, f"optional-{side}-property-added", ploc, f"optional {side} property {name} added")
            else:
                if side == "request" and name in creq and name not in breq:
                    self.add(True, "request-field-now-required", ploc, f"request field {name} became required")
                elif side == "request" and name in breq and name not in creq:
                    self.add(False, "request-field-now-optional", ploc, f"request field {name} became optional")
                elif side == "response" and name in breq and name not in creq:
                    self.add(True, "response-field-no-longer-required", ploc, f"response field {name} no longer guaranteed")
                self.schema(ploc, bprops[name], cprops[name], side, depth + 1)
        if "items" in b and "items" in c:
            self.schema(f"{loc}[]", b["items"], c["items"], side, depth + 1)

    def enums(self, loc, b, c, side) -> None:
        be, ce = b.get("enum"), c.get("enum")
        if not isinstance(be, list) or not isinstance(ce, list):
            if be is None and isinstance(ce, list) and side == "request":
                self.add(True, "enum-narrowed", loc, "enum constraint added")
            return
        removed = [v for v in be if v not in ce]
        added = [v for v in ce if v not in be]
        if side == "request":
            if removed:
                self.add(True, "enum-narrowed", loc, f"enum values removed: {sorted(map(repr, removed))}")
            if added:
                self.add(False, "enum-widened", loc, f"enum values added: {sorted(map(repr, added))}")
        else:
            if added:
                self.add(True, "enum-widened", loc, f"response enum values added: {sorted(map(repr, added))}")
            if removed:
                self.add(False, "enum-narrowed", loc, f"response enum values removed: {sorted(map(repr, removed))}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI documents and return sorted changes plus a verdict."""
    d = _Differ(base or {}, candidate or {})
    d.run()
    changes = tuple(sorted(d.changes, key=_sort_key))
    return DiffReport(changes, any(c.breaking for c in changes))
