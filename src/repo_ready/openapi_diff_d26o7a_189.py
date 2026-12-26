"""Compare two OpenAPI 3.x documents and classify the changes.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document (plain dicts) across paths, HTTP methods, parameters, request body
schemas and response status codes, and returns an :class:`OpenApiDiff` with
deterministically sorted :class:`Change` records and a boolean
``has_breaking_changes`` gate verdict.

Breaking: removed paths, methods, parameters or response codes; newly
required parameters, request body or request fields; removed response
properties; narrowed enums; changed types.  Non-breaking: additions of
paths, methods, optional parameters, optional fields, response codes and
widened enums.  Local ``#/...`` ``$ref`` pointers are resolved; a circular
reference is compared once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

BREAKING = "breaking"
NON_BREAKING = "non-breaking"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One detected difference."""

    severity: str
    code: str
    location: str
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.location, self.code, self.severity, self.message)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes plus the gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)


def _resolve(doc: Mapping[str, Any], node: Any, seen: frozenset = frozenset()) -> Any:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen | {ref}
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping[str, Any], cand: Mapping[str, Any]) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[Change] = []

    def add(self, severity: str, code: str, location: str, message: str) -> None:
        self.changes.append(Change(severity, code, location, message))

    def run(self) -> OpenApiDiff:
        bp = self.base.get("paths") or {}
        cp = self.cand.get("paths") or {}
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(BREAKING, "path-removed", path, f"path {path} removed")
            elif path not in bp:
                self.add(NON_BREAKING, "path-added", path, f"path {path} added")
            else:
                self.path(path, bp[path] or {}, cp[path] or {})
        changes = tuple(sorted(self.changes, key=Change.sort_key))
        return OpenApiDiff(changes, any(c.severity == BREAKING for c in changes))

    def path(self, path: str, b: Mapping[str, Any], c: Mapping[str, Any]) -> None:
        b = _resolve(self.base, b)
        c = _resolve(self.cand, c)
        for m in HTTP_METHODS:
            loc = f"{m.upper()} {path}"
            if m in b and m not in c:
                self.add(BREAKING, "method-removed", loc, f"{loc} removed")
            elif m in c and m not in b:
                self.add(NON_BREAKING, "method-added", loc, f"{loc} added")
            elif m in b:
                self.operation(loc, b, c, m)

    def params(self, doc: Mapping[str, Any], path_item: Mapping[str, Any], op: Mapping[str, Any]):
        out: dict[tuple[str, str], Mapping[str, Any]] = {}
        for raw in list(path_item.get("parameters") or []) + list(op.get("parameters") or []):
            p = _resolve(doc, raw)
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
        return out

    def operation(self, loc: str, bpi: Mapping[str, Any], cpi: Mapping[str, Any], m: str) -> None:
        bop = _resolve(self.base, bpi[m])
        cop = _resolve(self.cand, cpi[m])
        bpar = self.params(self.base, bpi, bop)
        cpar = self.params(self.cand, cpi, cop)
        for key in sorted(set(bpar) | set(cpar)):
            where = f"{loc} param {key[0]}:{key[1]}"
            if key not in cpar:
                self.add(BREAKING, "param-removed", where, f"{where} removed")
            elif key not in bpar:
                if cpar[key].get("required") or key[0] == "path":
                    self.add(BREAKING, "param-required-added", where, f"required {where} added")
                else:
                    self.add(NON_BREAKING, "param-optional-added", where, f"optional {where} added")
            else:
                bp, cp = bpar[key], cpar[key]
                if cp.get("required") and not bp.get("required"):
                    self.add(BREAKING, "param-now-required", where, f"{where} is now required")
                elif bp.get("required") and not cp.get("required"):
                    self.add(NON_BREAKING, "param-now-optional", where, f"{where} is now optional")
                self.schema(f"{where} schema", bp.get("schema"), cp.get("schema"), True)
        self.request_body(loc, bop, cop)
        self.responses(loc, bop, cop)

    def content(self, doc: Mapping[str, Any], body: Any) -> dict[str, Any]:
        body = _resolve(doc, body)
        content = body.get("content") or {}
        return {str(k): (v or {}).get("schema") for k, v in content.items() if isinstance(v, Mapping)}

    def request_body(self, loc: str, bop: Mapping[str, Any], cop: Mapping[str, Any]) -> None:
        bb = _resolve(self.base, bop.get("requestBody"))
        cb = _resolve(self.cand, cop.get("requestBody"))
        where = f"{loc} requestBody"
        if cb.get("required") and not bb.get("required"):
            if bb:
                self.add(BREAKING, "request-body-now-required", where, f"{where} is now required")
            else:
                self.add(BREAKING, "request-body-required-added", where, f"required {where} added")
        elif bb and not cb:
            self.add(NON_BREAKING, "request-body-removed", where, f"{where} removed")
        elif cb and not bb:
            self.add(NON_BREAKING, "request-body-added", where, f"optional {where} added")
        bc, cc = self.content(self.base, bb), self.content(self.cand, cb)
        for mt in sorted(set(bc) | set(cc)):
            w = f"{where} {mt}"
            if mt not in cc:
                self.add(BREAKING, "media-type-removed", w, f"{w} removed")
            elif mt not in bc:
                self.add(NON_BREAKING, "media-type-added", w, f"{w} added")
            else:
                self.schema(w, bc[mt], cc[mt], True)

    def responses(self, loc: str, bop: Mapping[str, Any], cop: Mapping[str, Any]) -> None:
        br = {str(k): v for k, v in (bop.get("responses") or {}).items()}
        cr = {str(k): v for k, v in (cop.get("responses") or {}).items()}
        for code in sorted(set(br) | set(cr)):
            where = f"{loc} response {code}"
            if code not in cr:
                self.add(BREAKING, "response-removed", where, f"{where} removed")
            elif code not in br:
                self.add(NON_BREAKING, "response-added", where, f"{where} added")
            else:
                bc = self.content(self.base, br[code])
                cc = self.content(self.cand, cr[code])
                for mt in sorted(set(bc) | set(cc)):
                    w = f"{where} {mt}"
                    if mt not in cc:
                        self.add(BREAKING, "media-type-removed", w, f"{w} removed")
                    elif mt not in bc:
                        self.add(NON_BREAKING, "media-type-added", w, f"{w} added")
                    else:
                        self.schema(w, bc[mt], cc[mt], False)

    def schema(self, loc: str, b: Any, c: Any, request: bool, seen: frozenset = frozenset()) -> None:
        if b is None or c is None:
            return
        rb, rc = _resolve(self.base, b), _resolve(self.cand, c)
        key = (id(rb), id(rc))
        if key in seen:
            return
        seen = seen | {key}
        bt, ct = rb.get("type"), rc.get("type")
        if bt != ct and bt is not None and ct is not None:
            self.add(BREAKING, "type-changed", loc, f"{loc} type changed from {bt} to {ct}")
            return
        if "enum" in rb and "enum" in rc:
            removed = [v for v in rb["enum"] if v not in rc["enum"]]
            added = [v for v in rc["enum"] if v not in rb["enum"]]
            if removed:
                self.add(BREAKING, "enum-narrowed", loc, f"{loc} enum values removed: {sorted(map(repr, removed))}")
            if added:
                self.add(NON_BREAKING, "enum-widened", loc, f"{loc} enum values added: {sorted(map(repr, added))}")
        elif "enum" in rc and "enum" not in rb:
            self.add(BREAKING, "enum-narrowed", loc, f"{loc} now restricted to an enum")
        elif "enum" in rb and "enum" not in rc:
            self.add(NON_BREAKING, "enum-widened", loc, f"{loc} enum restriction removed")
        bprops = rb.get("properties") or {}
        cprops = rc.get("properties") or {}
        breq = set(rb.get("required") or [])
        creq = set(rc.get("required") or [])
        for name in sorted(set(bprops) | set(cprops)):
            w = f"{loc}.{name}"
            if name not in cprops:
                if request:
                    self.add(NON_BREAKING, "request-field-removed", w, f"request field {w} removed")
                else:
                    self.add(BREAKING, "response-property-removed", w, f"response property {w} removed")
            elif name not in bprops:
                if name in creq and request:
                    self.add(BREAKING, "request-field-required-added", w, f"required request field {w} added")
                elif name in creq:
                    self.add(NON_BREAKING, "response-property-added", w, f"response property {w} added")
                else:
                    self.add(NON_BREAKING, "optional-field-added", w, f"optional field {w} added")
            else:
                if request and name in creq and name not in breq:
                    self.add(BREAKING, "request-field-now-required", w, f"request field {w} is now required")
                elif request and name in breq and name not in creq:
                    self.add(NON_BREAKING, "request-field-now-optional", w, f"request field {w} is now optional")
                elif not request and name in breq and name not in creq:
                    self.add(BREAKING, "response-property-now-optional", w, f"response property {w} is no longer required")
                self.schema(w, bprops[name], cprops[name], request, seen)
        if "items" in rb and "items" in rc:
            self.schema(f"{loc}[]", rb["items"], rc["items"], request, seen)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare two OpenAPI documents and return the classified changes."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be mappings")
    return _Differ(base, candidate).run()
