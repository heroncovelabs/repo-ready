"""Compare two OpenAPI 3.x documents and classify breaking changes.

Pure standard library.  :func:`diff_openapi` compares paths, HTTP methods,
parameters, request body schemas and response status codes/schemas, and
returns an :class:`OpenApiDiff` with deterministic sorted :class:`Change`
records and a boolean ``has_breaking_changes`` verdict.

Breaking: removed path or method, newly required parameters or request
fields, narrowed request enums, removed response status codes or response
properties, type changes.  Non-breaking: additions (endpoints, optional
params/fields, response properties, widened request enums).  Local ``#/...``
``$ref`` values are resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    """One detected difference."""

    kind: str
    location: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes plus the gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)


def _resolve(doc: dict, node: Any) -> dict:
    seen: set[str] = set()
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return {}
        seen.add(ref)
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, dict) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, dict) else {}


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


class _Differ:
    def __init__(self, base: dict, cand: dict) -> None:
        self.base, self.cand = base, cand
        self.changes: list[Change] = []

    def add(self, kind: str, loc: str, breaking: bool, msg: str) -> None:
        self.changes.append(Change(kind, loc, BREAKING if breaking else NON_BREAKING, msg))

    def schema(self, b: Any, c: Any, loc: str, request: bool, depth: int = 0) -> None:
        b, c = _resolve(self.base, b), _resolve(self.cand, c)
        if depth > 20 or (not b and not c):
            return
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add("type_changed", loc, True, f"type changed from {bt} to {ct}")
            return
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            bs, cs = {repr(x) for x in be}, {repr(x) for x in ce}
            removed, added = sorted(bs - cs), sorted(cs - bs)
            if request:
                if removed:
                    self.add("enum_narrowed", loc, True, f"enum values removed: {removed}")
                if added:
                    self.add("enum_widened", loc, False, f"enum values added: {added}")
            else:
                if added:
                    self.add("enum_widened", loc, True, f"response enum values added: {added}")
                if removed:
                    self.add("enum_narrowed", loc, False, f"enum values removed: {removed}")
        elif be is None and isinstance(ce, list) and request:
            self.add("enum_narrowed", loc, True, "enum constraint added")
        bp, cp = _dict(b.get("properties")), _dict(c.get("properties"))
        breq, creq = set(b.get("required") or []), set(c.get("required") or [])
        for name in sorted(set(bp) | set(cp)):
            ploc = f"{loc}.{name}"
            if name not in cp:
                self.add("property_removed", ploc, not request,
                         "request property removed" if request else "response property removed")
            elif name not in bp:
                if request and name in creq:
                    self.add("required_property_added", ploc, True, "new required request property")
                else:
                    self.add("property_added", ploc, False, "optional property added")
            else:
                if request and name in creq and name not in breq:
                    self.add("property_made_required", ploc, True, "request property became required")
                elif not request and name in breq and name not in creq:
                    self.add("property_made_optional", ploc, True, "response property no longer guaranteed")
                self.schema(bp[name], cp[name], ploc, request, depth + 1)
        if "items" in b and "items" in c:
            self.schema(b["items"], c["items"], loc + "[]", request, depth + 1)

    def params(self, b_op: dict, c_op: dict, loc: str, b_path: dict, c_path: dict) -> None:
        def collect(doc: dict, *holders: dict) -> dict:
            out: dict = {}
            for holder in holders:
                for p in holder.get("parameters") or []:
                    p = _resolve(doc, p)
                    if "name" in p:
                        out[(str(p.get("in", "query")), str(p["name"]))] = p
            return out

        bp = collect(self.base, b_path, b_op)
        cp = collect(self.cand, c_path, c_op)
        for key in sorted(set(bp) | set(cp)):
            ploc = f"{loc} parameter {key[0]}:{key[1]}"
            if key not in cp:
                self.add("parameter_removed", ploc, False, "parameter removed")
            elif key not in bp:
                req = bool(cp[key].get("required"))
                self.add("parameter_added", ploc, req,
                         "new required parameter" if req else "optional parameter added")
            else:
                if cp[key].get("required") and not bp[key].get("required"):
                    self.add("parameter_made_required", ploc, True, "parameter became required")
                self.schema(bp[key].get("schema"), cp[key].get("schema"), ploc, True)

    @staticmethod
    def body_schemas(doc: dict, body: Any) -> dict:
        content = _dict(_resolve(doc, body).get("content"))
        return {m: _dict(v).get("schema") for m, v in content.items()}

    def media(self, bs: dict, cs: dict, loc: str, request: bool) -> None:
        for mt in sorted(set(bs) | set(cs)):
            mloc = f"{loc} {mt}"
            word = "request" if request else "response"
            if mt not in cs:
                self.add("media_type_removed", mloc, True, f"{word} media type removed")
            elif mt not in bs:
                self.add("media_type_added", mloc, False, f"{word} media type added")
            else:
                self.schema(bs[mt], cs[mt], mloc, request)

    def operation(self, b: dict, c: dict, loc: str, b_path: dict, c_path: dict) -> None:
        self.params(b, c, loc, b_path, c_path)
        bb = _resolve(self.base, b.get("requestBody"))
        cb = _resolve(self.cand, c.get("requestBody"))
        if cb.get("required") and not bb.get("required"):
            self.add("request_body_required", f"{loc} requestBody", True, "request body became required")
        self.media(self.body_schemas(self.base, bb), self.body_schemas(self.cand, cb),
                   f"{loc} requestBody", True)
        br, cr = _dict(b.get("responses")), _dict(c.get("responses"))
        for code in sorted(set(br) | set(cr), key=str):
            rloc = f"{loc} response {code}"
            if code not in cr:
                self.add("response_removed", rloc, True, "response status code removed")
            elif code not in br:
                self.add("response_added", rloc, False, "response status code added")
            else:
                self.media(self.body_schemas(self.base, br[code]),
                           self.body_schemas(self.cand, cr[code]), rloc, False)

    def run(self) -> None:
        bp, cp = _dict(self.base.get("paths")), _dict(self.cand.get("paths"))
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add("path_removed", path, True, "path removed")
                continue
            if path not in bp:
                self.add("path_added", path, False, "path added")
                continue
            bi, ci = _resolve(self.base, bp[path]), _resolve(self.cand, cp[path])
            for method in HTTP_METHODS:
                loc = f"{method.upper()} {path}"
                bo, co = bi.get(method), ci.get(method)
                if isinstance(bo, dict) and not isinstance(co, dict):
                    self.add("method_removed", loc, True, "operation removed")
                elif isinstance(co, dict) and not isinstance(bo, dict):
                    self.add("method_added", loc, False, "operation added")
                elif isinstance(bo, dict) and isinstance(co, dict):
                    self.operation(bo, co, loc, bi, ci)


def diff_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare two OpenAPI documents (dicts) and return an :class:`OpenApiDiff`."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be dicts")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(set(differ.changes),
                           key=lambda c: (c.location, c.kind, c.severity, c.message)))
    return OpenApiDiff(changes, any(c.breaking for c in changes))
