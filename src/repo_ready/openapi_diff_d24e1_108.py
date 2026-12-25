"""Compare two OpenAPI 3.x documents and classify the changes.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document (plain dicts) across paths, HTTP methods, parameters, request body
schemas and responses, and returns an :class:`OpenApiDiff` holding sorted
:class:`Change` records and a ``has_breaking_changes`` gate verdict.

Breaking: removed paths, methods, response status codes or response
properties; newly required parameters and request fields; removed enum
values; changed types; a parameter turned required.
Non-breaking: added paths, methods, responses, optional parameters or
fields, widened request enums, and removed optional parameters or request
fields.

Local ``#/...`` ``$ref`` pointers are resolved; cycles stop the descent.
A document that is not a mapping raises :class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

BREAKING = "breaking"
NON_BREAKING = "non-breaking"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference; sorts by location, then kind."""

    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if not c.breaking)


def _resolve(doc: Mapping[str, Any], node: Any) -> Mapping[str, Any]:
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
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
        self.base, self.cand = base, cand
        self.changes: list[Change] = []

    def add(self, loc: str, kind: str, breaking: bool, msg: str) -> None:
        self.changes.append(Change(loc, kind, BREAKING if breaking else NON_BREAKING, msg))

    def run(self) -> None:
        bp = self.base.get("paths") or {}
        cp = self.cand.get("paths") or {}
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(path, "path-removed", True, f"path {path} removed")
            elif path not in bp:
                self.add(path, "path-added", False, f"path {path} added")
            else:
                self.path_item(path, bp[path], cp[path])

    def path_item(self, path: str, b: Any, c: Any) -> None:
        b, c = _resolve(self.base, b), _resolve(self.cand, c)
        for m in HTTP_METHODS:
            loc = f"{m.upper()} {path}"
            if m in b and m not in c:
                self.add(loc, "method-removed", True, f"method {m.upper()} removed")
            elif m in c and m not in b:
                self.add(loc, "method-added", False, f"method {m.upper()} added")
            elif m in b:
                ob, oc = _resolve(self.base, b[m]), _resolve(self.cand, c[m])
                bparams = list(b.get("parameters") or []) + list(ob.get("parameters") or [])
                cparams = list(c.get("parameters") or []) + list(oc.get("parameters") or [])
                self.operation(loc, ob, oc, bparams, cparams)

    @staticmethod
    def params(doc: Mapping[str, Any], items: list[Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
        out: dict[tuple[str, str], Mapping[str, Any]] = {}
        for item in items:
            p = _resolve(doc, item)
            if "name" in p:
                out[(str(p.get("in", "")), str(p["name"]))] = p
        return out

    def operation(self, loc: str, b: Mapping, c: Mapping, bparams: list, cparams: list) -> None:
        bpm, cpm = self.params(self.base, bparams), self.params(self.cand, cparams)
        for key in sorted(set(bpm) | set(cpm)):
            ploc = f"{loc} param {key[0]}:{key[1]}"
            if key not in cpm:
                self.add(ploc, "param-removed", False, "parameter removed")
            elif key not in bpm:
                req = bool(cpm[key].get("required"))
                self.add(ploc, "param-added", req,
                         "required parameter added" if req else "optional parameter added")
            else:
                if cpm[key].get("required") and not bpm[key].get("required"):
                    self.add(ploc, "param-required", True, "parameter became required")
                elif bpm[key].get("required") and not cpm[key].get("required"):
                    self.add(ploc, "param-optional", False, "parameter became optional")
                self.schema(ploc, _resolve(self.base, bpm[key].get("schema")),
                            _resolve(self.cand, cpm[key].get("schema")), True)
        self.body(loc, b, c)
        self.responses(loc, b, c)

    @staticmethod
    def media(doc: Mapping, holder: Mapping) -> dict[str, Mapping]:
        content = _resolve(doc, holder).get("content") or {}
        return {k: _resolve(doc, _resolve(doc, v).get("schema")) for k, v in content.items()}

    def media_diff(self, loc: str, bm: dict, cm: dict, request: bool) -> None:
        for mt in sorted(set(bm) | set(cm)):
            if mt not in cm:
                self.add(f"{loc} {mt}", "media-type-removed", True, f"media type {mt} removed")
            elif mt not in bm:
                self.add(f"{loc} {mt}", "media-type-added", False, f"media type {mt} added")
            else:
                self.schema(f"{loc} {mt}", bm[mt], cm[mt], request)

    def body(self, loc: str, b: Mapping, c: Mapping) -> None:
        bb = _resolve(self.base, b.get("requestBody"))
        cb = _resolve(self.cand, c.get("requestBody"))
        bloc = f"{loc} request"
        if bb and not cb:
            self.add(bloc, "request-body-removed", False, "request body removed")
            return
        if cb and not bb:
            req = bool(cb.get("required"))
            self.add(bloc, "request-body-added", req,
                     "required request body added" if req else "optional request body added")
            return
        if cb.get("required") and not bb.get("required"):
            self.add(bloc, "request-body-required", True, "request body became required")
        self.media_diff(bloc, self.media(self.base, bb), self.media(self.cand, cb), True)

    def responses(self, loc: str, b: Mapping, c: Mapping) -> None:
        br = {str(k): v for k, v in (b.get("responses") or {}).items()}
        cr = {str(k): v for k, v in (c.get("responses") or {}).items()}
        for code in sorted(set(br) | set(cr)):
            rloc = f"{loc} response {code}"
            if code not in cr:
                self.add(rloc, "response-removed", True, f"response {code} removed")
            elif code not in br:
                self.add(rloc, "response-added", False, f"response {code} added")
            else:
                self.media_diff(rloc, self.media(self.base, br[code]),
                                self.media(self.cand, cr[code]), False)

    def schema(self, loc: str, b: Mapping, c: Mapping, request: bool, depth: int = 0) -> None:
        if depth > 20:
            return
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(loc, "type-changed", True, f"type changed from {bt} to {ct}")
            return
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            removed = [v for v in be if v not in ce]
            added = [v for v in ce if v not in be]
            if removed:
                self.add(loc, "enum-narrowed", True,
                         "enum values removed: " + ", ".join(sorted(map(repr, removed))))
            if added:
                self.add(loc, "enum-widened", not request,
                         "enum values added: " + ", ".join(sorted(map(repr, added))))
        elif isinstance(ce, list) and be is None:
            self.add(loc, "enum-narrowed", True, "enum constraint added")
        bp, cp = b.get("properties") or {}, c.get("properties") or {}
        breq = set(b.get("required") or [])
        creq = set(c.get("required") or [])
        for name in sorted(set(bp) | set(cp)):
            ploc = f"{loc}.{name}"
            if name not in cp:
                self.add(ploc, "property-removed", not request,
                         "request property removed" if request else "response property removed")
            elif name not in bp:
                req = request and name in creq
                self.add(ploc, "property-added", req,
                         "required property added" if req else "optional property added")
            else:
                if request and name in creq and name not in breq:
                    self.add(ploc, "property-required", True, "property became required")
                elif request and name in breq and name not in creq:
                    self.add(ploc, "property-optional", False, "property became optional")
                self.schema(ploc, _resolve(self.base, bp[name]), _resolve(self.cand, cp[name]),
                            request, depth + 1)
        if "items" in b and "items" in c:
            self.schema(f"{loc}[]", _resolve(self.base, b["items"]),
                        _resolve(self.cand, c["items"]), request, depth + 1)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    for doc in (base, candidate):
        if not isinstance(doc, Mapping):
            raise TypeError("OpenAPI documents must be mappings")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(set(differ.changes)))
    return OpenApiDiff(changes, any(c.breaking for c in changes))
