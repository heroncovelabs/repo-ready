"""Compare two OpenAPI 3.x documents and classify API changes.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document (plain dicts) across paths, HTTP methods, parameters, request body
schemas and response status codes, and returns an :class:`OpenApiDiff` with
deterministically sorted :class:`Change` records and a
``has_breaking_changes`` verdict.

Breaking: removed paths, methods, parameters or response codes; newly
required parameters, request fields or request bodies; narrowed request
enums or changed types; removed response properties.  Non-breaking:
additions, optional fields and widened request enums.  Local ``#/...``
``$ref`` pointers are resolved against their own document.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BREAKING = "breaking"
NON_BREAKING = "non-breaking"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_MAX_DEPTH = 32


@dataclass(frozen=True)
class Change:
    """One detected difference."""

    severity: str
    kind: str
    location: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "location": self.location,
            "message": self.message,
        }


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

    def as_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.as_dict() for c in self.changes],
        }


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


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
    return _dict(node)


def _flatten(doc: dict, schema: Any, depth: int = 0) -> dict:
    s = _resolve(doc, schema)
    parts = _list(s.get("allOf"))
    if not parts or depth > _MAX_DEPTH:
        return s
    merged = {k: v for k, v in s.items() if k != "allOf"}
    props = dict(_dict(merged.get("properties")))
    req = list(_list(merged.get("required")))
    for part in parts:
        part = _flatten(doc, part, depth + 1)
        props.update(_dict(part.get("properties")))
        req += _list(part.get("required"))
        for k, v in part.items():
            if k not in ("properties", "required"):
                merged.setdefault(k, v)
    merged["properties"] = props
    merged["required"] = req
    return merged


def _body_schema(doc: dict, body: Any) -> dict | None:
    content = _dict(_resolve(doc, body).get("content"))
    for mt in sorted(content):
        if mt == "application/json" or mt.endswith("+json"):
            return _resolve(doc, _dict(content[mt]).get("schema"))
    for mt in sorted(content):
        if "schema" in _dict(content[mt]):
            return _resolve(doc, content[mt]["schema"])
    return None


class _Differ:
    def __init__(self, base: dict, cand: dict) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[Change] = []

    def add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(Change(severity, kind, location, message))

    def run(self) -> None:
        bp = _dict(self.base.get("paths"))
        cp = _dict(self.cand.get("paths"))
        for path in sorted(set(bp) | set(cp), key=str):
            if path not in cp:
                self.add(BREAKING, "path-removed", path, f"path {path} removed")
            elif path not in bp:
                self.add(NON_BREAKING, "path-added", path, f"path {path} added")
            else:
                self.path(path, _resolve(self.base, bp[path]), _resolve(self.cand, cp[path]))

    def path(self, path: str, b: dict, c: dict) -> None:
        for method in HTTP_METHODS:
            loc = f"{method.upper()} {path}"
            if method in b and method not in c:
                self.add(BREAKING, "method-removed", loc, f"{loc} removed")
            elif method in c and method not in b:
                self.add(NON_BREAKING, "method-added", loc, f"{loc} added")
            elif method in b:
                bo, co = _dict(b[method]), _dict(c[method])
                self.params(loc, self.collect(self.base, b, bo), self.collect(self.cand, c, co))
                self.request(loc, bo, co)
                self.responses(loc, bo, co)

    @staticmethod
    def collect(doc: dict, item: dict, op: dict) -> dict:
        out: dict = {}
        for src in (item.get("parameters"), op.get("parameters")):
            for p in _list(src):
                p = _resolve(doc, p)
                if "name" in p:
                    out[(str(p.get("in", "query")), str(p["name"]))] = p
        return out

    def params(self, loc: str, bp: dict, cp: dict) -> None:
        for key in sorted(set(bp) | set(cp)):
            where, name = key
            ploc = f"{loc} parameter {where}:{name}"
            if key not in cp:
                self.add(BREAKING, "parameter-removed", ploc, f"{ploc} removed")
            elif key not in bp:
                if cp[key].get("required") or where == "path":
                    self.add(BREAKING, "required-parameter-added", ploc, f"new required {ploc}")
                else:
                    self.add(NON_BREAKING, "optional-parameter-added", ploc, f"new optional {ploc}")
            else:
                if cp[key].get("required") and not bp[key].get("required"):
                    self.add(BREAKING, "parameter-now-required", ploc, f"{ploc} is now required")
                elif bp[key].get("required") and not cp[key].get("required"):
                    self.add(NON_BREAKING, "parameter-now-optional", ploc, f"{ploc} is now optional")
                self.schema(ploc, bp[key].get("schema"), cp[key].get("schema"), "request")

    def request(self, loc: str, bo: dict, co: dict) -> None:
        bb = _resolve(self.base, bo.get("requestBody"))
        cb = _resolve(self.cand, co.get("requestBody"))
        rloc = f"{loc} requestBody"
        if bb and not cb:
            self.add(NON_BREAKING, "request-body-removed", rloc, f"{rloc} removed")
        elif cb and not bb:
            if cb.get("required"):
                self.add(BREAKING, "request-body-required", rloc, f"{rloc} added and required")
            else:
                self.add(NON_BREAKING, "request-body-added", rloc, f"optional {rloc} added")
        elif bb:
            if cb.get("required") and not bb.get("required"):
                self.add(BREAKING, "request-body-required", rloc, f"{rloc} is now required")
            bs = _body_schema(self.base, bb)
            cs = _body_schema(self.cand, cb)
            if bs is not None and cs is not None:
                self.schema(rloc, bs, cs, "request")

    def responses(self, loc: str, bo: dict, co: dict) -> None:
        br = _dict(bo.get("responses"))
        cr = _dict(co.get("responses"))
        for code in sorted(set(br) | set(cr), key=str):
            rloc = f"{loc} response {code}"
            if code not in cr:
                self.add(BREAKING, "response-removed", rloc, f"{rloc} removed")
            elif code not in br:
                self.add(NON_BREAKING, "response-added", rloc, f"{rloc} added")
            else:
                bs = _body_schema(self.base, br[code])
                cs = _body_schema(self.cand, cr[code])
                if bs is not None and cs is not None:
                    self.schema(rloc, bs, cs, "response")

    def schema(self, loc: str, b: Any, c: Any, direction: str, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            return
        b = _flatten(self.base, b)
        c = _flatten(self.cand, c)
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and bt != ct:
            self.add(BREAKING, "type-changed", loc, f"{loc} type {bt} -> {ct}")
            return
        self.enums(loc, b.get("enum"), c.get("enum"), direction)
        bp, cp = _dict(b.get("properties")), _dict(c.get("properties"))
        breq, creq = set(map(str, _list(b.get("required")))), set(map(str, _list(c.get("required"))))
        for name in sorted(set(bp) | set(cp), key=str):
            ploc = f"{loc}.{name}"
            if name in bp and name not in cp:
                if direction == "response":
                    self.add(BREAKING, "response-property-removed", ploc,
                             f"response property {ploc} removed")
                else:
                    self.add(NON_BREAKING, "request-field-removed", ploc,
                             f"request field {ploc} removed")
            elif name in cp and name not in bp:
                if direction == "request" and name in creq:
                    self.add(BREAKING, "required-field-added", ploc,
                             f"new required request field {ploc}")
                else:
                    self.add(NON_BREAKING, "optional-field-added", ploc,
                             f"new optional field {ploc}")
            else:
                if direction == "request" and name in creq and name not in breq:
                    self.add(BREAKING, "field-now-required", ploc,
                             f"request field {ploc} is now required")
                self.schema(ploc, bp[name], cp[name], direction, depth + 1)
        if isinstance(b.get("items"), dict) and isinstance(c.get("items"), dict):
            self.schema(f"{loc}[]", b["items"], c["items"], direction, depth + 1)

    def enums(self, loc: str, benum: Any, cenum: Any, direction: str) -> None:
        if direction != "request":
            return
        if isinstance(benum, list) and isinstance(cenum, list):
            bset = {repr(v) for v in benum}
            cset = {repr(v) for v in cenum}
            gone = sorted(str(v) for v in benum if repr(v) not in cset)
            new = sorted(str(v) for v in cenum if repr(v) not in bset)
            if gone:
                self.add(BREAKING, "enum-narrowed", loc, f"{loc} enum narrowed, removed {gone}")
            if new:
                self.add(NON_BREAKING, "enum-widened", loc, f"{loc} enum widened, added {new}")
        elif isinstance(cenum, list):
            self.add(BREAKING, "enum-narrowed", loc, f"{loc} enum constraint added")
        elif isinstance(benum, list):
            self.add(NON_BREAKING, "enum-widened", loc, f"{loc} enum constraint removed")


def diff_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare two OpenAPI documents; return sorted changes and a verdict."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be dicts")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(
        sorted(set(differ.changes), key=lambda c: (c.location, c.kind, c.severity, c.message))
    )
    return OpenApiDiff(changes, any(c.severity == BREAKING for c in changes))
