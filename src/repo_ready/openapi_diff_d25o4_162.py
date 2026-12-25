"""Compare two OpenAPI 3.x documents (a subset) and classify API changes.

Pure standard library.  :func:`compare_openapi` takes the *base* and
*candidate* documents as dicts and returns an :class:`OpenApiDiff` holding
sorted, deterministic :class:`Change` records and a ``has_breaking_changes``
gate verdict.

Covered: paths, HTTP methods, parameters, request bodies, response status
codes and schemas, including nested objects, array items and local ``#/...``
``$ref`` targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.to_dict() for c in self.changes],
        }


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _dict_list(value: Any) -> list:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _str_set(value: Any) -> set:
    return {v for v in value if isinstance(v, str)} if isinstance(value, list) else set()


def _lookup(mapping: dict, code: str) -> Any:
    for key, value in mapping.items():
        if str(key) == code:
            return value
    return None


class _Differ:
    def __init__(self, base: dict, cand: dict) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[Change] = []

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            Change(location, kind, BREAKING if breaking else NON_BREAKING, message)
        )

    def resolve(self, doc: dict, node: Any) -> Any:
        seen: set = set()
        while isinstance(node, dict) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if ref in seen or not ref.startswith("#/"):
                return {}
            seen.add(ref)
            target: Any = doc
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, dict) or part not in target:
                    return {}
                target = target[part]
            node = target
        return node

    def run(self) -> None:
        bp = _dict(self.base.get("paths"))
        cp = _dict(self.cand.get("paths"))
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(path, "endpoint-removed", True, f"path {path} removed")
            elif path not in bp:
                self.add(path, "endpoint-added", False, f"path {path} added")
            else:
                self.path_item(path, bp[path], cp[path])

    def path_item(self, path: str, b: Any, c: Any) -> None:
        b = _dict(self.resolve(self.base, b))
        c = _dict(self.resolve(self.cand, c))
        for method in HTTP_METHODS:
            loc = f"{method.upper()} {path}"
            if method in b and method not in c:
                self.add(loc, "method-removed", True, f"method {method.upper()} removed")
            elif method in c and method not in b:
                self.add(loc, "method-added", False, f"method {method.upper()} added")
            elif method in b:
                self.operation(
                    loc,
                    _dict(b[method]),
                    _dict(c[method]),
                    _dict_list(b.get("parameters")),
                    _dict_list(c.get("parameters")),
                )

    def params(self, doc: dict, shared: list, own: list) -> dict:
        out: dict = {}
        for p in shared + own:  # operation-level overrides path-level
            p = _dict(self.resolve(doc, p))
            if "name" in p and "in" in p:
                out[(str(p["in"]), str(p["name"]))] = p
        return out

    def operation(self, loc: str, b: dict, c: dict, bshared: list, cshared: list) -> None:
        bp = self.params(self.base, bshared, _dict_list(b.get("parameters")))
        cp = self.params(self.cand, cshared, _dict_list(c.get("parameters")))
        for key in sorted(set(bp) | set(cp)):
            where, name = key
            ploc = f"{loc} parameter {where}:{name}"
            if key not in cp:
                self.add(ploc, "parameter-removed", True, f"parameter {name} removed")
            elif key not in bp:
                req = bool(cp[key].get("required"))
                self.add(
                    ploc,
                    "required-parameter-added" if req else "optional-parameter-added",
                    req,
                    f"{'required' if req else 'optional'} parameter {name} added",
                )
            else:
                was, now = bool(bp[key].get("required")), bool(cp[key].get("required"))
                if now and not was:
                    self.add(ploc, "parameter-now-required", True,
                             f"parameter {name} became required")
                elif was and not now:
                    self.add(ploc, "parameter-now-optional", False,
                             f"parameter {name} became optional")
                self.schema(ploc, bp[key].get("schema"), cp[key].get("schema"),
                            "request", "", (), ())
        self.request_body(loc, b, c)
        self.responses(loc, b, c)

    def request_body(self, loc: str, b: dict, c: dict) -> None:
        bb = _dict(self.resolve(self.base, b.get("requestBody")))
        cb = _dict(self.resolve(self.cand, c.get("requestBody")))
        rloc = f"{loc} requestBody"
        if not bb and not cb:
            return
        if not bb:
            req = bool(cb.get("required"))
            self.add(rloc, "request-body-added", req,
                     f"{'required' if req else 'optional'} request body added")
            return
        if not cb:
            self.add(rloc, "request-body-removed", False, "request body removed")
            return
        if cb.get("required") and not bb.get("required"):
            self.add(rloc, "request-body-now-required", True, "request body became required")
        self.content(rloc, bb, cb, "request")

    def content(self, loc: str, b: dict, c: dict, side: str) -> None:
        bc, cc = _dict(b.get("content")), _dict(c.get("content"))
        for mt in sorted(set(bc) | set(cc)):
            mloc = f"{loc} {mt}"
            if mt not in cc:
                self.add(mloc, "media-type-removed", True, f"{side} media type {mt} removed")
            elif mt not in bc:
                self.add(mloc, "media-type-added", False, f"{side} media type {mt} added")
            else:
                self.schema(mloc, _dict(bc[mt]).get("schema"), _dict(cc[mt]).get("schema"),
                            side, "", (), ())

    def responses(self, loc: str, b: dict, c: dict) -> None:
        br, cr = _dict(b.get("responses")), _dict(c.get("responses"))
        for code in sorted(set(map(str, br)) | set(map(str, cr))):
            rloc = f"{loc} response {code}"
            bk, ck = _lookup(br, code), _lookup(cr, code)
            if bk is None:
                self.add(rloc, "response-added", False, f"response {code} added")
            elif ck is None:
                self.add(rloc, "response-removed", True, f"response {code} removed")
            else:
                self.content(rloc, _dict(self.resolve(self.base, bk)),
                             _dict(self.resolve(self.cand, ck)), "response")

    def schema(self, loc: str, b: Any, c: Any, side: str, path: str,
               bseen: tuple, cseen: tuple) -> None:
        if b is None and c is None:
            return
        if isinstance(b, dict) and isinstance(b.get("$ref"), str):
            if b["$ref"] in bseen:
                return
            bseen += (b["$ref"],)
        if isinstance(c, dict) and isinstance(c.get("$ref"), str):
            if c["$ref"] in cseen:
                return
            cseen += (c["$ref"],)
        b = _dict(self.resolve(self.base, b))
        c = _dict(self.resolve(self.cand, c))
        sloc = f"{loc} body{path}" if path else loc

        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(sloc, "type-changed", True, f"type changed from {bt} to {ct}")
            return

        self.enums(sloc, b, c, side)

        bprops, cprops = _dict(b.get("properties")), _dict(c.get("properties"))
        breq, creq = _str_set(b.get("required")), _str_set(c.get("required"))
        for name in sorted(set(bprops) | set(cprops)):
            sub = f"{path}.{name}"
            ploc = f"{loc} body{sub}"
            if name not in cprops:
                if side == "response":
                    self.add(ploc, "response-property-removed", True,
                             f"response property {name} removed")
                else:
                    self.add(ploc, "request-property-removed", False,
                             f"request property {name} removed")
            elif name not in bprops:
                if side == "request" and name in creq:
                    self.add(ploc, "required-request-field-added", True,
                             f"required request field {name} added")
                else:
                    self.add(ploc, "optional-field-added", False,
                             f"optional {side} field {name} added")
            else:
                if side == "request" and name in creq and name not in breq:
                    self.add(ploc, "request-field-now-required", True,
                             f"request field {name} became required")
                elif side == "request" and name in breq and name not in creq:
                    self.add(ploc, "request-field-now-optional", False,
                             f"request field {name} became optional")
                elif side == "response" and name in breq and name not in creq:
                    self.add(ploc, "response-field-now-optional", True,
                             f"response field {name} no longer guaranteed")
                self.schema(loc, bprops[name], cprops[name], side, sub, bseen, cseen)

        if "items" in b and "items" in c:
            self.schema(loc, b["items"], c["items"], side, f"{path}[]", bseen, cseen)

    def enums(self, loc: str, b: dict, c: dict, side: str) -> None:
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            bs, cs = {repr(v) for v in be}, {repr(v) for v in ce}
            removed, added = sorted(bs - cs), sorted(cs - bs)
            if side == "request":
                if removed:
                    self.add(loc, "enum-narrowed", True,
                             f"enum values removed: {', '.join(removed)}")
                if added:
                    self.add(loc, "enum-widened", False,
                             f"enum values added: {', '.join(added)}")
            else:
                if added:
                    self.add(loc, "response-enum-widened", True,
                             f"response enum values added: {', '.join(added)}")
                if removed:
                    self.add(loc, "response-enum-narrowed", False,
                             f"response enum values removed: {', '.join(removed)}")
        elif side == "request":
            if isinstance(be, list) and ce is None:
                self.add(loc, "enum-widened", False, "enum constraint removed")
            elif be is None and isinstance(ce, list):
                self.add(loc, "enum-narrowed", True, "enum constraint added")


def compare_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Diff two OpenAPI documents; changes are sorted and de-duplicated."""
    differ = _Differ(_dict(base), _dict(candidate))
    differ.run()
    changes = tuple(sorted(set(differ.changes)))
    return OpenApiDiff(changes, any(c.breaking for c in changes))
