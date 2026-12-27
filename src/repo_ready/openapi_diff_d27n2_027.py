"""Compare two OpenAPI 3.x documents and classify breaking changes.

:func:`compare_openapi` diffs paths, HTTP methods, parameters, request body
schemas and response status codes/schemas.  Breaking: removed path, method or
response status, newly required parameter or request field, narrowed enum,
changed type, removed response property or removed request property.
Non-breaking: added path, method, optional parameter or field, widened enum.
Local ``$ref`` pointers are resolved.  Records are sorted deterministically.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "compare_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {m: i for i, m in enumerate(HTTP_METHODS)}
BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    """One change; ``location`` is a readable pointer inside the operation."""

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "path": self.path,
            "method": self.method,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _sort_key(c: Change):
    return (
        c.path,
        _METHOD_ORDER.get(c.method, -1) if c.method else -1,
        c.location,
        c.kind,
        c.severity,
        c.detail,
    )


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
        self.base, self.cand = base, cand
        self.changes: list[Change] = []

    def add(self, sev, kind, path, method, loc, detail="") -> None:
        self.changes.append(Change(sev, kind, path, method, loc, detail))

    def run(self) -> None:
        bp = self.base.get("paths", {})
        cp = self.cand.get("paths", {})
        if not isinstance(bp, Mapping) or not isinstance(cp, Mapping):
            raise TypeError("'paths' must be a mapping")
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(BREAKING, "path_removed", path, None, "path")
            elif path not in bp:
                self.add(NON_BREAKING, "path_added", path, None, "path")
            else:
                self.path_item(path, _resolve(self.base, bp[path]), _resolve(self.cand, cp[path]))

    def path_item(self, path, b, c) -> None:
        for m in HTTP_METHODS:
            if m in b and m not in c:
                self.add(BREAKING, "method_removed", path, m, "method")
            elif m in c and m not in b:
                self.add(NON_BREAKING, "method_added", path, m, "method")
            elif m in b and m in c:
                self.operation(path, m, b, c)

    def params(self, doc, item, op) -> dict:
        out: dict = {}
        for src in (item.get("parameters"), op.get("parameters")):
            for raw in src or []:
                p = _resolve(doc, raw)
                if isinstance(p.get("name"), str) and isinstance(p.get("in"), str):
                    out[(p["in"], p["name"])] = p
        return out

    @staticmethod
    def required(p) -> bool:
        return p.get("in") == "path" or p.get("required") is True

    def operation(self, path, m, bi, ci) -> None:
        bo = _resolve(self.base, bi[m])
        co = _resolve(self.cand, ci[m])
        bparams = self.params(self.base, bi, bo)
        cparams = self.params(self.cand, ci, co)
        for key in sorted(set(bparams) | set(cparams)):
            loc = f"parameters/{key[0]}/{key[1]}"
            if key not in cparams:
                self.add(NON_BREAKING, "parameter_removed", path, m, loc)
            elif key not in bparams:
                if self.required(cparams[key]):
                    self.add(BREAKING, "required_parameter_added", path, m, loc)
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", path, m, loc)
            else:
                if self.required(cparams[key]) and not self.required(bparams[key]):
                    self.add(BREAKING, "parameter_became_required", path, m, loc)
                bs = _resolve(self.base, bparams[key].get("schema"))
                cs = _resolve(self.cand, cparams[key].get("schema"))
                if bs or cs:
                    self.schema(path, m, loc, bs, cs, "request", ())

        self.body(path, m, bo.get("requestBody"), co.get("requestBody"), "requestBody", "request")

        br = _resolve(self.base, bo.get("responses"))
        cr = _resolve(self.cand, co.get("responses"))
        for status in sorted(set(map(str, br)) | set(map(str, cr))):
            loc = f"responses/{status}"
            if status not in {str(k) for k in cr}:
                self.add(BREAKING, "response_removed", path, m, loc)
            elif status not in {str(k) for k in br}:
                self.add(NON_BREAKING, "response_added", path, m, loc)
            else:
                self.body(path, m, _get(br, status), _get(cr, status), loc, "response")

    def body(self, path, m, b, c, loc, side) -> None:
        bb = _resolve(self.base, b)
        cb = _resolve(self.cand, c)
        if side == "request" and cb.get("required") is True and bb.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", path, m, loc)
        bcont = bb.get("content") or {}
        ccont = cb.get("content") or {}
        if not isinstance(bcont, Mapping) or not isinstance(ccont, Mapping):
            return
        for mt in sorted(set(bcont) | set(ccont)):
            mloc = f"{loc}/content/{mt}"
            if mt not in ccont:
                self.add(BREAKING, "media_type_removed", path, m, mloc)
            elif mt not in bcont:
                self.add(NON_BREAKING, "media_type_added", path, m, mloc)
            else:
                bs = _resolve(self.base, _resolve(self.base, bcont[mt]).get("schema"))
                cs = _resolve(self.cand, _resolve(self.cand, ccont[mt]).get("schema"))
                self.schema(path, m, mloc + "/schema", bs, cs, side, ())

    def schema(self, path, m, loc, b, c, side, stack) -> None:
        key = (id(b), id(c))
        if key in stack or len(stack) > 32:
            return
        stack = stack + (key,)
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(BREAKING, "type_changed", path, m, loc, f"{bt} -> {ct}")
        benum, cenum = b.get("enum"), c.get("enum")
        if isinstance(benum, list) and isinstance(cenum, list):
            removed = [v for v in benum if v not in cenum]
            added = [v for v in cenum if v not in benum]
            if removed:
                self.add(BREAKING, "enum_narrowed", path, m, loc,
                         "removed: " + ", ".join(sorted(map(repr, removed))))
            if added:
                self.add(NON_BREAKING, "enum_widened", path, m, loc,
                         "added: " + ", ".join(sorted(map(repr, added))))
        elif isinstance(cenum, list) and "enum" not in b and side == "request":
            self.add(BREAKING, "enum_narrowed", path, m, loc, "enum constraint added")

        bprops = b.get("properties") if isinstance(b.get("properties"), Mapping) else {}
        cprops = c.get("properties") if isinstance(c.get("properties"), Mapping) else {}
        breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
        creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
        for name in sorted(set(bprops) | set(cprops), key=str):
            ploc = f"{loc}/properties/{name}"
            if name not in cprops:
                kind = "response_property_removed" if side == "response" else "request_property_removed"
                self.add(BREAKING, kind, path, m, ploc)
            elif name not in bprops:
                if side == "request" and name in creq:
                    self.add(BREAKING, "required_request_field_added", path, m, ploc)
                else:
                    self.add(NON_BREAKING, "optional_field_added", path, m, ploc)
            else:
                if side == "request" and name in creq and name not in breq:
                    self.add(BREAKING, "field_became_required", path, m, ploc)
                self.schema(
                    path, m, ploc,
                    _resolve(self.base, bprops[name]), _resolve(self.cand, cprops[name]),
                    side, stack,
                )
        if side == "request":
            for name in sorted(creq - breq - set(cprops) - set(bprops), key=str):
                self.add(BREAKING, "required_request_field_added", path, m,
                         f"{loc}/properties/{name}")
        bi, ci = b.get("items"), c.get("items")
        if isinstance(bi, Mapping) and isinstance(ci, Mapping):
            self.schema(path, m, loc + "/items", _resolve(self.base, bi),
                        _resolve(self.cand, ci), side, stack)


def _get(mapping, status):
    for k, v in mapping.items():
        if str(k) == status:
            return v
    return None


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes plus the gate verdict."""
    for name, doc in (("base", base), ("candidate", candidate)):
        if not isinstance(doc, Mapping):
            raise TypeError(f"{name} must be a mapping")
    d = _Differ(base, candidate)
    d.run()
    changes = tuple(sorted(set(d.changes), key=_sort_key))
    return OpenApiDiff(changes, any(c.severity == BREAKING for c in changes))
