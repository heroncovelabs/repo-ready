"""Compare two OpenAPI 3.x documents and classify the changes.

Pure standard library.  :func:`diff_openapi` compares a base and a candidate
document (plain dicts) across paths, HTTP methods, parameters, request body
schemas and response status codes, and returns an :class:`OpenApiDiff` with
deterministic, sorted :class:`Change` records and a ``has_breaking_changes``
gate verdict.

Breaking: removed paths, methods or response status codes; parameters or
request fields that became required; narrowed enums; changed types; removed
response properties.  Non-breaking: everything additive or relaxing, such as
new optional parameters or fields, new paths, methods, status codes, response
properties and widened enums.

Local ``$ref`` pointers (``#/...``) are resolved; cycles are cut off.
Non-mapping input raises :class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

BREAKING = "breaking"
NON_BREAKING = "non-breaking"
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One detected difference; sorts by location, then kind."""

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

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.breaking for c in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [
                {
                    "location": c.location,
                    "kind": c.kind,
                    "severity": c.severity,
                    "message": c.message,
                }
                for c in self.changes
            ],
        }


def _resolve(node: Any, root: Mapping[str, Any]) -> Mapping[str, Any]:
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                return {}
            target = target[part]
        node = target
    return node if isinstance(node, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping[str, Any], cand: Mapping[str, Any]) -> None:
        self.base = base
        self.cand = cand
        self.changes: set[Change] = set()

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.add(Change(location, kind, severity, message))

    def run(self) -> OpenApiDiff:
        bp = self.base.get("paths") or {}
        cp = self.cand.get("paths") or {}
        for path in sorted(set(bp) | set(cp)):
            if path not in cp:
                self.add(path, "path-removed", BREAKING, f"path {path} was removed")
            elif path not in bp:
                self.add(path, "path-added", NON_BREAKING, f"path {path} was added")
            else:
                self.path(path, _resolve(bp[path], self.base), _resolve(cp[path], self.cand))
        return OpenApiDiff(tuple(sorted(self.changes)))

    def path(self, path: str, b: Mapping[str, Any], c: Mapping[str, Any]) -> None:
        bm = {m for m in HTTP_METHODS if m in b}
        cm = {m for m in HTTP_METHODS if m in c}
        for m in sorted(bm | cm):
            loc = f"{m.upper()} {path}"
            if m not in cm:
                self.add(loc, "method-removed", BREAKING, f"{loc} was removed")
            elif m not in bm:
                self.add(loc, "method-added", NON_BREAKING, f"{loc} was added")
            else:
                self.operation(loc, b, c, m)

    @staticmethod
    def _params(raw: Any, root: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
        out: dict[tuple[str, str], Mapping[str, Any]] = {}
        for item in raw if isinstance(raw, list) else []:
            p = _resolve(item, root)
            if p.get("name") is not None:
                out[(str(p["name"]), str(p.get("in", "query")))] = p
        return out

    def operation(
        self, loc: str, bpath: Mapping[str, Any], cpath: Mapping[str, Any], m: str
    ) -> None:
        bop = _resolve(bpath[m], self.base)
        cop = _resolve(cpath[m], self.cand)
        bparams = self._params(bpath.get("parameters"), self.base)
        bparams.update(self._params(bop.get("parameters"), self.base))
        cparams = self._params(cpath.get("parameters"), self.cand)
        cparams.update(self._params(cop.get("parameters"), self.cand))
        for key in sorted(set(bparams) | set(cparams)):
            name, where = key
            ploc = f"{loc} parameter {where}:{name}"
            if key not in cparams:
                self.add(ploc, "parameter-removed", NON_BREAKING, f"{ploc} was removed")
            elif key not in bparams:
                if cparams[key].get("required"):
                    self.add(
                        ploc, "required-parameter-added", BREAKING, f"{ploc} was added as required"
                    )
                else:
                    self.add(
                        ploc, "parameter-added", NON_BREAKING, f"{ploc} was added as optional"
                    )
            else:
                br = bool(bparams[key].get("required"))
                cr = bool(cparams[key].get("required"))
                if cr and not br:
                    self.add(ploc, "parameter-now-required", BREAKING, f"{ploc} became required")
                elif br and not cr:
                    self.add(
                        ploc, "parameter-now-optional", NON_BREAKING, f"{ploc} became optional"
                    )
                self.schema(
                    f"{ploc} schema",
                    bparams[key].get("schema"),
                    cparams[key].get("schema"),
                    "request",
                )
        self.body(loc, bop, cop)
        self.responses(loc, bop, cop)

    def body(self, loc: str, bop: Mapping[str, Any], cop: Mapping[str, Any]) -> None:
        bb = _resolve(bop.get("requestBody"), self.base)
        cb = _resolve(cop.get("requestBody"), self.cand)
        bloc = f"{loc} request body"
        if not bb and cb:
            if cb.get("required"):
                self.add(
                    bloc, "required-request-body-added", BREAKING, f"{bloc} was added as required"
                )
            else:
                self.add(
                    bloc, "request-body-added", NON_BREAKING, f"{bloc} was added as optional"
                )
            return
        if bb and not cb:
            self.add(bloc, "request-body-removed", NON_BREAKING, f"{bloc} was removed")
            return
        if not bb:
            return
        if cb.get("required") and not bb.get("required"):
            self.add(bloc, "request-body-now-required", BREAKING, f"{bloc} became required")
        self.content(bloc, bb, cb, "request")

    def content(self, loc: str, b: Mapping[str, Any], c: Mapping[str, Any], role: str) -> None:
        bc = b.get("content") or {}
        cc = c.get("content") or {}
        for mt in sorted(set(bc) | set(cc)):
            mloc = f"{loc} [{mt}]"
            if mt not in cc:
                self.add(mloc, "media-type-removed", BREAKING, f"{mloc} was removed")
            elif mt not in bc:
                self.add(mloc, "media-type-added", NON_BREAKING, f"{mloc} was added")
            else:
                self.schema(
                    mloc,
                    _resolve(bc[mt], self.base).get("schema"),
                    _resolve(cc[mt], self.cand).get("schema"),
                    role,
                )

    def responses(self, loc: str, bop: Mapping[str, Any], cop: Mapping[str, Any]) -> None:
        br = {str(k): v for k, v in (bop.get("responses") or {}).items()}
        cr = {str(k): v for k, v in (cop.get("responses") or {}).items()}
        for code in sorted(set(br) | set(cr)):
            rloc = f"{loc} response {code}"
            if code not in cr:
                self.add(rloc, "response-removed", BREAKING, f"{rloc} was removed")
            elif code not in br:
                self.add(rloc, "response-added", NON_BREAKING, f"{rloc} was added")
            else:
                self.content(
                    rloc, _resolve(br[code], self.base), _resolve(cr[code], self.cand), "response"
                )

    def schema(self, loc: str, b: Any, c: Any, role: str, depth: int = 0) -> None:
        if b is None or c is None or depth > 32:
            return
        b = _resolve(b, self.base)
        c = _resolve(c, self.cand)
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(loc, "type-changed", BREAKING, f"{loc} type changed from {bt} to {ct}")
            return
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            removed = sorted(repr(v) for v in be if v not in ce)
            added = sorted(repr(v) for v in ce if v not in be)
            if removed:
                self.add(loc, "enum-narrowed", BREAKING, f"{loc} enum lost values {removed}")
            if added:
                self.add(loc, "enum-widened", NON_BREAKING, f"{loc} enum gained values {added}")
        elif isinstance(ce, list) and be is None:
            self.add(loc, "enum-narrowed", BREAKING, f"{loc} was restricted to an enum")
        bprops = b.get("properties") or {}
        cprops = c.get("properties") or {}
        breq = set(b.get("required") or [])
        creq = set(c.get("required") or [])
        for name in sorted(set(bprops) | set(cprops)):
            ploc = f"{loc}.{name}"
            if name not in cprops:
                where = "response" if role == "response" else "request"
                sev = BREAKING if role == "response" else NON_BREAKING
                self.add(ploc, "property-removed", sev, f"{ploc} was removed from the {where}")
            elif name not in bprops:
                if role == "request" and name in creq:
                    self.add(ploc, "required-field-added", BREAKING, f"{ploc} was added as required")
                else:
                    self.add(ploc, "property-added", NON_BREAKING, f"{ploc} was added")
            else:
                if role == "request" and name in creq and name not in breq:
                    self.add(ploc, "field-now-required", BREAKING, f"{ploc} became required")
                self.schema(ploc, bprops[name], cprops[name], role, depth + 1)
        if "items" in b and "items" in c:
            self.schema(f"{loc}[]", b["items"], c["items"], role, depth + 1)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    for doc in (base, candidate):
        if not isinstance(doc, Mapping):
            raise TypeError("OpenAPI documents must be mappings")
    return _Differ(base, candidate).run()
