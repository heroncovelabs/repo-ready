"""Compare two OpenAPI 3.x documents and classify changes as breaking or not.

:func:`diff_openapi` returns an :class:`OpenApiDiff` with sorted
:class:`Change` records and the ``has_breaking_changes`` gate verdict.

Breaking: removed path, removed operation, removed response status code,
new required parameter, newly required request field, narrowed enum,
removed response property, changed schema type.
Non-breaking: added path/operation/response code, optional parameter,
additive optional request or response fields, removed optional request field.

Only local ``#/...`` ``$ref`` pointers are resolved; others raise ValueError.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    path: str
    method: str  # "" for path-level changes
    kind: str
    location: str  # e.g. "query:limit", "request:$.a.b", "response:200:$.id"
    breaking: bool
    detail: str = ""

    def sort_key(self) -> tuple:
        order = HTTP_METHODS.index(self.method) if self.method in HTTP_METHODS else -1
        return (self.path, order, self.location, self.kind, self.detail)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple
    has_breaking_changes: bool


def _load(doc: object, name: str) -> Mapping:
    if isinstance(doc, str):
        doc = json.loads(doc)
    if not isinstance(doc, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return doc


def _resolve(root: Mapping, node: object, seen: tuple = ()) -> object:
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref: {ref!r}")
        if ref in seen:
            return {}
        seen = seen + (ref,)
        cur: object = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                raise ValueError(f"unresolvable $ref: {ref}")
            cur = cur[part]
        node = cur
    return node


def _map(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, cand: Mapping) -> None:
        self.base, self.cand = base, cand
        self.out: list[Change] = []

    def add(self, path, method, kind, location, breaking, detail="") -> None:
        self.out.append(Change(path, method, kind, location, breaking, detail))

    def run(self) -> None:
        bp = _map(self.base.get("paths"))
        cp = _map(self.cand.get("paths"))
        for path in bp:
            if path not in cp:
                self.add(path, "", "path_removed", "", True)
                continue
            self.path_item(path, _map(bp[path]), _map(cp[path]))
        for path in cp:
            if path not in bp:
                self.add(path, "", "path_added", "", False)

    def params(self, root, item, op) -> dict:
        result = {}
        for src in (item, op):
            plist = src.get("parameters")
            for p in plist if isinstance(plist, list) else []:
                p = _resolve(root, p)
                if isinstance(p, Mapping) and "name" in p:
                    result[(str(p.get("in", "")), str(p["name"]))] = p
        return result

    def path_item(self, path, bitem, citem) -> None:
        for m in HTTP_METHODS:
            if m in bitem and m not in citem:
                self.add(path, m, "operation_removed", "", True)
            elif m not in bitem and m in citem:
                self.add(path, m, "operation_added", "", False)
            elif m in bitem:
                self.operation(path, m, bitem, citem)

    def operation(self, path, m, bitem, citem) -> None:
        bop, cop = _map(bitem[m]), _map(citem[m])
        bpar = self.params(self.base, bitem, bop)
        cpar = self.params(self.cand, citem, cop)
        for key, p in cpar.items():
            req = p.get("required") is True or key[0] == "path"
            old = bpar.get(key)
            old_req = old is not None and (old.get("required") is True or key[0] == "path")
            loc = f"{key[0]}:{key[1]}"
            if req and not old_req:
                self.add(path, m, "required_parameter_added", loc, True)
            elif old is None:
                self.add(path, m, "optional_parameter_added", loc, False)
        for key in bpar:
            if key not in cpar:
                self.add(path, m, "parameter_removed", f"{key[0]}:{key[1]}", False)
        self.request(path, m, bop, cop)
        self.responses(path, m, bop, cop)

    def content_schemas(self, root, holder) -> dict:
        holder = _resolve(root, holder)
        out = {}
        for media, body in _map(_map(holder).get("content")).items():
            body = _resolve(root, body)
            out[media] = _map(body).get("schema", {})
        return out

    def request(self, path, m, bop, cop) -> None:
        bb = _resolve(self.base, bop.get("requestBody"))
        cb = _resolve(self.cand, cop.get("requestBody"))
        if not isinstance(cb, Mapping):
            return
        if not isinstance(bb, Mapping):
            if cb.get("required") is True:
                self.add(path, m, "request_body_required_added", "request", True)
            return
        if cb.get("required") is True and bb.get("required") is not True:
            self.add(path, m, "request_body_required_added", "request", True)
        bs = self.content_schemas(self.base, bb)
        cs = self.content_schemas(self.cand, cb)
        for media in bs:
            if media not in cs:
                self.add(path, m, "request_media_type_removed", f"request:{media}", True)
            else:
                self.schema(path, m, bs[media], cs[media], "request", "$", True, ())
        for media in cs:
            if media not in bs:
                self.add(path, m, "request_media_type_added", f"request:{media}", False)

    def responses(self, path, m, bop, cop) -> None:
        br = _map(bop.get("responses"))
        cr = _map(cop.get("responses"))
        for code in br:
            if str(code) not in {str(c) for c in cr}:
                self.add(path, m, "response_removed", f"response:{code}", True)
        for code in cr:
            if str(code) not in {str(c) for c in br}:
                self.add(path, m, "response_added", f"response:{code}", False)
        cmap = {str(c): v for c, v in cr.items()}
        for code, bv in br.items():
            if str(code) not in cmap:
                continue
            bs = self.content_schemas(self.base, bv)
            cs = self.content_schemas(self.cand, cmap[str(code)])
            for media in bs:
                if media not in cs:
                    self.add(path, m, "response_media_type_removed",
                             f"response:{code}:{media}", True)
                else:
                    self.schema(path, m, bs[media], cs[media],
                                f"response:{code}", "$", False, ())

    def schema(self, path, m, b, c, scope, ptr, is_req, seen) -> None:
        b = _map(_resolve(self.base, b))
        c = _map(_resolve(self.cand, c))
        key = (id(b), id(c))
        if key in seen:
            return
        seen = seen + (key,)
        loc = f"{scope}:{ptr}"
        bt, ct = b.get("type"), c.get("type")
        if bt is not None and ct is not None and bt != ct:
            self.add(path, m, "type_changed", loc, True, f"{bt} -> {ct}")
        be, ce = b.get("enum"), c.get("enum")
        if isinstance(be, list) and isinstance(ce, list):
            removed = [v for v in be if v not in ce]
            if removed:
                self.add(path, m, "enum_narrowed", loc, True,
                         "removed " + ", ".join(sorted(json.dumps(v) for v in removed)))
            elif any(v not in be for v in ce):
                self.add(path, m, "enum_widened", loc, False)
        elif isinstance(ce, list) and "enum" not in b:
            self.add(path, m, "enum_narrowed", loc, True, "enum constraint added")
        bprops, cprops = _map(b.get("properties")), _map(c.get("properties"))
        breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
        creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
        for name in sorted(bprops):
            sub = f"{ptr}.{name}"
            if name not in cprops:
                if is_req:
                    self.add(path, m, "request_property_removed", f"{scope}:{sub}", False)
                else:
                    self.add(path, m, "response_property_removed", f"{scope}:{sub}", True)
                continue
            self.schema(path, m, bprops[name], cprops[name], scope, sub, is_req, seen)
        for name in sorted(cprops):
            if name in bprops:
                continue
            sub = f"{ptr}.{name}"
            if is_req and name in creq:
                self.add(path, m, "required_field_added", f"{scope}:{sub}", True)
            else:
                self.add(path, m, "optional_field_added", f"{scope}:{sub}", False)
        if is_req:
            for name in sorted(creq - breq):
                if name in bprops:
                    self.add(path, m, "required_field_added", f"{scope}:{ptr}.{name}", True)
        bi, ci = b.get("items"), c.get("items")
        if isinstance(bi, Mapping) and isinstance(ci, Mapping):
            self.schema(path, m, bi, ci, scope, ptr + "[]", is_req, seen)


def diff_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` (dicts or JSON text)."""
    differ = _Differ(_load(base, "base"), _load(candidate, "candidate"))
    differ.run()
    changes = tuple(sorted(differ.out, key=Change.sort_key))
    return OpenApiDiff(changes, any(ch.breaking for ch in changes))
