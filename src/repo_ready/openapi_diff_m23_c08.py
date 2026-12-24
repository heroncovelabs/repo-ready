"""Compare two OpenAPI 3.x documents and classify breaking / non-breaking changes.

:func:`compare_openapi` diffs paths, HTTP methods, parameters, request body
schemas (recursively) and response status codes / response schemas, and returns
an :class:`OpenApiDiff` with sorted change records and a
``has_breaking_changes`` gate verdict.

Breaking: removed path, removed method, newly required parameter, newly
required request field, narrowed request enum, changed request type, removed
response status code, removed response property.
Non-breaking: added path/method/status code, added optional parameter,
added optional request field, widened enum, added response property.

Only local ``$ref`` pointers are supported; anything else raises ValueError.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "compare_openapi"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {m: i for i, m in enumerate(HTTP_METHODS)}
_MAX_DEPTH = 32


@dataclass(frozen=True)
class Change:
    """One change record. ``breaking`` is True for breaking changes."""

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [c.to_dict() for c in self.changes],
        }


def _resolve(doc: Mapping, node: object, label: str) -> object:
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = doc
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _params(doc: Mapping, declared: object, label: str) -> dict[tuple[str, str], bool]:
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    out: dict[tuple[str, str], bool] = {}
    for entry in declared:
        p = _resolve(doc, entry, label)
        if not isinstance(p, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, loc = p.get("name"), p.get("in")
        if not isinstance(name, str) or not isinstance(loc, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        out[(loc, name)] = loc == "path" or p.get("required") is True
    return out


class _Differ:
    def __init__(self, base: Mapping, cand: Mapping) -> None:
        self.base = base
        self.cand = cand
        self.changes: list[Change] = []

    def add(self, kind: str, breaking: bool, path: str, method: str | None,
            location: str, message: str) -> None:
        self.changes.append(Change(kind, breaking, path, method, location, message))

    # -- schemas ---------------------------------------------------------
    def _schema(self, doc: Mapping, node: object, label: str) -> Mapping:
        node = _resolve(doc, node, label)
        if node is None:
            return {}
        if not isinstance(node, Mapping):
            raise ValueError(f"{label}: schema must be an object")
        return node

    def schema_diff(self, old: object, new: object, side: str, ctx: tuple,
                    where: str, depth: int = 0) -> None:
        """side is 'request' or 'response'; ctx is (path, method, label)."""
        path, method, label = ctx
        o = self._schema(self.base, old, label)
        n = self._schema(self.cand, new, label)
        if depth > _MAX_DEPTH:
            return
        ot, nt = o.get("type"), n.get("type")
        if ot is not None and nt is not None and ot != nt:
            self.add(f"{side}_type_changed", True, path, method, where,
                     f"{side} type at {where} changed from {ot!r} to {nt!r}")
            return
        if side == "request" and isinstance(o.get("enum"), list):
            if isinstance(n.get("enum"), list):
                removed = [v for v in o["enum"] if v not in n["enum"]]
                added = [v for v in n["enum"] if v not in o["enum"]]
                if removed:
                    self.add("enum_narrowed", True, path, method, where,
                             f"enum at {where} no longer allows {sorted(map(repr, removed))}")
                elif added:
                    self.add("enum_widened", False, path, method, where,
                             f"enum at {where} now also allows {sorted(map(repr, added))}")
        oprops = _mapping(o.get("properties"), f"{label} properties")
        nprops = _mapping(n.get("properties"), f"{label} properties")
        oreq = self._required(o, label)
        nreq = self._required(n, label)
        for name in sorted(oprops):
            here = f"{where}.{name}"
            if name not in nprops:
                if side == "response":
                    self.add("response_property_removed", True, path, method, here,
                             f"response property {here} was removed")
                else:
                    self.add("request_field_removed", False, path, method, here,
                             f"request field {here} was removed")
                continue
            self.schema_diff(oprops[name], nprops[name], side, ctx, here, depth + 1)
        for name in sorted(nprops):
            here = f"{where}.{name}"
            if name in oprops:
                if side == "request" and name in nreq and name not in oreq:
                    self.add("request_field_required", True, path, method, here,
                             f"request field {here} is now required")
                continue
            if side == "request":
                if name in nreq:
                    self.add("request_field_required", True, path, method, here,
                             f"new request field {here} is required")
                else:
                    self.add("request_field_added", False, path, method, here,
                             f"optional request field {here} was added")
            else:
                self.add("response_property_added", False, path, method, here,
                         f"response property {here} was added")
        if "items" in o and "items" in n:
            self.schema_diff(o["items"], n["items"], side, ctx, f"{where}[]", depth + 1)

    @staticmethod
    def _required(schema: Mapping, label: str) -> set[str]:
        req = schema.get("required")
        if req is None or isinstance(req, bool):
            return set()
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            raise ValueError(f"{label}: schema 'required' must be an array of strings")
        return set(req)

    def media_schemas(self, doc: Mapping, holder: object, label: str) -> dict[str, object]:
        holder = _resolve(doc, holder, label)
        content = _mapping(_mapping(holder, label).get("content"), f"{label} content")
        return {
            mt: _mapping(_resolve(doc, entry, label), label).get("schema")
            for mt, entry in content.items()
        }

    # -- operations ------------------------------------------------------
    def operation(self, path: str, method: str, old: Mapping, new: Mapping,
                  oshared: dict, nshared: dict) -> None:
        label = f"{method.upper()} {path}"
        op = {**oshared, **_params(self.base, old.get("parameters"), label)}
        np_ = {**nshared, **_params(self.cand, new.get("parameters"), label)}
        for (loc, name), required in sorted(np_.items()):
            here = f"{loc} parameter {name}"
            if (loc, name) not in op:
                if required:
                    self.add("required_parameter_added", True, path, method, here,
                             f"{label} now requires {here}")
                else:
                    self.add("optional_parameter_added", False, path, method, here,
                             f"{label} gained optional {here}")
            elif required and not op[(loc, name)]:
                self.add("required_parameter_added", True, path, method, here,
                         f"{label} now requires {here}")
        for (loc, name) in sorted(op):
            if (loc, name) not in np_:
                self.add("parameter_removed", False, path, method,
                         f"{loc} parameter {name}", f"{label} dropped {loc} parameter {name}")

        ctx = (path, method, label)
        obody = self.media_schemas(self.base, old.get("requestBody"), label)
        nbody = self.media_schemas(self.cand, new.get("requestBody"), label)
        for mt in sorted(obody):
            if mt in nbody and obody[mt] is not None and nbody[mt] is not None:
                self.schema_diff(obody[mt], nbody[mt], "request", ctx, f"requestBody[{mt}]")
        oresp = _mapping(old.get("responses"), f"{label} responses")
        nresp = _mapping(new.get("responses"), f"{label} responses")
        for code in sorted(map(str, oresp)):
            if code not in {str(k) for k in nresp}:
                self.add("response_removed", True, path, method, f"response {code}",
                         f"{label} no longer declares response {code}")
        ncodes = {str(k): v for k, v in nresp.items()}
        ocodes = {str(k): v for k, v in oresp.items()}
        for code in sorted(ncodes):
            if code not in ocodes:
                self.add("response_added", False, path, method, f"response {code}",
                         f"{label} now declares response {code}")
                continue
            os_ = self.media_schemas(self.base, ocodes[code], label)
            ns_ = self.media_schemas(self.cand, ncodes[code], label)
            for mt in sorted(os_):
                if mt in ns_ and os_[mt] is not None and ns_[mt] is not None:
                    self.schema_diff(os_[mt], ns_[mt], "response", ctx,
                                     f"response {code}[{mt}]")

    def run(self) -> None:
        opaths = _mapping(self.base.get("paths"), "base: 'paths'")
        npaths = _mapping(self.cand.get("paths"), "candidate: 'paths'")
        for p, item in {**opaths, **npaths}.items():
            if not isinstance(item, Mapping):
                raise ValueError(f"path item {p!r} must be an object")
        for path in sorted(opaths):
            if path not in npaths:
                self.add("path_removed", True, path, None, "", f"path {path} was removed")
                continue
            oitem, nitem = opaths[path], npaths[path]
            oshared = _params(self.base, oitem.get("parameters"), path)
            nshared = _params(self.cand, nitem.get("parameters"), path)
            for method in HTTP_METHODS:
                if method in oitem and method not in nitem:
                    self.add("method_removed", True, path, method, "",
                             f"operation {method.upper()} {path} was removed")
                elif method in oitem:
                    o, n = oitem[method], nitem[method]
                    if not isinstance(o, Mapping) or not isinstance(n, Mapping):
                        raise ValueError(f"operation {method} of {path} must be an object")
                    self.operation(path, method, o, n, oshared, nshared)
                elif method in nitem:
                    self.add("method_added", False, path, method, "",
                             f"operation {method.upper()} {path} was added")
        for path in sorted(npaths):
            if path not in opaths:
                self.add("path_added", False, path, None, "", f"path {path} was added")


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes plus the verdict."""
    for label, doc in (("base", base), ("candidate", candidate)):
        if not isinstance(doc, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(doc).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    changes = sorted(
        differ.changes,
        key=lambda c: (
            c.path,
            -1 if c.method is None else _METHOD_ORDER[c.method],
            c.location,
            c.kind,
            c.message,
        ),
    )
    return OpenApiDiff(tuple(changes), any(c.breaking for c in changes))
