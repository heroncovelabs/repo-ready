"""Compare two OpenAPI 3.x documents (subset) and classify changes as breaking.

Pure standard library.  :func:`compare_openapi` walks a base and a candidate
document and returns an :class:`OpenApiDiffReport` holding one
:class:`ChangeRecord` per change, sorted deterministically.

Compared: paths, HTTP methods, parameters (``in``/``name`` identity,
``required`` flag and schema), request bodies, request schema fields,
response status codes and response schema fields.  Local ``$ref`` pointers
(``#/...``) are resolved against each document.

Breaking (``has_breaking_changes`` is true when any exists):

* endpoint removed (path or method)
* required parameter added, or an optional parameter became required
* request body added as required, or became required
* request schema field newly required (new required field or existing field
  became required)
* enum narrowed (values removed or enum introduced), in request or response
* response schema property removed
* response status code removed

Non-breaking:

* endpoint added; optional parameter added; parameter became optional
* optional request body added; request body removed
* request schema field added as optional; request schema field removed
* response status code added; response schema property added
* enum widened (values added or enum dropped)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_MAX_DEPTH = 32
_MAX_REF_HOPS = 50


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One detected change.  ``location`` is empty for endpoint-level changes."""

    path: str
    method: str
    location: str
    kind: str
    severity: str
    detail: str = ""


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: Tuple[ChangeRecord, ...]

    @property
    def breaking(self) -> Tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _resolve(node: Any, doc: Dict[str, Any]) -> Dict[str, Any]:
    """Follow local ``#/...`` references; unresolvable nodes become ``{}``."""
    hops = 0
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or hops >= _MAX_REF_HOPS:
            return {}
        target: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return {}
            target = target[part]
        node = target
        hops += 1
    return node if isinstance(node, dict) else {}


def _fmt(values: List[Any]) -> str:
    return ", ".join(sorted(json.dumps(v, sort_keys=True, default=str) for v in values))


def _required_names(schema: Dict[str, Any]) -> set:
    req = schema.get("required")
    return {r for r in req if isinstance(r, str)} if isinstance(req, list) else set()


def _is_required(param: Dict[str, Any]) -> bool:
    return param.get("required") is True or param.get("in") == "path"


def _methods(item: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {m: item[m] for m in HTTP_METHODS if isinstance(item.get(m), dict)}


def _parameters(op: Dict[str, Any], doc: Dict[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    params: Dict[Tuple[str, str], Dict[str, Any]] = {}
    raw = op.get("parameters")
    if not isinstance(raw, list):
        return params
    for item in raw:
        param = _resolve(item, doc)
        name, where = param.get("name"), param.get("in")
        if isinstance(name, str) and isinstance(where, str):
            params[(where, name)] = param
    return params


def _media_schema(obj: Any, doc: Dict[str, Any]) -> Any:
    """Return the schema of the JSON (or first sorted) media type, or ``{}``."""
    body = _resolve(obj, doc)
    content = body.get("content")
    if not isinstance(content, dict) or not content:
        return {}
    media = content.get("application/json")
    if media is None:
        media = content[sorted(content, key=str)[0]]
    if not isinstance(media, dict):
        return {}
    return media.get("schema")


class _Walker:
    """Collects change records for one operation (``method`` on ``path``)."""

    def __init__(self, bdoc: Dict[str, Any], cdoc: Dict[str, Any], path: str, method: str, out: List[ChangeRecord]):
        self.bdoc = bdoc
        self.cdoc = cdoc
        self.path = path
        self.method = method
        self.out = out

    def add(self, location: str, kind: str, severity: str, detail: str = "") -> None:
        self.out.append(ChangeRecord(self.path, self.method, location, kind, severity, detail))

    def schema(self, base: Any, cand: Any, location: str, direction: str, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            return
        base = _resolve(base, self.bdoc)
        cand = _resolve(cand, self.cdoc)

        be, ce = base.get("enum"), cand.get("enum")
        if isinstance(be, list) or isinstance(ce, list):
            if not isinstance(ce, list):
                self.add(location, "enum_widened", NON_BREAKING, "enum removed")
            elif not isinstance(be, list):
                self.add(location, "enum_narrowed", BREAKING, "enum introduced")
            else:
                removed = [v for v in be if v not in ce]
                added = [v for v in ce if v not in be]
                if removed:
                    self.add(location, "enum_narrowed", BREAKING, "removed values: " + _fmt(removed))
                if added:
                    self.add(location, "enum_widened", NON_BREAKING, "added values: " + _fmt(added))

        bprops = _mapping(base.get("properties"))
        cprops = _mapping(cand.get("properties"))
        breq = _required_names(base)
        creq = _required_names(cand)
        for name in sorted(set(bprops) | set(cprops)):
            loc = f"{location}.{name}"
            if name not in cprops:
                if direction == "response":
                    self.add(loc, "response_property_removed", BREAKING)
                else:
                    self.add(loc, "request_property_removed", NON_BREAKING)
            elif name not in bprops:
                if direction == "request" and name in creq:
                    self.add(loc, "required_field_added", BREAKING)
                else:
                    self.add(loc, "property_added", NON_BREAKING)
            else:
                if direction == "request" and name in creq and name not in breq:
                    self.add(loc, "field_became_required", BREAKING)
                self.schema(bprops[name], cprops[name], loc, direction, depth + 1)

        bitems, citems = base.get("items"), cand.get("items")
        if isinstance(bitems, dict) and isinstance(citems, dict):
            self.schema(bitems, citems, location + "[]", direction, depth + 1)

    def operation(self, bop: Dict[str, Any], cop: Dict[str, Any]) -> None:
        bparams = _parameters(bop, self.bdoc)
        cparams = _parameters(cop, self.cdoc)
        for key in sorted(set(bparams) | set(cparams)):
            loc = f"parameter[{key[0]}:{key[1]}]"
            if key not in cparams:
                self.add(loc, "parameter_removed", NON_BREAKING)
            elif key not in bparams:
                if _is_required(cparams[key]):
                    self.add(loc, "required_parameter_added", BREAKING)
                else:
                    self.add(loc, "parameter_added", NON_BREAKING)
            else:
                bp, cp = bparams[key], cparams[key]
                if _is_required(cp) and not _is_required(bp):
                    self.add(loc, "parameter_became_required", BREAKING)
                elif _is_required(bp) and not _is_required(cp):
                    self.add(loc, "parameter_became_optional", NON_BREAKING)
                self.schema(bp.get("schema"), cp.get("schema"), loc, "request")

        bbody = _resolve(bop.get("requestBody"), self.bdoc)
        cbody = _resolve(cop.get("requestBody"), self.cdoc)
        if cbody and not bbody:
            if cbody.get("required") is True:
                self.add("requestBody", "request_body_added", BREAKING)
            else:
                self.add("requestBody", "request_body_added", NON_BREAKING)
        elif bbody and not cbody:
            self.add("requestBody", "request_body_removed", NON_BREAKING)
        elif bbody and cbody:
            if cbody.get("required") is True and bbody.get("required") is not True:
                self.add("requestBody", "request_body_became_required", BREAKING)
            self.schema(
                _media_schema(bbody, self.bdoc),
                _media_schema(cbody, self.cdoc),
                "requestBody",
                "request",
            )

        bres = _mapping(bop.get("responses"))
        cres = _mapping(cop.get("responses"))
        for code in sorted(set(bres) | set(cres), key=str):
            loc = f"response[{code}]"
            if code not in cres:
                self.add(loc, "response_removed", BREAKING)
            elif code not in bres:
                self.add(loc, "response_added", NON_BREAKING)
            else:
                self.schema(
                    _media_schema(bres[code], self.bdoc),
                    _media_schema(cres[code], self.cdoc),
                    loc,
                    "response",
                )


def compare_openapi(base: Dict[str, Any], candidate: Dict[str, Any]) -> OpenApiDiffReport:
    """Compare two OpenAPI dicts and return the sorted change report.

    Raises ``TypeError`` if either argument is not a dict.
    """
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be OpenAPI documents (dict)")

    bpaths = _mapping(base.get("paths"))
    cpaths = _mapping(candidate.get("paths"))
    out: List[ChangeRecord] = []
    for path in sorted(set(bpaths) | set(cpaths)):
        bops = _methods(_mapping(bpaths.get(path)))
        cops = _methods(_mapping(cpaths.get(path)))
        for method in sorted(set(bops) | set(cops)):
            walker = _Walker(base, candidate, path, method, out)
            if method not in cops:
                walker.add("", "endpoint_removed", BREAKING)
            elif method not in bops:
                walker.add("", "endpoint_added", NON_BREAKING)
            else:
                walker.operation(bops[method], cops[method])
    return OpenApiDiffReport(changes=tuple(sorted(out)))
