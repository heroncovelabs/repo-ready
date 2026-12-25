"""Compare two OpenAPI 3.x documents and classify breaking changes.

:func:`diff_openapi` returns an :class:`OpenApiDiff` holding deterministic,
sorted :class:`Change` records and the ``has_breaking_changes`` gate verdict.
Local ``$ref`` pointers are resolved.  Covered: paths, HTTP methods,
parameters, request body schemas, response status codes and response schemas
(nested objects, array items, enums).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_field_required_added",
        "request_field_became_required",
        "enum_narrowed",
        "response_status_removed",
        "response_property_removed",
    }
)


@dataclass(frozen=True)
class Change:
    path: str
    method: str  # lower-case method, "" for path-level changes
    kind: str
    location: str  # e.g. "query:limit", "request:$.a.b", "response 200:$.id"
    breaking: bool


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _resolve(node: Any, root: Mapping[str, Any], seen: tuple[str, ...] = ()) -> Any:
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen + (ref,)
        cur: Any = root
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, Mapping) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node if isinstance(node, Mapping) else {}


def _schema_diff(
    base: Any,
    cand: Any,
    broot: Mapping[str, Any],
    croot: Mapping[str, Any],
    where: str,
    request: bool,
    out: list[tuple[str, str]],
    depth: int = 0,
) -> None:
    """Append (kind, location) tuples for differences between two schemas."""
    b = _resolve(base, broot)
    c = _resolve(cand, croot)
    if depth > 20:
        return
    benum, cenum = b.get("enum"), c.get("enum")
    if isinstance(benum, list) and isinstance(cenum, list):
        if any(v not in cenum for v in benum):
            out.append(("enum_narrowed", where))
    elif isinstance(cenum, list) and "enum" not in b and b:
        out.append(("enum_narrowed", where))
    bprops = b.get("properties") if isinstance(b.get("properties"), Mapping) else {}
    cprops = c.get("properties") if isinstance(c.get("properties"), Mapping) else {}
    breq = set(b.get("required") or []) if isinstance(b.get("required"), list) else set()
    creq = set(c.get("required") or []) if isinstance(c.get("required"), list) else set()
    for name in sorted(set(bprops) | set(cprops)):
        loc = f"{where}.{name}"
        if name in bprops and name in cprops:
            if request and name in creq and name not in breq:
                out.append(("request_field_became_required", loc))
            _schema_diff(bprops[name], cprops[name], broot, croot, loc, request, out, depth + 1)
        elif name in bprops:
            if not request:
                out.append(("response_property_removed", loc))
        else:
            if request:
                kind = "request_field_required_added" if name in creq else "request_field_optional_added"
                out.append((kind, loc))
            else:
                out.append(("response_property_added", loc))
    if "items" in b and "items" in c:
        _schema_diff(b["items"], c["items"], broot, croot, where + "[]", request, out, depth + 1)


def _params(op: Mapping[str, Any], item: Mapping[str, Any], root: Mapping[str, Any]) -> dict[str, tuple[bool, Mapping[str, Any]]]:
    result: dict[str, tuple[bool, Mapping[str, Any]]] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            p = _resolve(raw, root)
            name, loc = p.get("name"), p.get("in")
            if not isinstance(name, str) or not isinstance(loc, str):
                continue
            required = p.get("required") is True or loc == "path"
            result[f"{loc}:{name}"] = (required, p.get("schema") or {})
    return result


def _media_schemas(container: Any, root: Mapping[str, Any]) -> dict[str, Any]:
    content = _resolve(container, root).get("content")
    if not isinstance(content, Mapping):
        return {}
    return {
        str(k): (_resolve(v, root).get("schema") or {})
        for k, v in content.items()
    }


def _diff_operation(
    path: str, method: str, bop: Mapping[str, Any], cop: Mapping[str, Any],
    bitem: Mapping[str, Any], citem: Mapping[str, Any],
    broot: Mapping[str, Any], croot: Mapping[str, Any], emit: Any,
) -> None:
    bp, cp = _params(bop, bitem, broot), _params(cop, citem, croot)
    for key in sorted(cp):
        req, schema = cp[key]
        if key not in bp:
            emit(path, method, "required_parameter_added" if req else "optional_parameter_added", key)
        else:
            if req and not bp[key][0]:
                emit(path, method, "parameter_became_required", key)
            found: list[tuple[str, str]] = []
            _schema_diff(bp[key][1], schema, broot, croot, key, True, found)
            for kind, loc in found:
                if kind == "enum_narrowed":
                    emit(path, method, kind, loc)
    for key in sorted(set(bp) - set(cp)):
        emit(path, method, "parameter_removed", key)

    bmedia = _media_schemas(bop.get("requestBody"), broot)
    cmedia = _media_schemas(cop.get("requestBody"), croot)
    for media in sorted(set(bmedia) & set(cmedia)):
        found = []
        _schema_diff(bmedia[media], cmedia[media], broot, croot, "$", True, found)
        for kind, loc in found:
            emit(path, method, kind, f"request {media}:{loc}")
    brb = _resolve(bop.get("requestBody"), broot)
    crb = _resolve(cop.get("requestBody"), croot)
    if crb.get("required") is True and brb.get("required") is not True and crb:
        emit(path, method, "request_field_became_required", "request body")

    bres = bop.get("responses") if isinstance(bop.get("responses"), Mapping) else {}
    cres = cop.get("responses") if isinstance(cop.get("responses"), Mapping) else {}
    for status in sorted(set(bres) | set(cres), key=str):
        if status not in cres:
            emit(path, method, "response_status_removed", f"response {status}")
        elif status not in bres:
            emit(path, method, "response_status_added", f"response {status}")
        else:
            bm = _media_schemas(bres[status], broot)
            cm = _media_schemas(cres[status], croot)
            for media in sorted(set(bm) & set(cm)):
                found = []
                _schema_diff(bm[media], cm[media], broot, croot, "$", False, found)
                for kind, loc in found:
                    emit(path, method, kind, f"response {status} {media}:{loc}")


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes."""
    for doc in (base, candidate):
        if not isinstance(doc, Mapping):
            raise TypeError("OpenAPI documents must be mappings")
    changes: set[Change] = set()

    def emit(path: str, method: str, kind: str, location: str) -> None:
        changes.add(Change(path, method, kind, location, kind in BREAKING_KINDS))

    bpaths = base.get("paths") if isinstance(base.get("paths"), Mapping) else {}
    cpaths = candidate.get("paths") if isinstance(candidate.get("paths"), Mapping) else {}
    for path in set(bpaths) | set(cpaths):
        if path not in cpaths:
            emit(path, "", "path_removed", "")
            continue
        if path not in bpaths:
            emit(path, "", "path_added", "")
            continue
        bitem = _resolve(bpaths[path], base)
        citem = _resolve(cpaths[path], candidate)
        for method in HTTP_METHODS:
            bop, cop = bitem.get(method), citem.get(method)
            bin_, cin = isinstance(bop, Mapping), isinstance(cop, Mapping)
            if bin_ and not cin:
                emit(path, method, "operation_removed", "")
            elif cin and not bin_:
                emit(path, method, "operation_added", "")
            elif bin_ and cin:
                _diff_operation(path, method, bop, cop, bitem, citem, base, candidate, emit)

    order = {m: i for i, m in enumerate(HTTP_METHODS)}
    ordered = sorted(
        changes,
        key=lambda c: (c.path, order.get(c.method, -1), c.kind, c.location),
    )
    return OpenApiDiff(tuple(ordered), any(c.breaking for c in ordered))
