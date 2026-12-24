"""Compare two OpenAPI 3.x dicts and classify breaking vs non-breaking changes.

Pure standard library.  :func:`diff_openapi` returns an :class:`OpenApiDiff`
whose ``changes`` are sorted :class:`Change` records and whose
``has_breaking_changes`` is the gate verdict.

Breaking: removed path/operation/response status, new required parameter,
optional parameter that became required, new required request field, request
field that became required, narrowed enum, removed response property.
Everything else (additions of optional things, removed parameters, widened
enums, ...) is non-breaking.  Local ``$ref`` pointers are resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Change", "OpenApiDiff", "diff_openapi", "HTTP_METHODS"]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    path: str
    method: str  # lower-case method, "" for path-level changes
    kind: str
    location: str  # e.g. "query.limit", "request.address.zip", "response.200"
    breaking: bool
    detail: str = ""

    def sort_key(self) -> tuple[str, str, str, str, int]:
        return (self.path, self.method, self.location, self.kind, int(self.breaking))


@dataclass(frozen=True)
class OpenApiDiff:
    changes: tuple[Change, ...]
    has_breaking_changes: bool


def _resolve(doc: dict, node: Any, seen: tuple[str, ...] = ()) -> Any:
    while isinstance(node, dict) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen = seen + (ref,)
        cur: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(cur, dict) or part not in cur:
                return {}
            cur = cur[part]
        node = cur
    return node


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _schema_view(doc: dict, schema: Any, stack: tuple[int, ...] = ()) -> dict:
    """Return a flattened schema (allOf merged, refs resolved)."""
    schema = _resolve(doc, schema)
    if not isinstance(schema, dict):
        return {}
    ident = id(schema)
    if ident in stack:
        return {}
    stack = stack + (ident,)
    merged: dict = {k: v for k, v in schema.items() if k != "allOf"}
    props = dict(_dict(schema.get("properties")))
    required = list(schema.get("required") or []) if isinstance(schema.get("required"), list) else []
    for part in schema.get("allOf") or []:
        sub = _schema_view(doc, part, stack)
        props = {**_dict(sub.get("properties")), **props}
        required += sub.get("required", [])
        for key in ("enum", "type", "items"):
            if key in sub and key not in merged:
                merged[key] = sub[key]
    if props:
        merged["properties"] = props
    if required:
        merged["required"] = required
    return merged


def _walk_schema(
    doc_a: dict, a: Any, doc_b: dict, b: Any, prefix: str, side: str,
    emit, depth: int = 0,
) -> None:
    if depth > 32:
        return
    sa = _schema_view(doc_a, a)
    sb = _schema_view(doc_b, b)
    ea, eb = sa.get("enum"), sb.get("enum")
    if isinstance(ea, list) and isinstance(eb, list):
        removed = [v for v in ea if v not in eb]
        added = [v for v in eb if v not in ea]
        if removed:
            emit("enum_narrowed", prefix, True, "removed values: " + ", ".join(sorted(map(repr, removed))))
        if added:
            emit("enum_widened", prefix, False, "added values: " + ", ".join(sorted(map(repr, added))))
    elif isinstance(ea, list) and "enum" not in sb:
        emit("enum_widened", prefix, False, "enum constraint removed")
    elif isinstance(eb, list) and "enum" not in sa and sa:
        emit("enum_narrowed", prefix, True, "enum constraint added")

    pa, pb = _dict(sa.get("properties")), _dict(sb.get("properties"))
    ra, rb = set(sa.get("required", [])), set(sb.get("required", []))
    for name in sorted(set(pa) | set(pb)):
        loc = f"{prefix}.{name}"
        if name in pa and name not in pb:
            if side == "response":
                emit("response_property_removed", loc, True, "")
            else:
                emit("request_field_removed", loc, False, "")
        elif name in pb and name not in pa:
            if side == "response":
                emit("response_property_added", loc, False, "")
            elif name in rb:
                emit("request_field_added_required", loc, True, "")
            else:
                emit("request_field_added_optional", loc, False, "")
        else:
            if side == "request" and name in rb and name not in ra:
                emit("request_field_became_required", loc, True, "")
            _walk_schema(doc_a, pa[name], doc_b, pb[name], loc, side, emit, depth + 1)
    if "items" in sa and "items" in sb:
        _walk_schema(doc_a, sa["items"], doc_b, sb["items"], prefix + "[]", side, emit, depth + 1)


def _params(doc: dict, path_item: dict, op: dict) -> dict[tuple[str, str], tuple[bool, Any]]:
    out: dict[tuple[str, str], tuple[bool, Any]] = {}
    for source in (path_item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            p = _resolve(doc, raw)
            if not isinstance(p, dict) or "name" not in p or "in" not in p:
                continue
            req = p.get("required") is True or p.get("in") == "path"
            out[(str(p["in"]), str(p["name"]))] = (req, p.get("schema"))
    return out


def _bodies(doc: dict, container: Any) -> dict[str, Any]:
    container = _resolve(doc, container)
    content = _dict(_dict(container).get("content"))
    return {str(mt): _dict(v).get("schema") for mt, v in content.items()}


def _diff_operation(doc_a, pi_a, op_a, doc_b, pi_b, op_b, path, method, out):
    def emit(kind, loc, breaking, detail=""):
        out.append(Change(path, method, kind, loc, breaking, detail))

    pa, pb = _params(doc_a, pi_a, op_a), _params(doc_b, pi_b, op_b)
    for key in sorted(set(pa) | set(pb)):
        loc = f"{key[0]}.{key[1]}"
        if key in pa and key not in pb:
            emit("parameter_removed", loc, False)
        elif key in pb and key not in pa:
            if pb[key][0]:
                emit("required_parameter_added", loc, True)
            else:
                emit("optional_parameter_added", loc, False)
        else:
            if pb[key][0] and not pa[key][0]:
                emit("parameter_became_required", loc, True)
            _walk_schema(doc_a, pa[key][1], doc_b, pb[key][1], loc, "request", emit)

    ba = _bodies(doc_a, op_a.get("requestBody"))
    bb = _bodies(doc_b, op_b.get("requestBody"))
    rb_a = _dict(_resolve(doc_a, op_a.get("requestBody")))
    rb_b = _dict(_resolve(doc_b, op_b.get("requestBody")))
    if rb_b.get("required") is True and rb_a and rb_a.get("required") is not True:
        emit("request_body_became_required", "request", True)
    elif rb_b.get("required") is True and not rb_a and "requestBody" in op_b:
        emit("request_body_added_required", "request", True)
    for mt in sorted(set(ba) | set(bb)):
        loc = "request" if len(set(ba) | set(bb)) == 1 else f"request[{mt}]"
        if mt in ba and mt not in bb:
            emit("request_media_type_removed", f"request[{mt}]", True)
        elif mt in bb and mt not in ba:
            emit("request_media_type_added", f"request[{mt}]", False)
        else:
            _walk_schema(doc_a, ba[mt], doc_b, bb[mt], loc, "request", emit)

    ra = _dict(op_a.get("responses"))
    rb = _dict(op_b.get("responses"))
    ra = {str(k): v for k, v in ra.items()}
    rb = {str(k): v for k, v in rb.items()}
    for status in sorted(set(ra) | set(rb)):
        loc = f"response.{status}"
        if status in ra and status not in rb:
            emit("response_status_removed", loc, True)
        elif status in rb and status not in ra:
            emit("response_status_added", loc, False)
        else:
            sa, sb = _bodies(doc_a, ra[status]), _bodies(doc_b, rb[status])
            for mt in sorted(set(sa) | set(sb)):
                mloc = loc if len(set(sa) | set(sb)) == 1 else f"{loc}[{mt}]"
                if mt in sa and mt not in sb:
                    emit("response_media_type_removed", f"{loc}[{mt}]", True)
                elif mt in sb and mt not in sa:
                    emit("response_media_type_added", f"{loc}[{mt}]", False)
                else:
                    _walk_schema(doc_a, sa[mt], doc_b, sb[mt], mloc, "response", emit)


def diff_openapi(base: dict, candidate: dict) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return sorted changes."""
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be dicts")
    out: list[Change] = []
    paths_a = _dict(base.get("paths"))
    paths_b = _dict(candidate.get("paths"))
    for path in sorted(set(paths_a) | set(paths_b), key=str):
        if path in paths_a and path not in paths_b:
            out.append(Change(str(path), "", "path_removed", "", True))
            continue
        if path in paths_b and path not in paths_a:
            out.append(Change(str(path), "", "path_added", "", False))
            continue
        pi_a = _dict(_resolve(base, paths_a[path]))
        pi_b = _dict(_resolve(candidate, paths_b[path]))
        for method in HTTP_METHODS:
            in_a = isinstance(pi_a.get(method), dict)
            in_b = isinstance(pi_b.get(method), dict)
            if in_a and not in_b:
                out.append(Change(str(path), method, "operation_removed", "", True))
            elif in_b and not in_a:
                out.append(Change(str(path), method, "operation_added", "", False))
            elif in_a and in_b:
                _diff_operation(
                    base, pi_a, pi_a[method], candidate, pi_b, pi_b[method],
                    str(path), method, out,
                )
    out.sort(key=Change.sort_key)
    return OpenApiDiff(tuple(out), any(c.breaking for c in out))
