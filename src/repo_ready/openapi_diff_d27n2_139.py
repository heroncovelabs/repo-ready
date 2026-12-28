"""Compare two OpenAPI 3 documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApi` walks a base and a candidate
document and returns a :class:`DiffReport` holding one :class:`ApiChange`
per difference, plus the gate verdict :attr:`DiffReport.has_breaking_changes`.

Covered surface: paths, HTTP methods, parameters (``in`` + ``name``),
request bodies, request schema fields, response status codes, response
schema fields, enums and types.  Local ``$ref`` pointers are resolved.

Breaking (``breaking=True``):

``endpoint_removed``            an operation disappeared
``parameter_required``          a parameter is new and required, or became required
``request_body_required``       a request body is new and required, or became required
``request_field_required``      a request schema field is new and required, or became required
``request_field_optional``      *non-breaking* (a required field became optional)
``response_removed``            a response status code disappeared
``response_field_removed``      a response schema field disappeared
``response_field_optional``     a guaranteed response field became optional
``type_changed``                a schema ``type`` changed
``enum_narrowed``               enum values were removed or an enum was introduced

Non-breaking: ``endpoint_added``, ``parameter_added``, ``parameter_removed``,
``response_added``, ``request_field_added``, ``request_field_removed``,
``response_field_added``, ``response_field_required``, ``enum_widened``.

Changes are sorted by path, method, kind, subject and detail, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")
MAX_REF_CHAIN = 32

_KIND_BREAKING = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "parameter_required": True,
    "parameter_added": False,
    "parameter_removed": False,
    "request_body_required": True,
    "request_field_required": True,
    "request_field_added": False,
    "request_field_removed": False,
    "request_field_optional": False,
    "response_removed": True,
    "response_added": False,
    "response_field_removed": True,
    "response_field_added": False,
    "response_field_required": False,
    "response_field_optional": True,
    "type_changed": True,
    "enum_narrowed": True,
    "enum_widened": False,
}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document."""

    kind: str
    path: str
    method: str
    subject: str
    breaking: bool
    detail: str = ""


@dataclass(frozen=True)
class DiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple
    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _change(kind: str, path: str, method: str, subject: str, detail: str = "") -> ApiChange:
    return ApiChange(kind, path, method, subject, _KIND_BREAKING[kind], detail)


def _mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _mapping_or_empty(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _names(value: object) -> set:
    if not isinstance(value, list):
        return set()
    return {name for name in value if isinstance(name, str)}


def _resolve(doc: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers until a plain node is reached."""
    for _ in range(MAX_REF_CHAIN):
        if not (isinstance(node, Mapping) and "$ref" in node):
            return node
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: unsupported $ref {ref!r}")
        target: object = doc
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or key not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[key]
        node = target
    raise ValueError(f"{label}: $ref chain longer than {MAX_REF_CHAIN}")


def _paths(doc: Mapping, label: str) -> Mapping:
    paths = doc.get("paths")
    if paths is None:
        return {}
    return _mapping(paths, f"{label} paths")


def _operations(doc: Mapping, item: object, label: str) -> dict:
    item = _resolve(doc, item, label)
    if not isinstance(item, Mapping):
        return {}
    ops = {}
    for method in HTTP_METHODS:
        if isinstance(item.get(method), Mapping):
            ops[method] = item[method]
    return ops


def _parameters(doc: Mapping, item: Mapping, op: Mapping, label: str) -> dict:
    """Map ``(in, name)`` to whether the parameter is required.

    Operation parameters override path-level parameters with the same key.
    """
    found = {}
    for source in (item.get("parameters") or [], op.get("parameters") or []):
        for raw in source:
            param = _resolve(doc, raw, label)
            if not isinstance(param, Mapping):
                raise ValueError(f"{label}: parameter must be a mapping")
            loc = str(param.get("in", ""))
            name = str(param.get("name", ""))
            found[(loc, name)] = loc == "path" or param.get("required") is True
    return found


def _body(doc: Mapping, node: object, label: str) -> Mapping:
    """Return the requestBody or response object as a mapping, or an empty one."""
    if node is None:
        return {}
    return _mapping_or_empty(_resolve(doc, node, label))


def _content_schema(body: Mapping):
    """Return the schema of the first media type that declares one, by name."""
    content = _mapping_or_empty(body.get("content"))
    for media in sorted(content, key=str):
        media_obj = content[media]
        if isinstance(media_obj, Mapping) and "schema" in media_obj:
            return media_obj["schema"]
    return None


def _diff_schema(base, cand, b_node, c_node, site, prefix, active, out) -> None:
    """Diff two schemas, recursing into kept properties, items and additionalProperties.

    ``site`` is ``(path, method, side, where)``.  ``active`` holds the pairs of
    schema objects currently being compared, which stops cyclic ``$ref`` loops.
    """
    b = _resolve(base, b_node, "base")
    c = _resolve(cand, c_node, "candidate")
    if not isinstance(b, Mapping) or not isinstance(c, Mapping):
        return
    key = (id(b), id(c))
    if key in active:
        return
    active = active | {key}

    path, method, side, where = site

    def emit(kind: str, field: str, detail: str = "") -> None:
        subject = f"{where}.{field}" if field else where
        out.append(_change(kind, path, method, subject, detail))

    bt, ct = b.get("type"), c.get("type")
    if bt is not None and ct is not None and bt != ct:
        emit("type_changed", prefix, f"{bt} -> {ct}")

    be = b.get("enum") if isinstance(b.get("enum"), list) else None
    ce = c.get("enum") if isinstance(c.get("enum"), list) else None
    if ce is not None and be is None:
        emit("enum_narrowed", prefix, "enum introduced")
    elif be is not None and ce is None:
        emit("enum_widened", prefix, "enum dropped")
    elif be is not None and ce is not None:
        if [v for v in be if v not in ce]:
            emit("enum_narrowed", prefix, "values removed")
        if [v for v in ce if v not in be]:
            emit("enum_widened", prefix, "values added")

    bp = _mapping_or_empty(b.get("properties"))
    cp = _mapping_or_empty(c.get("properties"))
    b_req = _names(b.get("required"))
    c_req = _names(c.get("required"))
    for name in sorted(set(bp) | set(cp)):
        field = f"{prefix}.{name}" if prefix else name
        if name not in cp:
            emit(f"{side}_field_removed", field)
        elif name not in bp:
            emit(f"{side}_field_required" if name in c_req else f"{side}_field_added", field)
        else:
            if name in c_req and name not in b_req:
                emit(f"{side}_field_required", field)
            elif name in b_req and name not in c_req:
                emit(f"{side}_field_optional", field)
            _diff_schema(base, cand, bp[name], cp[name], site, field, active, out)

    b_items, c_items = b.get("items"), c.get("items")
    if isinstance(b_items, Mapping) and isinstance(c_items, Mapping):
        _diff_schema(base, cand, b_items, c_items, site, f"{prefix}[]", active, out)

    b_ap, c_ap = b.get("additionalProperties"), c.get("additionalProperties")
    if isinstance(b_ap, Mapping) and isinstance(c_ap, Mapping):
        _diff_schema(base, cand, b_ap, c_ap, site, f"{prefix}.*" if prefix else "*", active, out)


def _compare_operation(base, cand, path, method, b_item, c_item, b_op, c_op, out) -> None:
    b_params = _parameters(base, b_item, b_op, "base")
    c_params = _parameters(cand, c_item, c_op, "candidate")
    for key in sorted(set(b_params) | set(c_params)):
        subject = f"{key[0]}:{key[1]}"
        if key not in b_params:
            kind = "parameter_required" if c_params[key] else "parameter_added"
        elif key not in c_params:
            kind = "parameter_removed"
        elif c_params[key] and not b_params[key]:
            kind = "parameter_required"
        else:
            continue
        out.append(_change(kind, path, method, subject))

    b_body = _body(base, b_op.get("requestBody"), "base")
    c_body = _body(cand, c_op.get("requestBody"), "candidate")
    if c_body.get("required") is True and b_body.get("required") is not True:
        out.append(_change("request_body_required", path, method, "requestBody"))
    b_schema = _content_schema(b_body)
    c_schema = _content_schema(c_body)
    if b_schema is not None and c_schema is not None:
        site = (path, method, "request", "requestBody")
        _diff_schema(base, cand, b_schema, c_schema, site, "", frozenset(), out)

    b_resp = {str(k): v for k, v in _mapping_or_empty(b_op.get("responses")).items()}
    c_resp = {str(k): v for k, v in _mapping_or_empty(c_op.get("responses")).items()}
    for status in sorted(set(b_resp) | set(c_resp)):
        if status not in c_resp:
            out.append(_change("response_removed", path, method, status))
        elif status not in b_resp:
            out.append(_change("response_added", path, method, status))
        else:
            b_schema = _content_schema(_body(base, b_resp[status], "base"))
            c_schema = _content_schema(_body(cand, c_resp[status], "candidate"))
            if b_schema is not None and c_schema is not None:
                site = (path, method, "response", status)
                _diff_schema(base, cand, b_schema, c_schema, site, "", frozenset(), out)


def compareOpenApi(base: object, candidate: object) -> DiffReport:
    """Compare two OpenAPI 3 documents (mappings) and classify their changes.

    Raises :class:`TypeError` if a document or its ``paths`` is not a mapping,
    and :class:`ValueError` for an unresolvable or non-local ``$ref``.
    """
    base = _mapping(base, "base")
    candidate = _mapping(candidate, "candidate")
    b_paths = _paths(base, "base")
    c_paths = _paths(candidate, "candidate")

    out: list = []
    for path in sorted(set(b_paths) | set(c_paths), key=str):
        b_item = b_paths.get(path)
        c_item = c_paths.get(path)
        b_ops = _operations(base, b_item, "base") if b_item is not None else {}
        c_ops = _operations(candidate, c_item, "candidate") if c_item is not None else {}
        for method in HTTP_METHODS:
            if method in b_ops and method in c_ops:
                _compare_operation(
                    base, candidate, str(path), method,
                    _resolve(base, b_item, "base"), _resolve(candidate, c_item, "candidate"),
                    b_ops[method], c_ops[method], out,
                )
            elif method in b_ops:
                out.append(_change("endpoint_removed", str(path), method, ""))
            elif method in c_ops:
                out.append(_change("endpoint_added", str(path), method, ""))

    out.sort(key=lambda c: (c.path, c.method, c.kind, c.subject, c.detail))
    return DiffReport(changes=tuple(out))
