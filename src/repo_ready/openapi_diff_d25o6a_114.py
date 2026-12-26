"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents as mappings (as returned by :func:`json.loads`) and walks this
subset of the specification:

* ``paths`` and the HTTP methods declared under each path;
* ``parameters`` (path-level ones overridden by operation-level ones, keyed by
  ``in`` and ``name``; ``$ref`` is followed);
* ``requestBody`` (its ``required`` flag and the object fields of each media
  type's schema, nested objects and array items included);
* ``responses`` (status codes and the object fields of each media type's
  schema).

Only local ``#/...`` references are resolved.  Composition keywords such as
``allOf`` are not expanded.

Each change is a :class:`ChangeRecord` whose ``kind`` is one of
:data:`CHANGE_KINDS`.  Breaking kinds are listed in :data:`BREAKING_KINDS`:

* removed paths, methods and response status codes;
* a parameter that became required, or a new required parameter;
* a request body or request field that became required, or a new required
  request field;
* a changed ``type`` and a narrowed ``enum`` on any parameter or field,
  including an ``enum`` added to one that had none;
* a removed response property, or one that became optional.

Everything else is non-breaking, including added paths, methods, status codes,
parameters and fields, a field or parameter that became optional, a widened
enum, a removed parameter or request field (the server ignores it), and a
response property that became required.

:class:`OpenApiDiffReport` exposes the sorted changes and the gate verdict
``has_breaking_changes``.  Changes are sorted by path, HTTP method (in
:data:`HTTP_METHODS` order), status code, location, name and kind, so the same
inputs always give the same output.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "ChangeRecord",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of a path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "status_code_removed",
        "parameter_required_added",
        "parameter_type_changed",
        "parameter_enum_narrowed",
        "request_body_required_added",
        "request_field_required_added",
        "request_field_type_changed",
        "request_field_enum_narrowed",
        "response_property_removed",
        "response_property_became_optional",
        "response_property_type_changed",
        "response_property_enum_narrowed",
    }
)

#: Kinds of change that existing clients can ignore.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "status_code_added",
        "parameter_added",
        "parameter_removed",
        "parameter_became_optional",
        "parameter_enum_widened",
        "request_body_became_optional",
        "request_field_added",
        "request_field_removed",
        "request_field_became_optional",
        "request_field_enum_widened",
        "response_property_added",
        "response_property_became_required",
        "response_property_enum_widened",
    }
)

#: Every change kind, sorted.
CHANGE_KINDS = tuple(sorted(BREAKING_KINDS | NON_BREAKING_KINDS))

# Node-level aspects produced by _node_changes, mapped to change kinds per context.
_REQUEST_KINDS = {
    "added": "request_field_added",
    "added_required": "request_field_required_added",
    "removed": "request_field_removed",
    "became_required": "request_field_required_added",
    "became_optional": "request_field_became_optional",
    "type_changed": "request_field_type_changed",
    "enum_narrowed": "request_field_enum_narrowed",
    "enum_widened": "request_field_enum_widened",
}
_RESPONSE_KINDS = {
    "added": "response_property_added",
    "added_required": "response_property_added",
    "removed": "response_property_removed",
    "became_required": "response_property_became_required",
    "became_optional": "response_property_became_optional",
    "type_changed": "response_property_type_changed",
    "enum_narrowed": "response_property_enum_narrowed",
    "enum_widened": "response_property_enum_widened",
}
_PARAMETER_KINDS = {
    "type_changed": "parameter_type_changed",
    "enum_narrowed": "parameter_enum_narrowed",
    "enum_widened": "parameter_enum_widened",
}
# Shape changes of a parameter schema (a field or item appearing or disappearing)
# change how the value is sent, so they count as type changes.
_PARAMETER_SHAPE_ASPECTS = ("added", "added_required", "removed", "became_required", "became_optional")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` is the URL template.  ``method`` is the lower-case HTTP method, or
    ``None`` for path-level changes.  ``status`` is the response status code
    for response changes.  ``location`` is the parameter ``in`` value for
    parameter changes, or the media type for body and response schema changes.
    ``name`` is the parameter name or the dotted field path (``""`` for the
    root schema, ``"items[]"`` for array items).  ``breaking`` is derived from
    ``kind``.
    """

    kind: str
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    breaking: bool
    detail: str

    def sort_key(self) -> tuple[Any, ...]:
        return (
            self.path,
            _METHOD_ORDER.get(self.method, -1) if self.method is not None else -1,
            self.status or "",
            self.location or "",
            self.name or "",
            self.kind,
            self.detail,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    base_doc = _Document(base, "base")
    candidate_doc = _Document(candidate, "candidate")
    records: list[ChangeRecord] = []

    base_paths = base_doc.mapping(base_doc.raw.get("paths"))
    candidate_paths = candidate_doc.mapping(candidate_doc.raw.get("paths"))
    for path in sorted(set(base_paths) | set(candidate_paths)):
        if path not in candidate_paths:
            records.append(_record("path_removed", path, None, None, None, None, "path removed"))
        elif path not in base_paths:
            records.append(_record("path_added", path, None, None, None, None, "path added"))
        else:
            _compare_path(
                path,
                base_doc,
                base_doc.mapping(base_paths[path]),
                candidate_doc,
                candidate_doc.mapping(candidate_paths[path]),
                records,
            )

    records.sort(key=ChangeRecord.sort_key)
    return OpenApiDiffReport(changes=tuple(records))


def _record(
    kind: str,
    path: str,
    method: str | None,
    status: str | None,
    location: str | None,
    name: str | None,
    detail: str,
) -> ChangeRecord:
    if kind not in BREAKING_KINDS and kind not in NON_BREAKING_KINDS:
        raise ValueError(f"unknown change kind {kind!r}")
    return ChangeRecord(
        kind=kind,
        path=path,
        method=method,
        status=status,
        location=location,
        name=name,
        breaking=kind in BREAKING_KINDS,
        detail=detail,
    )


class _Document:
    """A parsed OpenAPI document that resolves local ``$ref`` pointers."""

    def __init__(self, raw: Any, label: str) -> None:
        if not isinstance(raw, Mapping):
            raise TypeError(f"{label} document must be a mapping, not {type(raw).__name__}")
        self.raw = raw
        self.label = label

    @staticmethod
    def mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, Mapping) else {}

    def deref(self, obj: Any) -> Any:
        """Follow ``$ref`` chains until a plain object is reached."""
        seen: list[str] = []
        while isinstance(obj, Mapping) and "$ref" in obj:
            ref = obj["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: unsupported $ref {ref!r}; only local '#/...' references are supported")
            if ref in seen:
                raise ValueError(f"{self.label}: cyclic $ref chain at {ref!r}")
            seen.append(ref)
            obj = self._pointer(ref)
        return obj

    def _pointer(self, ref: str) -> Any:
        node: Any = self.raw
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(node, Mapping) and token in node:
                node = node[token]
            elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
                node = node[int(token)]
            else:
                raise ValueError(f"{self.label}: unresolvable $ref {ref!r}")
        return node


def _compare_path(
    path: str,
    base_doc: _Document,
    base_item: Mapping[str, Any],
    candidate_doc: _Document,
    candidate_item: Mapping[str, Any],
    records: list[ChangeRecord],
) -> None:
    base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
    candidate_ops = {m: candidate_item[m] for m in HTTP_METHODS if m in candidate_item}
    for method in sorted(set(base_ops) | set(candidate_ops), key=_METHOD_ORDER.__getitem__):
        if method not in candidate_ops:
            records.append(_record("operation_removed", path, method, None, None, None, "operation removed"))
        elif method not in base_ops:
            records.append(_record("operation_added", path, method, None, None, None, "operation added"))
        else:
            _compare_operation(
                path,
                method,
                base_doc,
                base_item,
                base_doc.mapping(base_ops[method]),
                candidate_doc,
                candidate_item,
                candidate_doc.mapping(candidate_ops[method]),
                records,
            )


def _compare_operation(
    path: str,
    method: str,
    base_doc: _Document,
    base_item: Mapping[str, Any],
    base_op: Mapping[str, Any],
    candidate_doc: _Document,
    candidate_item: Mapping[str, Any],
    candidate_op: Mapping[str, Any],
    records: list[ChangeRecord],
) -> None:
    _compare_parameters(path, method, base_doc, base_item, base_op, candidate_doc, candidate_item, candidate_op, records)
    _compare_request_body(path, method, base_doc, base_op, candidate_doc, candidate_op, records)
    _compare_responses(path, method, base_doc, base_op, candidate_doc, candidate_op, records)


def _effective_parameters(doc: _Document, item: Mapping[str, Any], op: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Path-level parameters overridden by the operation's, keyed by (in, name)."""
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for entry in source:
            param = doc.deref(entry)
            if not isinstance(param, Mapping):
                continue
            location, name = param.get("in"), param.get("name")
            if isinstance(location, str) and isinstance(name, str):
                result[(location, name)] = param
    return result


def _compare_parameters(
    path: str,
    method: str,
    base_doc: _Document,
    base_item: Mapping[str, Any],
    base_op: Mapping[str, Any],
    candidate_doc: _Document,
    candidate_item: Mapping[str, Any],
    candidate_op: Mapping[str, Any],
    records: list[ChangeRecord],
) -> None:
    base_params = _effective_parameters(base_doc, base_item, base_op)
    candidate_params = _effective_parameters(candidate_doc, candidate_item, candidate_op)
    for key in sorted(set(base_params) | set(candidate_params)):
        location, name = key
        if key not in candidate_params:
            records.append(_record("parameter_removed", path, method, None, location, name, "parameter removed"))
            continue
        if key not in base_params:
            if _is_required(candidate_params[key]):
                records.append(_record("parameter_required_added", path, method, None, location, name, "required parameter added"))
            else:
                records.append(_record("parameter_added", path, method, None, location, name, "optional parameter added"))
            continue

        base_param, candidate_param = base_params[key], candidate_params[key]
        was_required, is_required = _is_required(base_param), _is_required(candidate_param)
        if not was_required and is_required:
            records.append(_record("parameter_required_added", path, method, None, location, name, "parameter became required"))
        elif was_required and not is_required:
            records.append(_record("parameter_became_optional", path, method, None, location, name, "parameter became optional"))

        base_nodes = _collect(base_doc, base_doc.mapping(base_param.get("schema")))
        candidate_nodes = _collect(candidate_doc, candidate_doc.mapping(candidate_param.get("schema")))
        for field_path, aspect, detail in _node_changes(base_nodes, candidate_nodes):
            if aspect in _PARAMETER_KINDS:
                kind = _PARAMETER_KINDS[aspect]
            elif aspect in _PARAMETER_SHAPE_ASPECTS:
                kind = "parameter_type_changed"
            else:
                continue
            records.append(_record(kind, path, method, None, location, _qualify(name, field_path), detail))


def _is_required(param: Mapping[str, Any]) -> bool:
    if param.get("in") == "path":
        return True
    return param.get("required") is True


def _compare_request_body(
    path: str,
    method: str,
    base_doc: _Document,
    base_op: Mapping[str, Any],
    candidate_doc: _Document,
    candidate_op: Mapping[str, Any],
    records: list[ChangeRecord],
) -> None:
    if "requestBody" not in base_op or "requestBody" not in candidate_op:
        return
    base_body = base_doc.mapping(base_doc.deref(base_op["requestBody"]))
    candidate_body = candidate_doc.mapping(candidate_doc.deref(candidate_op["requestBody"]))
    was_required = base_body.get("required") is True
    is_required = candidate_body.get("required") is True
    if not was_required and is_required:
        records.append(_record("request_body_required_added", path, method, None, None, None, "request body became required"))
    elif was_required and not is_required:
        records.append(_record("request_body_became_optional", path, method, None, None, None, "request body became optional"))

    base_media = _media_schemas(base_doc, base_body)
    candidate_media = _media_schemas(candidate_doc, candidate_body)
    for media in sorted(set(base_media) & set(candidate_media)):
        base_nodes = _collect(base_doc, base_media[media])
        candidate_nodes = _collect(candidate_doc, candidate_media[media])
        for field_path, aspect, detail in _node_changes(base_nodes, candidate_nodes):
            if aspect in _REQUEST_KINDS:
                records.append(_record(_REQUEST_KINDS[aspect], path, method, None, media, field_path, detail))


def _compare_responses(
    path: str,
    method: str,
    base_doc: _Document,
    base_op: Mapping[str, Any],
    candidate_doc: _Document,
    candidate_op: Mapping[str, Any],
    records: list[ChangeRecord],
) -> None:
    base_responses = base_doc.mapping(base_op.get("responses"))
    candidate_responses = candidate_doc.mapping(candidate_op.get("responses"))
    for status in sorted(set(base_responses) | set(candidate_responses)):
        if status not in candidate_responses:
            records.append(_record("status_code_removed", path, method, status, None, None, "response status code removed"))
            continue
        if status not in base_responses:
            records.append(_record("status_code_added", path, method, status, None, None, "response status code added"))
            continue
        base_media = _media_schemas(base_doc, base_doc.mapping(base_doc.deref(base_responses[status])))
        candidate_media = _media_schemas(candidate_doc, candidate_doc.mapping(candidate_doc.deref(candidate_responses[status])))
        for media in sorted(set(base_media) & set(candidate_media)):
            base_nodes = _collect(base_doc, base_media[media])
            candidate_nodes = _collect(candidate_doc, candidate_media[media])
            for field_path, aspect, detail in _node_changes(base_nodes, candidate_nodes):
                if aspect in _RESPONSE_KINDS:
                    records.append(_record(_RESPONSE_KINDS[aspect], path, method, status, media, field_path, detail))


def _media_schemas(doc: _Document, body: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    content = doc.mapping(body.get("content"))
    result: dict[str, Mapping[str, Any]] = {}
    for media, entry in content.items():
        media_obj = doc.mapping(doc.deref(entry))
        result[media] = doc.mapping(media_obj.get("schema"))
    return result


@dataclass(frozen=True)
class _Node:
    """One schema node: the root, an object property or an array item."""

    schema_type: str | None
    enum: dict[str, Any] | None
    required: bool | None  # None when the node is not an object property
    parent: str | None  # path of the containing node; None for the root


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _collect(doc: _Document, schema: Any) -> dict[str, _Node]:
    """Flatten a schema into nodes keyed by field path."""
    nodes: dict[str, _Node] = {}
    _collect_into(doc, schema, "", None, None, (), nodes)
    return nodes


def _collect_into(
    doc: _Document,
    schema: Any,
    path: str,
    parent: str | None,
    required: bool | None,
    ancestors: tuple[str, ...],
    nodes: dict[str, _Node],
) -> None:
    if isinstance(schema, Mapping) and "$ref" in schema:
        ref = schema["$ref"]
        if ref in ancestors:
            return  # recursive schema: its fields are already being collected
        ancestors = ancestors + (ref,)
    resolved = doc.deref(schema)
    if not isinstance(resolved, Mapping):
        resolved = {}

    enum = resolved.get("enum")
    nodes[path] = _Node(
        schema_type=_json_key(resolved["type"]) if "type" in resolved else None,
        enum={_json_key(v): v for v in enum} if isinstance(enum, list) else None,
        required=required,
        parent=parent,
    )

    properties = resolved.get("properties")
    if isinstance(properties, Mapping):
        required_names = resolved.get("required")
        required_set = set(required_names) if isinstance(required_names, list) else set()
        for name, sub in properties.items():
            child = f"{path}.{name}" if path else name
            _collect_into(doc, sub, child, path, name in required_set, ancestors, nodes)

    items = resolved.get("items")
    if isinstance(items, Mapping) or isinstance(items, bool):
        _collect_into(doc, items, path + "[]", path, None, ancestors, nodes)


def _node_changes(base: dict[str, _Node], candidate: dict[str, _Node]) -> list[tuple[str, str, str]]:
    """Return (field_path, aspect, detail) for every difference between two node maps."""
    changes: list[tuple[str, str, str]] = []
    for field_path in sorted(set(base) | set(candidate)):
        if field_path not in candidate:
            parent = base[field_path].parent
            if parent is None or parent in candidate:
                changes.append((field_path, "removed", "field removed"))
            continue
        if field_path not in base:
            node = candidate[field_path]
            if node.parent is None or node.parent in base:
                if node.required is True:
                    changes.append((field_path, "added_required", "required field added"))
                else:
                    changes.append((field_path, "added", "optional field added"))
            continue

        before, after = base[field_path], candidate[field_path]
        if before.schema_type != after.schema_type:
            changes.append((field_path, "type_changed", f"type {before.schema_type} -> {after.schema_type}"))
        changes.extend((field_path, aspect, detail) for aspect, detail in _enum_changes(before.enum, after.enum))
        if before.required is not None and after.required is not None:
            if not before.required and after.required:
                changes.append((field_path, "became_required", "field became required"))
            elif before.required and not after.required:
                changes.append((field_path, "became_optional", "field became optional"))
    return changes


def _enum_changes(before: dict[str, Any] | None, after: dict[str, Any] | None) -> list[tuple[str, str]]:
    if before is None and after is None:
        return []
    if before is None:
        return [("enum_narrowed", "enum added")]
    if after is None:
        return [("enum_widened", "enum removed")]
    result: list[tuple[str, str]] = []
    removed = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    if removed:
        result.append(("enum_narrowed", "enum values removed: " + ", ".join(removed)))
    if added:
        result.append(("enum_widened", "enum values added: " + ", ".join(added)))
    return result


def _qualify(base: str, field_path: str) -> str:
    if not field_path:
        return base
    if field_path.startswith("["):
        return base + field_path
    return f"{base}.{field_path}"
