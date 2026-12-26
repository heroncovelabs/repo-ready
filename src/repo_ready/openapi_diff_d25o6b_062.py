"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
``base`` and a ``candidate`` document (mappings, as returned by
:func:`json.loads`) and returns an :class:`OpenApiDiffResult` holding one
:class:`ChangeRecord` per difference plus the gate verdict
``has_breaking_changes``.

Scope (an OpenAPI 3 subset):

- paths, HTTP methods, parameters (merged path-level and operation-level by
  ``(in, name)``), request bodies, request schema fields, response status
  codes and response schema properties;
- schema nodes are compared through local ``$ref`` pointers, nested
  ``properties`` and ``items``.  Type, ``enum`` and ``required`` are compared.
  Other schema keywords (``allOf``, ``oneOf``, ``format``, ...) are ignored.

Classification.  Removing an endpoint, method, response status code or
response property, adding a required request field or parameter, making an
optional field or parameter required, changing a type, and narrowing an enum
(removing a value, or introducing an enum where there was none) are breaking.
Their counterparts (adding an endpoint, method, optional field, optional
parameter or response property, widening an enum, making something optional,
removing a request field or parameter) are not.  See :data:`BREAKING_KINDS`.

Output is sorted by path, method (in :data:`HTTP_METHODS` order), location,
name, kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffResult",
    "compare_openapi",
]

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind, mapped to ``True`` when it is breaking.
_KIND_BREAKING = {
    "endpoint_added": False,
    "endpoint_removed": True,
    "method_added": False,
    "method_removed": True,
    "parameter_added_optional": False,
    "parameter_added_required": True,
    "parameter_became_optional": False,
    "parameter_became_required": True,
    "parameter_removed": False,
    "parameter_type_changed": True,
    "parameter_enum_narrowed": True,
    "parameter_enum_widened": False,
    "request_body_added": False,
    "request_body_removed": False,
    "request_body_became_optional": False,
    "request_body_became_required": True,
    "request_field_added_optional": False,
    "request_field_added_required": True,
    "request_field_became_optional": False,
    "request_field_became_required": True,
    "request_field_removed": False,
    "request_field_type_changed": True,
    "request_field_enum_narrowed": True,
    "request_field_enum_widened": False,
    "response_status_added": False,
    "response_status_removed": True,
    "response_field_added": False,
    "response_field_removed": True,
    "response_field_type_changed": True,
    "response_field_enum_narrowed": True,
    "response_field_enum_widened": False,
}

#: Every change kind, sorted.
CHANGE_KINDS = tuple(sorted(_KIND_BREAKING))
#: The breaking change kinds, sorted.
BREAKING_KINDS = frozenset(kind for kind, breaking in _KIND_BREAKING.items() if breaking)

_PARAMETER_KINDS = {
    "type": "parameter_type_changed",
    "narrowed": "parameter_enum_narrowed",
    "widened": "parameter_enum_widened",
}
_FIELD_KINDS = {
    "request": {
        "type": "request_field_type_changed",
        "narrowed": "request_field_enum_narrowed",
        "widened": "request_field_enum_widened",
    },
    "response": {
        "type": "response_field_type_changed",
        "narrowed": "response_field_enum_narrowed",
        "widened": "response_field_enum_widened",
    },
}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is the parameter's ``in`` value for parameter changes and
    ``None`` otherwise.  ``name`` is the parameter name, the status code, or
    the dotted schema field path (``$`` for the request or response root,
    ``[]`` for array items).  ``breaking`` is ``kind in BREAKING_KINDS``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    name: str | None
    message: str


@dataclass(frozen=True)
class OpenApiDiffResult:
    """Sorted change records and the gate verdict.

    ``has_breaking_changes`` is ``True`` when any record is breaking.
    """

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


@dataclass
class _Walk:
    base_doc: Mapping
    candidate_doc: Mapping
    changes: list[ChangeRecord]
    #: (id(base schema), id(candidate schema)) pairs currently being compared;
    #: stops recursion on self-referencing schemas.
    stack: set[tuple[int, int]]


@dataclass(frozen=True)
class _Where:
    path: str
    method: str | None


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffResult:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    walk = _Walk(base, candidate, [], set())
    base_paths = _mapping(base, "paths", "base")
    candidate_paths = _mapping(candidate, "paths", "candidate")

    for path in sorted(set(base_paths) | set(candidate_paths)):
        if path not in candidate_paths:
            _emit(walk, "endpoint_removed", _Where(path, None), None, None,
                  f"path {path} was removed")
            continue
        if path not in base_paths:
            _emit(walk, "endpoint_added", _Where(path, None), None, None,
                  f"path {path} was added")
            continue
        base_item = _resolve(base, base_paths[path])
        candidate_item = _resolve(candidate, candidate_paths[path])
        _compare_path_item(walk, path, base_item, candidate_item)

    changes = sorted(walk.changes, key=_sort_key)
    return OpenApiDiffResult(
        changes=tuple(changes),
        has_breaking_changes=any(change.breaking for change in changes),
    )


def _sort_key(change: ChangeRecord) -> tuple:
    method_order = -1 if change.method is None else _METHOD_ORDER.get(change.method, len(HTTP_METHODS))
    return (
        change.path,
        method_order,
        change.location or "",
        change.name or "",
        change.kind,
        change.message,
    )


def _emit(walk: _Walk, kind: str, where: _Where, location: str | None,
          name: str | None, message: str) -> None:
    walk.changes.append(
        ChangeRecord(
            kind=kind,
            breaking=_KIND_BREAKING[kind],
            path=where.path,
            method=where.method,
            location=location,
            name=name,
            message=message,
        )
    )


def _mapping(node: Mapping, key: str, label: str) -> Mapping:
    value = node.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} '{key}' must be an object")
    return value


def _resolve(doc: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers within ``doc``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local '#/' pointers are supported")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        target: object = doc
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _compare_path_item(walk: _Walk, path: str, base_item: object, candidate_item: object) -> None:
    if not isinstance(base_item, Mapping) or not isinstance(candidate_item, Mapping):
        raise ValueError(f"path item {path} must be an object")
    base_shared = _parameters(walk.base_doc, base_item)
    candidate_shared = _parameters(walk.candidate_doc, candidate_item)

    for method in HTTP_METHODS:
        in_base = method in base_item
        in_candidate = method in candidate_item
        where = _Where(path, method)
        if in_base and not in_candidate:
            _emit(walk, "method_removed", where, None, None,
                  f"{method.upper()} {path} was removed")
        elif in_candidate and not in_base:
            _emit(walk, "method_added", where, None, None,
                  f"{method.upper()} {path} was added")
        elif in_base and in_candidate:
            base_op = _resolve(walk.base_doc, base_item[method])
            candidate_op = _resolve(walk.candidate_doc, candidate_item[method])
            if not isinstance(base_op, Mapping) or not isinstance(candidate_op, Mapping):
                raise ValueError(f"operation {method.upper()} {path} must be an object")
            _compare_operation(walk, where, base_op, candidate_op, base_shared, candidate_shared)


def _parameters(doc: Mapping, item: Mapping) -> dict[tuple[str, str], Mapping]:
    """Path-level parameters, keyed by ``(in, name)``; resolved."""
    result: dict[tuple[str, str], Mapping] = {}
    for raw in item.get("parameters") or []:
        param = _resolve(doc, raw)
        if isinstance(param, Mapping):
            result[(str(param.get("in")), str(param.get("name")))] = param
    return result


def _merged_parameters(doc: Mapping, shared: dict, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged = dict(shared)
    for raw in operation.get("parameters") or []:
        param = _resolve(doc, raw)
        if isinstance(param, Mapping):
            merged[(str(param.get("in")), str(param.get("name")))] = param
    return merged


def _compare_operation(walk: _Walk, where: _Where, base_op: Mapping, candidate_op: Mapping,
                       base_shared: dict, candidate_shared: dict) -> None:
    _compare_parameters(walk, where,
                        _merged_parameters(walk.base_doc, base_shared, base_op),
                        _merged_parameters(walk.candidate_doc, candidate_shared, candidate_op))
    _compare_request_body(walk, where, base_op, candidate_op)
    _compare_responses(walk, where, base_op, candidate_op)


def _is_required_param(param: Mapping) -> bool:
    return param.get("in") == "path" or param.get("required") is True


def _compare_parameters(walk: _Walk, where: _Where,
                        base_params: dict, candidate_params: dict) -> None:
    for key in sorted(set(base_params) | set(candidate_params)):
        location, name = key
        if key not in candidate_params:
            _emit(walk, "parameter_removed", where, location, name,
                  f"{location} parameter '{name}' was removed")
        elif key not in base_params:
            if _is_required_param(candidate_params[key]):
                _emit(walk, "parameter_added_required", where, location, name,
                      f"new required {location} parameter '{name}'")
            else:
                _emit(walk, "parameter_added_optional", where, location, name,
                      f"new optional {location} parameter '{name}'")
        else:
            base_param, candidate_param = base_params[key], candidate_params[key]
            base_required = _is_required_param(base_param)
            candidate_required = _is_required_param(candidate_param)
            if candidate_required and not base_required:
                _emit(walk, "parameter_became_required", where, location, name,
                      f"{location} parameter '{name}' became required")
            elif base_required and not candidate_required:
                _emit(walk, "parameter_became_optional", where, location, name,
                      f"{location} parameter '{name}' became optional")
            _compare_schema(
                walk, where,
                _schema_of(walk.base_doc, base_param),
                _schema_of(walk.candidate_doc, candidate_param),
                _PARAMETER_KINDS, side=None, prefix="", node_name=name, location=location,
            )


def _schema_of(doc: Mapping, holder: Mapping) -> Mapping:
    schema = _resolve(doc, holder.get("schema"))
    return schema if isinstance(schema, Mapping) else {}


def _compare_request_body(walk: _Walk, where: _Where, base_op: Mapping, candidate_op: Mapping) -> None:
    base_body = _resolve(walk.base_doc, base_op.get("requestBody"))
    candidate_body = _resolve(walk.candidate_doc, candidate_op.get("requestBody"))
    if base_body is None and candidate_body is None:
        return
    if base_body is None:
        if _body_required(candidate_body):
            _emit(walk, "request_body_became_required", where, None, "$",
                  "request body was added as required")
        else:
            _emit(walk, "request_body_added", where, None, "$", "optional request body was added")
        return
    if candidate_body is None:
        _emit(walk, "request_body_removed", where, None, "$", "request body was removed")
        return
    if not isinstance(base_body, Mapping) or not isinstance(candidate_body, Mapping):
        raise ValueError("requestBody must be an object")
    base_required = _body_required(base_body)
    candidate_required = _body_required(candidate_body)
    if candidate_required and not base_required:
        _emit(walk, "request_body_became_required", where, None, "$", "request body became required")
    elif base_required and not candidate_required:
        _emit(walk, "request_body_became_optional", where, None, "$", "request body became optional")
    _compare_content(walk, where, base_body, candidate_body, side="request")


def _body_required(body: object) -> bool:
    return isinstance(body, Mapping) and body.get("required") is True


def _compare_content(walk: _Walk, where: _Where, base_holder: Mapping,
                     candidate_holder: Mapping, side: str) -> None:
    """Compare the schemas of media types declared by both holders."""
    base_content = _mapping(base_holder, "content", "base")
    candidate_content = _mapping(candidate_holder, "content", "candidate")
    for media_type in sorted(set(base_content) & set(candidate_content)):
        base_media = _resolve(walk.base_doc, base_content[media_type])
        candidate_media = _resolve(walk.candidate_doc, candidate_content[media_type])
        if not isinstance(base_media, Mapping) or not isinstance(candidate_media, Mapping):
            raise ValueError(f"media type {media_type} must be an object")
        _compare_schema(
            walk, where,
            _schema_of(walk.base_doc, base_media),
            _schema_of(walk.candidate_doc, candidate_media),
            _FIELD_KINDS[side], side=side, prefix="", node_name="$", location=None,
        )


def _compare_responses(walk: _Walk, where: _Where, base_op: Mapping, candidate_op: Mapping) -> None:
    base_responses = _mapping(base_op, "responses", "base operation")
    candidate_responses = _mapping(candidate_op, "responses", "candidate operation")
    base_codes = {str(code) for code in base_responses}
    candidate_codes = {str(code) for code in candidate_responses}
    for code in sorted(base_codes - candidate_codes):
        _emit(walk, "response_status_removed", where, None, code,
              f"response status {code} was removed")
    for code in sorted(candidate_codes - base_codes):
        _emit(walk, "response_status_added", where, None, code,
              f"response status {code} was added")
    for code in sorted(base_codes & candidate_codes):
        base_response = _resolve(walk.base_doc, _lookup(base_responses, code))
        candidate_response = _resolve(walk.candidate_doc, _lookup(candidate_responses, code))
        if not isinstance(base_response, Mapping) or not isinstance(candidate_response, Mapping):
            raise ValueError(f"response {code} must be an object")
        _compare_content(walk, where, base_response, candidate_response, side="response")


def _lookup(responses: Mapping, code: str) -> object:
    for key, value in responses.items():
        if str(key) == code:
            return value
    return None


def _compare_schema(walk: _Walk, where: _Where, base: Mapping, candidate: Mapping,
                    kinds: dict, side: str | None, prefix: str, node_name: str,
                    location: str | None) -> None:
    """Compare one schema node, then (for request/response) its fields and items."""
    pair = (id(base), id(candidate))
    if pair in walk.stack:
        return
    walk.stack.add(pair)
    try:
        _compare_node_keywords(walk, where, base, candidate, kinds, node_name, location)
        if side is None or _kind_changed(base, candidate):
            return
        _compare_fields(walk, where, base, candidate, side, prefix)
        base_items = _resolve(walk.base_doc, base.get("items"))
        candidate_items = _resolve(walk.candidate_doc, candidate.get("items"))
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            items_prefix = f"{prefix}[]"
            _compare_schema(walk, where, base_items, candidate_items, kinds, side,
                            items_prefix, items_prefix, None)
    finally:
        walk.stack.discard(pair)


def _kind_changed(base: Mapping, candidate: Mapping) -> bool:
    return base.get("type") is not None and candidate.get("type") is not None \
        and base.get("type") != candidate.get("type")


def _compare_node_keywords(walk: _Walk, where: _Where, base: Mapping, candidate: Mapping,
                           kinds: dict, node_name: str, location: str | None) -> None:
    if _kind_changed(base, candidate):
        _emit(walk, kinds["type"], where, location, node_name,
              f"'{node_name}' changed type from {base.get('type')!r} to {candidate.get('type')!r}")
        return
    base_enum = base.get("enum")
    candidate_enum = candidate.get("enum")
    if base_enum is None and candidate_enum is None:
        return
    if candidate_enum is None:
        _emit(walk, kinds["widened"], where, location, node_name,
              f"'{node_name}' no longer restricts values to an enum")
        return
    candidate_keys = {_value_key(v) for v in candidate_enum}
    base_keys = {_value_key(v) for v in base_enum} if base_enum is not None else set()
    removed = sorted(base_keys - candidate_keys)
    if base_enum is None or removed:
        detail = "introduced an enum" if base_enum is None else f"removed enum values {removed}"
        _emit(walk, kinds["narrowed"], where, location, node_name,
              f"'{node_name}' {detail}")
    added = sorted(candidate_keys - base_keys)
    if base_enum is not None and added:
        _emit(walk, kinds["widened"], where, location, node_name,
              f"'{node_name}' added enum values {added}")


def _value_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _compare_fields(walk: _Walk, where: _Where, base: Mapping, candidate: Mapping,
                    side: str, prefix: str) -> None:
    base_props = _mapping(base, "properties", "schema")
    candidate_props = _mapping(candidate, "properties", "schema")
    base_required = _required_names(base)
    candidate_required = _required_names(candidate)
    kinds = _FIELD_KINDS[side]

    for name in sorted(set(base_props) | set(candidate_props)):
        dotted = f"{prefix}.{name}" if prefix else name
        if name not in candidate_props:
            if side == "response":
                _emit(walk, "response_field_removed", where, None, dotted,
                      f"response field '{dotted}' was removed")
            else:
                _emit(walk, "request_field_removed", where, None, dotted,
                      f"request field '{dotted}' was removed")
            continue
        if name not in base_props:
            if side == "response":
                _emit(walk, "response_field_added", where, None, dotted,
                      f"response field '{dotted}' was added")
            elif name in candidate_required:
                _emit(walk, "request_field_added_required", where, None, dotted,
                      f"new required request field '{dotted}'")
            else:
                _emit(walk, "request_field_added_optional", where, None, dotted,
                      f"new optional request field '{dotted}'")
            continue
        if side == "request":
            if name in candidate_required and name not in base_required:
                _emit(walk, "request_field_became_required", where, None, dotted,
                      f"request field '{dotted}' became required")
            elif name in base_required and name not in candidate_required:
                _emit(walk, "request_field_became_optional", where, None, dotted,
                      f"request field '{dotted}' became optional")
        _compare_schema(
            walk, where,
            _as_schema(walk.base_doc, base_props[name]),
            _as_schema(walk.candidate_doc, candidate_props[name]),
            kinds, side=side, prefix=dotted, node_name=dotted, location=None,
        )


def _as_schema(doc: Mapping, node: object) -> Mapping:
    resolved = _resolve(doc, node)
    return resolved if isinstance(resolved, Mapping) else {}


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if isinstance(required, (list, tuple)):
        return {str(name) for name in required}
    return set()
