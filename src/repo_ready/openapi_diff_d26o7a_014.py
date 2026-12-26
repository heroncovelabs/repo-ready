"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
base and a candidate document and returns a :class:`ComparisonResult` whose
``changes`` are :class:`Change` records sorted deterministically.  The
result's ``has_breaking_changes`` is the gate verdict.

Covered (a subset of OpenAPI 3.x):

* paths and HTTP methods (operations);
* parameters, merged from path-level and operation-level declarations and
  identified by ``(in, name)``; path parameters are always required;
* request bodies and their media types, including the fields of their
  schemas;
* response status codes, their media types and the fields of their schemas;
* nested object ``properties`` and array ``items`` (recursively);
* ``type`` and ``enum`` of every schema compared.

Local ``$ref`` pointers (``#/...``) are resolved.  Other constructs such as
``allOf``/``oneOf`` are not interpreted.

Classification (see :data:`BREAKING_KINDS`): a change is breaking when an
existing client can stop working, e.g. a removed path, method, status code,
media type or response property; a newly required parameter, request body
or request field; a type change; an enum that gained a constraint or lost a
value.  Additive changes such as new optional fields, new paths or status
codes, and enum values added to an existing enum are not breaking.  Enums
are treated the same on requests and responses.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "Change",
    "ComparisonResult",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every kind of change and whether it is breaking.
BREAKING_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_removed": False,
    "parameter_added": False,
    "required_parameter_added": True,
    "parameter_required": True,
    "parameter_optional": False,
    "request_body_added": False,
    "request_body_required_added": True,
    "request_body_removed": False,
    "request_body_required": True,
    "request_body_optional": False,
    "request_media_type_added": False,
    "request_media_type_removed": True,
    "response_added": False,
    "response_removed": True,
    "response_media_type_added": False,
    "response_media_type_removed": True,
    "request_field_added": False,
    "request_field_required_added": True,
    "request_field_required": True,
    "request_field_optional": False,
    "request_field_removed": False,
    "response_property_added": False,
    "response_property_removed": True,
    "response_property_optional": True,
    "response_property_required": False,
    "type_changed": True,
    "enum_added": True,
    "enum_removed": False,
    "enum_value_removed": True,
    "enum_value_added": False,
}


@dataclass(frozen=True)
class Change:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` locates the change inside the operation, e.g.
    ``parameter:query:limit``, ``request_body:application/json.address.zip``
    or ``response:200:application/json.id``; it is ``None`` when the change
    is about the path or method itself.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: object, candidate: object) -> ComparisonResult:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Each document is a mapping, as returned by :func:`json.loads`, or the
    JSON text itself.  Raises ``ValueError`` for a document that is not an
    object, has a non-object ``paths``, or holds an unsupported or
    unresolvable ``$ref``.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    base_paths = _paths(base_doc, "base")
    cand_paths = _paths(cand_doc, "candidate")

    changes: list[Change] = []
    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            _emit(changes, "path_removed", path, None, None, f"path {path} was removed")
        elif path not in base_paths:
            _emit(changes, "path_added", path, None, None, f"path {path} was added")
        else:
            _compare_path(path, base_paths[path], cand_paths[path], base_doc, cand_doc, changes)

    ordered = sorted(changes, key=_sort_key)
    return ComparisonResult(changes=tuple(ordered))


def _sort_key(change: Change) -> tuple[str, int, str, str, str]:
    return (
        change.path,
        _METHOD_ORDER.get(change.method or "", -1),
        change.target or "",
        change.kind,
        change.message,
    )


def _emit(
    changes: list[Change],
    kind: str,
    path: str,
    method: str | None,
    target: str | None,
    message: str,
) -> None:
    changes.append(
        Change(
            kind=kind,
            breaking=BREAKING_KINDS[kind],
            path=path,
            method=method,
            target=target,
            message=message,
        )
    )


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise ValueError(f"{label} must be an OpenAPI object, not {type(document).__name__}")
    return document


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths", {})
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} 'paths' must be an object")
    return paths


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(node: object, doc: Mapping) -> object:
    """Follow local ``$ref`` pointers until a node without one is reached."""
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}: only local references are supported")
        hops += 1
        if hops > 32:
            raise ValueError(f"$ref cycle through {ref!r}")
        target: object = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and part in target:
                target = target[part]
            else:
                raise ValueError(f"unresolvable $ref {ref!r}")
        node = target
    return node


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    return list(values) if isinstance(values, list) else None


def _value_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _at(target: str, pointer: str) -> str:
    return f"{target}.{pointer}" if pointer else target


def _compare_path(
    path: str,
    base_item: object,
    cand_item: object,
    base_doc: Mapping,
    cand_doc: Mapping,
    changes: list[Change],
) -> None:
    base_item = _mapping(_resolve(base_item, base_doc))
    cand_item = _mapping(_resolve(cand_item, cand_doc))
    for method in HTTP_METHODS:
        in_base = method in base_item
        in_cand = method in cand_item
        if in_base and not in_cand:
            _emit(changes, "operation_removed", path, method, None,
                  f"{method.upper()} {path} was removed")
        elif in_cand and not in_base:
            _emit(changes, "operation_added", path, method, None,
                  f"{method.upper()} {path} was added")
        elif in_base and in_cand:
            _compare_operation(
                path, method, base_item, cand_item, base_doc, cand_doc, changes
            )


def _compare_operation(
    path: str,
    method: str,
    base_item: Mapping,
    cand_item: Mapping,
    base_doc: Mapping,
    cand_doc: Mapping,
    changes: list[Change],
) -> None:
    base_op = _mapping(_resolve(base_item[method], base_doc))
    cand_op = _mapping(_resolve(cand_item[method], cand_doc))
    _compare_parameters(
        path, method, base_item, cand_item, base_op, cand_op, base_doc, cand_doc, changes
    )
    _compare_request_body(path, method, base_op, cand_op, base_doc, cand_doc, changes)
    _compare_responses(path, method, base_op, cand_op, base_doc, cand_doc, changes)


def _effective_parameters(item: Mapping, op: Mapping, doc: Mapping) -> dict[tuple, tuple]:
    """Map ``(in, name)`` to ``(required, parameter)``; operation overrides path level."""
    merged: dict[tuple, tuple] = {}
    for source in (item.get("parameters"), op.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            param = _resolve(raw, doc)
            if not isinstance(param, Mapping):
                continue
            location, name = param.get("in"), param.get("name")
            if not isinstance(location, str) or not isinstance(name, str):
                continue
            required = location == "path" or param.get("required") is True
            merged[(location, name)] = (required, param)
    return merged


def _compare_parameters(
    path: str,
    method: str,
    base_item: Mapping,
    cand_item: Mapping,
    base_op: Mapping,
    cand_op: Mapping,
    base_doc: Mapping,
    cand_doc: Mapping,
    changes: list[Change],
) -> None:
    base_params = _effective_parameters(base_item, base_op, base_doc)
    cand_params = _effective_parameters(cand_item, cand_op, cand_doc)
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        target = f"parameter:{location}:{name}"
        if key not in cand_params:
            _emit(changes, "parameter_removed", path, method, target,
                  f"parameter {name} ({location}) was removed")
            continue
        if key not in base_params:
            if cand_params[key][0]:
                _emit(changes, "required_parameter_added", path, method, target,
                      f"required parameter {name} ({location}) was added")
            else:
                _emit(changes, "parameter_added", path, method, target,
                      f"optional parameter {name} ({location}) was added")
            continue
        base_required, base_param = base_params[key]
        cand_required, cand_param = cand_params[key]
        if cand_required and not base_required:
            _emit(changes, "parameter_required", path, method, target,
                  f"parameter {name} ({location}) became required")
        elif base_required and not cand_required:
            _emit(changes, "parameter_optional", path, method, target,
                  f"parameter {name} ({location}) became optional")
        _compare_schema(
            base_param.get("schema"), cand_param.get("schema"), "request",
            base_doc, cand_doc, target, "", path, method, changes,
        )


def _compare_request_body(
    path: str,
    method: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_doc: Mapping,
    cand_doc: Mapping,
    changes: list[Change],
) -> None:
    base_body = _resolve(base_op.get("requestBody"), base_doc)
    cand_body = _resolve(cand_op.get("requestBody"), cand_doc)
    base_body = base_body if isinstance(base_body, Mapping) else None
    cand_body = cand_body if isinstance(cand_body, Mapping) else None
    target = "request_body"
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        if cand_body.get("required") is True:
            _emit(changes, "request_body_required_added", path, method, target,
                  "required request body was added")
        else:
            _emit(changes, "request_body_added", path, method, target,
                  "optional request body was added")
        return
    if cand_body is None:
        _emit(changes, "request_body_removed", path, method, target, "request body was removed")
        return
    base_required = base_body.get("required") is True
    cand_required = cand_body.get("required") is True
    if cand_required and not base_required:
        _emit(changes, "request_body_required", path, method, target,
              "request body became required")
    elif base_required and not cand_required:
        _emit(changes, "request_body_optional", path, method, target,
              "request body became optional")
    _compare_content(
        base_body.get("content"), cand_body.get("content"), "request", target,
        base_doc, cand_doc, path, method, changes,
    )


def _compare_responses(
    path: str,
    method: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_doc: Mapping,
    cand_doc: Mapping,
    changes: list[Change],
) -> None:
    base_responses = {str(code): value for code, value in _mapping(base_op.get("responses")).items()}
    cand_responses = {str(code): value for code, value in _mapping(cand_op.get("responses")).items()}
    for code in sorted(set(base_responses) | set(cand_responses)):
        target = f"response:{code}"
        if code not in cand_responses:
            _emit(changes, "response_removed", path, method, target,
                  f"response {code} was removed")
            continue
        if code not in base_responses:
            _emit(changes, "response_added", path, method, target,
                  f"response {code} was added")
            continue
        base_resp = _mapping(_resolve(base_responses[code], base_doc))
        cand_resp = _mapping(_resolve(cand_responses[code], cand_doc))
        _compare_content(
            base_resp.get("content"), cand_resp.get("content"), "response", target,
            base_doc, cand_doc, path, method, changes,
        )


def _compare_content(
    base_content: object,
    cand_content: object,
    direction: str,
    target: str,
    base_doc: Mapping,
    cand_doc: Mapping,
    path: str,
    method: str,
    changes: list[Change],
) -> None:
    base_media = _mapping(base_content)
    cand_media = _mapping(cand_content)
    for media in sorted(set(base_media) | set(cand_media)):
        media_target = f"{target}:{media}"
        if media not in cand_media:
            _emit(changes, f"{direction}_media_type_removed", path, method, media_target,
                  f"{direction} media type {media} was removed")
            continue
        if media not in base_media:
            _emit(changes, f"{direction}_media_type_added", path, method, media_target,
                  f"{direction} media type {media} was added")
            continue
        _compare_schema(
            _mapping(base_media[media]).get("schema"),
            _mapping(cand_media[media]).get("schema"),
            direction, base_doc, cand_doc, media_target, "", path, method, changes,
        )


def _compare_schema(
    base_schema: object,
    cand_schema: object,
    direction: str,
    base_doc: Mapping,
    cand_doc: Mapping,
    target: str,
    pointer: str,
    path: str,
    method: str,
    changes: list[Change],
    _active: set | None = None,
) -> None:
    """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``.

    ``pointer`` locates the schema below ``target`` (``a.b[].c``).  Recursive
    references are followed once per cycle through ``_active``.
    """
    base = _mapping(_resolve(base_schema, base_doc))
    cand = _mapping(_resolve(cand_schema, cand_doc))
    active = _active if _active is not None else set()
    key = (id(base), id(cand))
    if key in active:
        return
    active.add(key)
    try:
        _compare_schema_body(
            base, cand, direction, base_doc, cand_doc, target, pointer,
            path, method, changes, active,
        )
    finally:
        active.discard(key)


def _compare_schema_body(
    base: Mapping,
    cand: Mapping,
    direction: str,
    base_doc: Mapping,
    cand_doc: Mapping,
    target: str,
    pointer: str,
    path: str,
    method: str,
    changes: list[Change],
    active: set,
) -> None:
    where = _at(target, pointer)
    base_type, cand_type = base.get("type"), cand.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        _emit(changes, "type_changed", path, method, where,
              f"{where} type changed from {base_type} to {cand_type}")
    _compare_enum(base, cand, where, path, method, changes)

    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_required = _string_set(base.get("required"))
    cand_required = _string_set(cand.get("required"))
    request = direction == "request"
    for name in sorted(set(base_props) | set(cand_props)):
        child = name if not pointer else f"{pointer}.{name}"
        field = _at(target, child)
        if name not in cand_props:
            kind = "request_field_removed" if request else "response_property_removed"
            _emit(changes, kind, path, method, field, f"{field} was removed")
            continue
        if name not in base_props:
            if request:
                kind = "request_field_required_added" if name in cand_required else "request_field_added"
                text = "required" if name in cand_required else "optional"
                _emit(changes, kind, path, method, field, f"{text} request field {field} was added")
            else:
                _emit(changes, "response_property_added", path, method, field,
                      f"response property {field} was added")
            continue
        if request:
            if name in cand_required and name not in base_required:
                _emit(changes, "request_field_required", path, method, field,
                      f"request field {field} became required")
            elif name in base_required and name not in cand_required:
                _emit(changes, "request_field_optional", path, method, field,
                      f"request field {field} became optional")
        else:
            if name in base_required and name not in cand_required:
                _emit(changes, "response_property_optional", path, method, field,
                      f"response property {field} is no longer guaranteed")
            elif name in cand_required and name not in base_required:
                _emit(changes, "response_property_required", path, method, field,
                      f"response property {field} is now guaranteed")
        _compare_schema(
            base_props[name], cand_props[name], direction, base_doc, cand_doc,
            target, child, path, method, changes, active,
        )

    if isinstance(base.get("items"), Mapping) and isinstance(cand.get("items"), Mapping):
        items_pointer = f"{pointer}[]" if pointer else "[]"
        _compare_schema(
            base["items"], cand["items"], direction, base_doc, cand_doc,
            target, items_pointer, path, method, changes, active,
        )


def _compare_enum(
    base: Mapping,
    cand: Mapping,
    where: str,
    path: str,
    method: str,
    changes: list[Change],
) -> None:
    base_values = _enum_values(base)
    cand_values = _enum_values(cand)
    if base_values is None and cand_values is None:
        return
    if base_values is None:
        _emit(changes, "enum_added", path, method, where,
              f"{where} was restricted to an enum")
        return
    if cand_values is None:
        _emit(changes, "enum_removed", path, method, where,
              f"enum constraint on {where} was removed")
        return
    base_keys = {_value_key(value): value for value in base_values}
    cand_keys = {_value_key(value): value for value in cand_values}
    removed = [base_keys[key] for key in sorted(set(base_keys) - set(cand_keys))]
    added = [cand_keys[key] for key in sorted(set(cand_keys) - set(base_keys))]
    if removed:
        _emit(changes, "enum_value_removed", path, method, where,
              f"{where} no longer accepts enum values {_listing(removed)}")
    if added:
        _emit(changes, "enum_value_added", path, method, where,
              f"{where} gained enum values {_listing(added)}")


def _string_set(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _listing(values: list) -> str:
    return ", ".join(_value_key(value) for value in values)
