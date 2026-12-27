"""Compare two OpenAPI 3.x documents and classify breaking vs non-breaking changes.

Pure standard library.  :func:`compare_openapi` takes a *base* and a
*candidate* document (mappings, as returned by :func:`json.loads`) and
returns an :class:`OpenApiDiffReport` holding one :class:`ChangeRecord` per
difference.  The report exposes ``has_breaking_changes``, the gate verdict.

Compared (subset of OpenAPI 3.x):

- paths and HTTP methods (``get``, ``put``, ``post``, ``delete``,
  ``options``, ``head``, ``patch``, ``trace``);
- parameters, merged per operation from path-level and operation-level
  ``parameters`` and identified by ``(in, name)``; a path parameter is always
  required;
- ``requestBody`` (required flag and media types);
- response status codes and their media types;
- schemas of request and response media types: ``properties``, ``required``,
  ``type``, ``enum`` and ``items``, recursively, so nested object and array
  fields are compared too.  Local ``$ref`` pointers (``#/...``) are resolved
  in the document they came from; recursive schemas are compared once.

Classification (direction matters for schemas):

``breaking``
    removed path, method, parameter, request body, media type, status code
    or schema field; a new required parameter or request field; a parameter
    or request body or request field that became required; an optional
    request field or response field that became optional; a changed
    ``type`` (either side, any direction); a narrowed ``enum`` (a value was
    removed, or an enum was added where there was none).  Narrowed enums are
    breaking for responses as well as requests.
``non-breaking``
    added path, method, status code, media type, parameter (optional),
    request body (optional), or schema field (optional, or any field in a
    response); a parameter, request body or request field that became
    optional; a response field that became required; a widened ``enum``
    (a value was added, or the enum was removed altogether).

Not handled: ``allOf``/``oneOf``/``anyOf`` composition, ``additionalProperties``,
response headers and security requirements.  Schemas are compared as written.

Output is sorted by path, method, status, parameter, media type, field, kind
and detail, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``kind`` names the change (for example ``path_removed`` or
    ``field_enum_narrowed``).  ``breaking`` is its classification.
    ``method`` is lower-case; ``status`` is the response status code as a
    string; ``parameter`` is ``"in:name"``; ``media_type`` is the content
    type; ``field`` is the dotted schema path (``owner.name``, with ``[]``
    for array items).  Fields that do not apply are ``None``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None = None
    status: str | None = None
    parameter: str | None = None
    media_type: str | None = None
    field: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [asdict(change) for change in self.changes],
        }


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = sorted(differ.changes, key=_sort_key)
    return OpenApiDiffReport(changes=tuple(changes))


def _sort_key(change: ChangeRecord) -> tuple[str, ...]:
    return (
        change.path,
        change.method or "",
        change.status or "",
        change.parameter or "",
        change.media_type or "",
        change.field or "",
        change.kind,
        change.detail,
    )


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emit(self, kind: str, breaking: bool, path: str, detail: str = "", **where: str | None) -> None:
        self.changes.append(ChangeRecord(kind=kind, breaking=breaking, path=path, detail=detail, **where))

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        cand_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self.emit("path_removed", True, path, "path removed")
            elif path not in base_paths:
                self.emit("path_added", False, path, "path added")
            else:
                self._compare_path_item(path, _mapping(base_paths[path]), _mapping(cand_paths[path]))

    def _compare_path_item(self, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]) -> None:
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self.emit("operation_removed", True, path, "operation removed", method=method)
            elif in_cand and not in_base:
                self.emit("operation_added", False, path, "operation added", method=method)
            elif in_base and in_cand:
                self._compare_operation(path, method, base_item, cand_item)

    def _compare_operation(
        self, path: str, method: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]
    ) -> None:
        base_op = _mapping(base_item[method])
        cand_op = _mapping(cand_item[method])
        self._compare_parameters(path, method, self._params(self.base, base_item, base_op), self._params(self.candidate, cand_item, cand_op))
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # -- parameters -----------------------------------------------------------

    def _params(self, doc: Mapping[str, Any], item: Mapping[str, Any], op: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
        merged: dict[tuple[str, str], Mapping[str, Any]] = {}
        for source in (item.get("parameters"), op.get("parameters")):
            if not isinstance(source, list):
                continue
            for raw in source:
                param = _resolve(doc, raw)
                name = param.get("name")
                location = param.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    merged[(location, name)] = param
        return merged

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base: Mapping[tuple[str, str], Mapping[str, Any]],
        cand: Mapping[tuple[str, str], Mapping[str, Any]],
    ) -> None:
        for key in sorted(set(base) | set(cand)):
            label = f"{key[0]}:{key[1]}"
            where = {"method": method, "parameter": label}
            if key not in cand:
                self.emit("parameter_removed", True, path, "parameter removed", **where)
                continue
            if key not in base:
                if _parameter_required(cand[key]):
                    self.emit("parameter_added_required", True, path, "required parameter added", **where)
                else:
                    self.emit("parameter_added_optional", False, path, "optional parameter added", **where)
                continue
            was_required = _parameter_required(base[key])
            now_required = _parameter_required(cand[key])
            if not was_required and now_required:
                self.emit("parameter_required", True, path, "parameter became required", **where)
            elif was_required and not now_required:
                self.emit("parameter_optional", False, path, "parameter became optional", **where)
            base_schema = _resolve(self.base, base[key].get("schema"))
            cand_schema = _resolve(self.candidate, cand[key].get("schema"))
            for short, breaking, detail in _scalar_checks(base_schema, cand_schema):
                self.emit(f"parameter_{short}", breaking, path, detail, **where)

    # -- request body and responses -------------------------------------------

    def _compare_request_body(self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody")) if "requestBody" in base_op else None
        cand_body = _resolve(self.candidate, cand_op.get("requestBody")) if "requestBody" in cand_op else None
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            required = _is_required(cand_body)
            self.emit(
                "request_body_added_required" if required else "request_body_added_optional",
                required,
                path,
                "request body added",
                method=method,
            )
            return
        if cand_body is None:
            self.emit("request_body_removed", True, path, "request body removed", method=method)
            return
        was_required = _is_required(base_body)
        now_required = _is_required(cand_body)
        if not was_required and now_required:
            self.emit("request_body_required", True, path, "request body became required", method=method)
        elif was_required and not now_required:
            self.emit("request_body_optional", False, path, "request body became optional", method=method)
        self._compare_content(path, method, None, _mapping(base_body.get("content")), _mapping(cand_body.get("content")), _REQUEST)

    def _compare_responses(self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]) -> None:
        base_resps = {str(key): value for key, value in _mapping(base_op.get("responses")).items()}
        cand_resps = {str(key): value for key, value in _mapping(cand_op.get("responses")).items()}
        for status in sorted(set(base_resps) | set(cand_resps)):
            if status not in cand_resps:
                self.emit("status_removed", True, path, "response status removed", method=method, status=status)
            elif status not in base_resps:
                self.emit("status_added", False, path, "response status added", method=method, status=status)
            else:
                base_resp = _resolve(self.base, base_resps[status])
                cand_resp = _resolve(self.candidate, cand_resps[status])
                self._compare_content(
                    path, method, status, _mapping(base_resp.get("content")), _mapping(cand_resp.get("content")), _RESPONSE
                )

    def _compare_content(
        self,
        path: str,
        method: str,
        status: str | None,
        base: Mapping[str, Any],
        cand: Mapping[str, Any],
        direction: str,
    ) -> None:
        for media_type in sorted(set(base) | set(cand)):
            where = {"method": method, "status": status, "media_type": media_type}
            if media_type not in cand:
                self.emit("media_type_removed", True, path, "media type removed", **where)
            elif media_type not in base:
                self.emit("media_type_added", False, path, "media type added", **where)
            else:
                self._compare_schema(
                    path,
                    _resolve(self.base, _mapping(base[media_type]).get("schema")),
                    _resolve(self.candidate, _mapping(cand[media_type]).get("schema")),
                    direction,
                    where,
                    field="",
                    active=frozenset(),
                )

    # -- schemas --------------------------------------------------------------

    def _compare_schema(
        self,
        path: str,
        base: Mapping[str, Any],
        cand: Mapping[str, Any],
        direction: str,
        where: Mapping[str, str | None],
        field: str,
        active: frozenset[tuple[int, int]],
    ) -> None:
        key = (id(base), id(cand))
        if key in active:
            return
        active = active | {key}
        where_field = {**where, "field": field or None}
        for short, breaking, detail in _scalar_checks(base, cand):
            self.emit(f"field_{short}", breaking, path, detail, **where_field)

        base_props = _mapping(base.get("properties"))
        cand_props = _mapping(cand.get("properties"))
        base_req = _required_names(base)
        cand_req = _required_names(cand)
        for name in sorted(set(base_props) | set(cand_props)):
            sub = _join(field, name)
            sub_where = {**where, "field": sub}
            if name not in cand_props:
                self.emit("field_removed", True, path, f"field {sub} removed", **sub_where)
                continue
            if name not in base_props:
                if direction == _REQUEST and name in cand_req:
                    self.emit("field_added_required", True, path, f"required field {sub} added", **sub_where)
                else:
                    self.emit("field_added", False, path, f"field {sub} added", **sub_where)
                continue
            was_required = name in base_req
            now_required = name in cand_req
            if not was_required and now_required:
                breaking = direction == _REQUEST
                self.emit("field_required", breaking, path, f"field {sub} became required", **sub_where)
            elif was_required and not now_required:
                breaking = direction == _RESPONSE
                self.emit("field_optional", breaking, path, f"field {sub} became optional", **sub_where)
            self._compare_schema(
                path,
                _resolve(self.base, base_props[name]),
                _resolve(self.candidate, cand_props[name]),
                direction,
                where,
                sub,
                active,
            )

        if "items" in base or "items" in cand:
            self._compare_schema(
                path,
                _resolve(self.base, base.get("items")),
                _resolve(self.candidate, cand.get("items")),
                direction,
                where,
                _join(field, "[]"),
                active,
            )


# -- helpers ------------------------------------------------------------------


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _is_required(node: Mapping[str, Any]) -> bool:
    return node.get("required") is True


def _parameter_required(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or _is_required(param)


def _required_names(schema: Mapping[str, Any]) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _join(parent: str, child: str) -> str:
    if not parent:
        return child
    if child.startswith("[]"):
        return parent + child
    return f"{parent}.{child}"


def _canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _type_key(value: Any) -> str | None:
    if isinstance(value, list):
        return _canon(sorted(str(item) for item in value))
    if value is None:
        return None
    return _canon(value)


def _enum_values(schema: Mapping[str, Any]) -> set[str] | None:
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {_canon(value) for value in values}


def _scalar_checks(base: Mapping[str, Any], cand: Mapping[str, Any]) -> Iterable[tuple[str, bool, str]]:
    """Yield ``(short_kind, breaking, detail)`` for type and enum differences."""
    if _type_key(base.get("type")) != _type_key(cand.get("type")):
        yield (
            "type_changed",
            True,
            f"type changed from {_canon(base.get('type'))} to {_canon(cand.get('type'))}",
        )
    base_enum = _enum_values(base)
    cand_enum = _enum_values(cand)
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        yield ("enum_narrowed", True, "enum added")
        return
    if cand_enum is None:
        yield ("enum_widened", False, "enum removed")
        return
    removed = base_enum - cand_enum
    added = cand_enum - base_enum
    if removed:
        yield ("enum_narrowed", True, f"enum values removed: {sorted(removed)}")
    if added:
        yield ("enum_widened", False, f"enum values added: {sorted(added)}")


def _resolve(doc: Mapping[str, Any], node: Any) -> Mapping[str, Any]:
    """Follow local ``#/...`` ``$ref`` pointers in ``doc``; non-mappings become ``{}``."""
    seen = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str) and seen < 32:
        ref = node["$ref"]
        if not ref.startswith("#/"):
            break
        target: Any = doc
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and part in target:
                target = target[part]
            else:
                return node
        node = target
        seen += 1
    return node if isinstance(node, Mapping) else {}
