"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (already-parsed mappings) and returns an :class:`OpenApiDiff` holding
deterministic, sorted :class:`ChangeRecord` entries and the boolean gate
verdict ``has_breaking_changes``.

Compared subset:

- paths and HTTP methods (``get``, ``put``, ``post``, ``delete``, ``options``,
  ``head``, ``patch``, ``trace``);
- parameters, merged from path-level and operation-level ``parameters``,
  keyed by ``(in, name)``; a path parameter is required unless it says otherwise;
- request bodies and their media types;
- responses keyed by status code (``default`` included) and their media types;
- schemas: ``type``, ``enum`` (order-insensitive), ``items``, ``properties``
  and the object-level ``required`` list, recursively.  Local ``$ref`` pointers
  (``#/...``) are followed in each document; cycles are cut.

Other keywords (``format``, ``allOf``, ``additionalProperties``, ...) are not
compared.

Classification rules:

- Removing a path, method, response status, response media type or response
  property is breaking.  Removing a parameter is breaking.  Removing a request
  field or request body is not: the server ignores the input.  Additions of paths,
  methods, statuses, media types, response properties, optional parameters and
  optional request fields are not breaking.
- A parameter or request field that becomes required, or a new required
  parameter, request field or request body, is breaking.  The reverse is not.
- For responses, a property that stops being guaranteed (required becomes
  optional) is breaking, and one that becomes guaranteed is not.
- A changed ``type`` is breaking.  Adding a ``type``, ``enum`` or ``items``
  constraint where there was none is breaking, as is removing a value from an
  ``enum``.  Removing such a constraint, or adding a value to an ``enum``, is not.
  These rules apply to requests and responses alike.

Malformed input raises :class:`TypeError` for non-mapping nodes and
:class:`ValueError` for an unsupported ``openapi`` version, an unsupported or
unresolvable ``$ref``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["ChangeRecord", "OpenApiDiff", "compare_openapi"]

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")
_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` locate the operation (``""`` when not applicable).
    ``location`` names the part of the operation, for example ``parameter:query:limit``,
    ``request_body:application/json`` or ``response:200:application/json``.
    ``field`` is the dotted property path inside a schema (``[]`` marks items).
    """

    path: str
    method: str
    location: str
    field: str
    kind: str
    message: str
    breaking: bool


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every difference."""
    for name, doc in (("base", base), ("candidate", candidate)):
        _check_document(name, doc)
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiff(changes=tuple(sorted(differ.changes)))


def _check_document(name: str, doc: Any) -> None:
    if not isinstance(doc, Mapping):
        raise TypeError(f"{name} OpenAPI document must be a mapping")
    version = doc.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{name} document is not OpenAPI 3.x: {version!r}")


def _mapping(value: Any, what: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping")
    return value


def _resolve(node: Any, root: Mapping[str, Any]) -> tuple[Mapping[str, Any], str | None]:
    """Follow local ``$ref`` pointers.  Returns the node and the first ref name."""
    if node is None:
        return {}, None
    if not isinstance(node, Mapping):
        raise TypeError("schema, parameter and response nodes must be mappings")
    first_ref: str | None = None
    seen: list[str] = []
    while "$ref" in node:
        target = node["$ref"]
        if not isinstance(target, str) or not target.startswith("#/"):
            raise ValueError(f"unsupported $ref: {target!r}")
        if target in seen:
            raise ValueError(f"circular $ref chain at {target}")
        seen.append(target)
        if first_ref is None:
            first_ref = target
        node = _lookup(root, target)
    return node, first_ref


def _lookup(root: Mapping[str, Any], pointer: str) -> Mapping[str, Any]:
    current: Any = root
    for segment in pointer[2:].split("/"):
        key = segment.replace("~1", "/").replace("~0", "~")
        if not isinstance(current, Mapping) or key not in current:
            raise ValueError(f"unresolved $ref: {pointer}")
        current = current[key]
    if not isinstance(current, Mapping):
        raise ValueError(f"$ref does not point to a mapping: {pointer}")
    return current


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _values_repr(values: list[Any]) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base_root = base
        self.cand_root = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self,
        breaking: bool,
        kind: str,
        message: str,
        *,
        path: str = "",
        method: str = "",
        location: str = "",
        field: str = "",
    ) -> None:
        self.changes.append(
            ChangeRecord(
                path=path,
                method=method,
                location=location,
                field=field,
                kind=kind,
                message=message,
                breaking=breaking,
            )
        )

    # ----- paths and operations -------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base_root.get("paths"), "paths")
        cand_paths = _mapping(self.cand_root.get("paths"), "paths")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self.add(True, "path_removed", f"path {path} removed", path=path)
            elif path not in base_paths:
                self.add(False, "path_added", f"path {path} added", path=path)
            else:
                self._compare_path_item(
                    path,
                    _mapping(base_paths[path], f"path item {path}"),
                    _mapping(cand_paths[path], f"path item {path}"),
                )

    def _compare_path_item(
        self, path: str, base_item: Mapping[str, Any], cand_item: Mapping[str, Any]
    ) -> None:
        base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                self.add(True, "operation_removed", f"{method.upper()} removed",
                         path=path, method=method)
            elif method not in base_ops:
                self.add(False, "operation_added", f"{method.upper()} added",
                         path=path, method=method)
            else:
                self._compare_operation(
                    path,
                    method,
                    base_item,
                    cand_item,
                    _mapping(base_ops[method], f"operation {method}"),
                    _mapping(cand_ops[method], f"operation {method}"),
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping[str, Any],
        cand_item: Mapping[str, Any],
        base_op: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        self._compare_parameters(
            path, method,
            _parameter_map(base_item, base_op, self.base_root),
            _parameter_map(cand_item, cand_op, self.cand_root),
        )
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # ----- parameters ------------------------------------------------------

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[Any, Any], Mapping[str, Any]],
        cand_params: dict[tuple[Any, Any], Mapping[str, Any]],
    ) -> None:
        for key in sorted(set(base_params) | set(cand_params), key=repr):
            location = f"parameter:{key[0]}:{key[1]}"
            base_p = base_params.get(key)
            cand_p = cand_params.get(key)
            if cand_p is None:
                self.add(True, "parameter_removed", f"parameter {location} removed",
                         path=path, method=method, location=location)
            elif base_p is None:
                if _is_required(cand_p):
                    self.add(True, "parameter_added_required",
                             f"required parameter {location} added",
                             path=path, method=method, location=location)
                else:
                    self.add(False, "parameter_added", f"optional parameter {location} added",
                             path=path, method=method, location=location)
            else:
                base_req, cand_req = _is_required(base_p), _is_required(cand_p)
                if not base_req and cand_req:
                    self.add(True, "parameter_became_required",
                             f"parameter {location} became required",
                             path=path, method=method, location=location)
                elif base_req and not cand_req:
                    self.add(False, "parameter_became_optional",
                             f"parameter {location} became optional",
                             path=path, method=method, location=location)
                self._schema(base_p.get("schema"), cand_p.get("schema"), _REQUEST,
                             (path, method, location), "", frozenset())

    # ----- request body and responses --------------------------------------

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        site = (path, method, "request_body")
        base_raw, cand_raw = base_op.get("requestBody"), cand_op.get("requestBody")
        if base_raw is None and cand_raw is None:
            return
        if base_raw is None:
            body, _ = _resolve(cand_raw, self.cand_root)
            if body.get("required") is True:
                self.add(True, "request_body_added_required", "required request body added",
                         path=path, method=method, location="request_body")
            else:
                self.add(False, "request_body_added", "optional request body added",
                         path=path, method=method, location="request_body")
            return
        if cand_raw is None:
            self.add(False, "request_body_removed", "request body removed",
                     path=path, method=method, location="request_body")
            return
        base_body, _ = _resolve(base_raw, self.base_root)
        cand_body, _ = _resolve(cand_raw, self.cand_root)
        base_req = base_body.get("required") is True
        cand_req = cand_body.get("required") is True
        if not base_req and cand_req:
            self.add(True, "request_body_became_required", "request body became required",
                     path=path, method=method, location="request_body")
        elif base_req and not cand_req:
            self.add(False, "request_body_became_optional", "request body became optional",
                     path=path, method=method, location="request_body")
        self._content(
            _mapping(base_body.get("content"), "requestBody.content"),
            _mapping(cand_body.get("content"), "requestBody.content"),
            _REQUEST, site,
        )

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping[str, Any], cand_op: Mapping[str, Any]
    ) -> None:
        base_resp = {str(k): v for k, v in _mapping(base_op.get("responses"), "responses").items()}
        cand_resp = {str(k): v for k, v in _mapping(cand_op.get("responses"), "responses").items()}
        for status in sorted(set(base_resp) | set(cand_resp)):
            location = f"response:{status}"
            if status not in cand_resp:
                self.add(True, "response_removed", f"response {status} removed",
                         path=path, method=method, location=location)
                continue
            if status not in base_resp:
                self.add(False, "response_added", f"response {status} added",
                         path=path, method=method, location=location)
                continue
            base_r, _ = _resolve(base_resp[status], self.base_root)
            cand_r, _ = _resolve(cand_resp[status], self.cand_root)
            self._content(
                _mapping(base_r.get("content"), f"{location}.content"),
                _mapping(cand_r.get("content"), f"{location}.content"),
                _RESPONSE, (path, method, location),
            )

    def _content(
        self,
        base_content: Mapping[str, Any],
        cand_content: Mapping[str, Any],
        direction: str,
        site: tuple[str, str, str],
    ) -> None:
        path, method, prefix = site
        for media in sorted(set(base_content) | set(cand_content)):
            location = f"{prefix}:{media}"
            if media not in cand_content:
                self.add(True, f"{direction}_media_type_removed",
                         f"{direction} media type {media} removed",
                         path=path, method=method, location=location)
            elif media not in base_content:
                self.add(False, f"{direction}_media_type_added",
                         f"{direction} media type {media} added",
                         path=path, method=method, location=location)
            else:
                base_m = _mapping(base_content[media], location)
                cand_m = _mapping(cand_content[media], location)
                self._schema(base_m.get("schema"), cand_m.get("schema"), direction,
                             (path, method, location), "", frozenset())

    # ----- schemas ---------------------------------------------------------

    def _schema(
        self,
        base_node: Any,
        cand_node: Any,
        direction: str,
        site: tuple[str, str, str],
        field: str,
        active: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base, base_ref = _resolve(base_node, self.base_root)
        cand, cand_ref = _resolve(cand_node, self.cand_root)
        if base_ref is not None and cand_ref is not None:
            if (base_ref, cand_ref) in active:
                return
            active = active | {(base_ref, cand_ref)}
        path, method, location = site

        def add(breaking: bool, kind: str, message: str) -> None:
            self.add(breaking, kind, message, path=path, method=method,
                     location=location, field=field)

        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            add(True, "type_changed", f"type changed from {base_type} to {cand_type}")
            return
        if base_type is None and cand_type is not None:
            add(True, "type_added", f"type {cand_type} added")
        elif base_type is not None and cand_type is None:
            add(False, "type_removed", f"type {base_type} removed")

        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if base_enum is None and cand_enum is not None:
            add(True, "enum_added", "enum constraint added")
        elif base_enum is not None and cand_enum is None:
            add(False, "enum_removed", "enum constraint removed")
        elif base_enum is not None and cand_enum is not None:
            removed = [v for v in base_enum if v not in cand_enum]
            added = [v for v in cand_enum if v not in base_enum]
            if removed:
                add(True, "enum_value_removed", f"enum values removed: {_values_repr(removed)}")
            if added:
                add(False, "enum_value_added", f"enum values added: {_values_repr(added)}")

        base_items, cand_items = base.get("items"), cand.get("items")
        if base_items is None and cand_items is not None:
            add(True, "items_added", "items constraint added")
        elif base_items is not None and cand_items is None:
            add(False, "items_removed", "items constraint removed")
        elif base_items is not None and cand_items is not None:
            self._schema(base_items, cand_items, direction, site, field + "[]", active)

        base_props = _mapping(base.get("properties"), "properties")
        cand_props = _mapping(cand.get("properties"), "properties")
        base_req = set(base.get("required") or [])
        cand_req = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            sub = _join(field, name)
            if name not in cand_props:
                if direction == _REQUEST:
                    self._field_add(False, "request_field_removed",
                                    f"request field {sub} removed", site, sub)
                else:
                    self._field_add(True, "response_property_removed",
                                    f"response property {sub} removed", site, sub)
            elif name not in base_props:
                if direction == _REQUEST and name in cand_req:
                    self._field_add(True, "request_field_added_required",
                                    f"required request field {sub} added", site, sub)
                elif direction == _REQUEST:
                    self._field_add(False, "request_field_added",
                                    f"optional request field {sub} added", site, sub)
                else:
                    self._field_add(False, "response_property_added",
                                    f"response property {sub} added", site, sub)
            else:
                was, now = name in base_req, name in cand_req
                if not was and now:
                    if direction == _REQUEST:
                        self._field_add(True, "request_field_became_required",
                                        f"request field {sub} became required", site, sub)
                    else:
                        self._field_add(False, "response_property_became_required",
                                        f"response property {sub} became required", site, sub)
                elif was and not now:
                    if direction == _REQUEST:
                        self._field_add(False, "request_field_became_optional",
                                        f"request field {sub} became optional", site, sub)
                    else:
                        self._field_add(True, "response_property_became_optional",
                                        f"response property {sub} became optional", site, sub)
                self._schema(base_props[name], cand_props[name], direction, site, sub, active)

    def _field_add(
        self,
        breaking: bool,
        kind: str,
        message: str,
        site: tuple[str, str, str],
        field: str,
    ) -> None:
        path, method, location = site
        self.add(breaking, kind, message, path=path, method=method,
                 location=location, field=field)


def _is_required(param: Mapping[str, Any]) -> bool:
    if "required" in param:
        return param["required"] is True
    return param.get("in") == "path"


def _parameter_map(
    path_item: Mapping[str, Any], operation: Mapping[str, Any], root: Mapping[str, Any]
) -> dict[tuple[Any, Any], Mapping[str, Any]]:
    """Effective parameters: path-level entries overridden by operation-level ones."""
    merged: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for raw in source or []:
            param, _ = _resolve(raw, root)
            merged[(param.get("in"), param.get("name"))] = param
    return merged
