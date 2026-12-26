"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference plus
a boolean :attr:`OpenApiDiffReport.has_breaking_changes` gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and their HTTP methods (``get``, ``put``, ``post``, ...);
* operation ``parameters`` (path-level ones merged in, keyed by
  ``in`` and ``name``), including ``required`` and their ``schema``;
* ``requestBody`` (``required`` flag, media types and schemas);
* ``responses`` status codes, their media types and schemas.

Schemas are compared recursively through ``properties`` and ``items``,
looking at ``type``, ``enum`` and ``required``.  ``$ref`` and the
combinators (``allOf``, ``oneOf``, ...) are not resolved.

A change is *breaking* when an existing client may stop working:

* removed paths, operations, parameters, request media types, response
  status codes, response media types and response properties;
* newly required parameters, request bodies and request properties (added
  as required, or an existing one that became required);
* response properties that stopped being required;
* narrowed enums (values removed, or an enum introduced) and changed types.

Additions of optional parameters, optional request properties, response
properties, endpoints, status codes and enum values are non-breaking, as are
removed request properties and relaxed ``required`` flags on inputs.

Each change carries the API ``path``, the upper-case ``method`` (empty for
path-level changes) and a JSON Pointer ``location`` relative to the
operation, such as ``#/requestBody/content/application~1json/schema``.
Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents."""

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes found, sorted deterministically."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


_Emit = Callable[[str, str, bool, str], None]


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` against ``candidate`` and report every change."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI mappings")

    changes: list[ApiChange] = []
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))

    for path in sorted(set(base_paths) | set(cand_paths)):
        emit = _emitter(changes, path, "")
        if path not in cand_paths:
            emit("path_removed", "#", True, f"path {path} was removed")
            continue
        if path not in base_paths:
            emit("path_added", "#", False, f"path {path} was added")
            continue

        base_item = _mapping(base_paths[path])
        cand_item = _mapping(cand_paths[path])
        for method in HTTP_METHODS:
            emit = _emitter(changes, path, method.upper())
            if method in base_item and method not in cand_item:
                emit("operation_removed", "#", True, f"{method.upper()} {path} was removed")
            elif method in cand_item and method not in base_item:
                emit("operation_added", "#", False, f"{method.upper()} {path} was added")
            elif method in base_item:
                _diff_operation(base_item, cand_item, method, emit)

    return OpenApiDiffReport(tuple(sorted(changes)))


def _emitter(changes: list[ApiChange], path: str, method: str) -> _Emit:
    def emit(kind: str, location: str, breaking: bool, detail: str) -> None:
        changes.append(ApiChange(path, method, location, kind, breaking, detail))

    return emit


def _diff_operation(base_item: Mapping, cand_item: Mapping, method: str, emit: _Emit) -> None:
    base_op = _mapping(base_item[method])
    cand_op = _mapping(cand_item[method])
    _diff_parameters(_parameters(base_item, base_op), _parameters(cand_item, cand_op), emit)
    _diff_request_body(base_op.get("requestBody"), cand_op.get("requestBody"), emit)
    _diff_responses(_mapping(base_op.get("responses")), _mapping(cand_op.get("responses")), emit)


def _parameters(path_item: Mapping, operation: Mapping) -> dict[str, Mapping]:
    """Merge path-level and operation-level parameters, keyed ``in:name``."""
    merged: dict[str, Mapping] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for param in source if isinstance(source, list) else ():
            if isinstance(param, Mapping) and "name" in param:
                merged[f"{param.get('in', '')}:{param['name']}"] = param
    return merged


def _is_required_param(param: Mapping) -> bool:
    return param.get("in") == "path" or bool(param.get("required", False))


def _diff_parameters(base: dict[str, Mapping], cand: dict[str, Mapping], emit: _Emit) -> None:
    for key in sorted(set(base) | set(cand)):
        location = f"#/parameters/{_escape(key)}"
        if key not in cand:
            emit("parameter_removed", location, True, f"parameter {key} was removed")
            continue
        cand_required = _is_required_param(cand[key])
        if key not in base:
            if cand_required:
                emit("required_parameter_added", location, True, f"required parameter {key} was added")
            else:
                emit("optional_parameter_added", location, False, f"optional parameter {key} was added")
            continue
        base_required = _is_required_param(base[key])
        if cand_required and not base_required:
            emit("parameter_became_required", location, True, f"parameter {key} became required")
        elif base_required and not cand_required:
            emit("parameter_became_optional", location, False, f"parameter {key} became optional")
        _diff_schema(base[key].get("schema"), cand[key].get("schema"), "request", f"{location}/schema", emit)


def _diff_request_body(base: Any, cand: Any, emit: _Emit) -> None:
    location = "#/requestBody"
    if base is None and cand is None:
        return
    if cand is None:
        emit("request_body_removed", location, True, "request body was removed")
        return
    cand_required = bool(_mapping(cand).get("required", False))
    if base is None:
        if cand_required:
            emit("required_request_body_added", location, True, "required request body was added")
        else:
            emit("optional_request_body_added", location, False, "optional request body was added")
        return
    base_required = bool(_mapping(base).get("required", False))
    if cand_required and not base_required:
        emit("request_body_became_required", location, True, "request body became required")
    elif base_required and not cand_required:
        emit("request_body_became_optional", location, False, "request body became optional")
    _diff_content(_mapping(base).get("content"), _mapping(cand).get("content"), "request", location, emit)


def _diff_responses(base: Mapping, cand: Mapping, emit: _Emit) -> None:
    base_codes = {str(code): value for code, value in base.items()}
    cand_codes = {str(code): value for code, value in cand.items()}
    for code in sorted(set(base_codes) | set(cand_codes)):
        location = f"#/responses/{code}"
        if code not in cand_codes:
            emit("response_removed", location, True, f"response {code} was removed")
        elif code not in base_codes:
            emit("response_added", location, False, f"response {code} was added")
        else:
            _diff_content(
                _mapping(base_codes[code]).get("content"),
                _mapping(cand_codes[code]).get("content"),
                "response",
                location,
                emit,
            )


def _diff_content(base: Any, cand: Any, direction: str, location: str, emit: _Emit) -> None:
    base_media = _mapping(base)
    cand_media = _mapping(cand)
    for media in sorted(set(base_media) | set(cand_media)):
        media_location = f"{location}/content/{_escape(media)}"
        if media not in cand_media:
            emit("media_type_removed", media_location, True, f"{direction} media type {media} was removed")
        elif media not in base_media:
            emit("media_type_added", media_location, False, f"{direction} media type {media} was added")
        else:
            _diff_schema(
                _mapping(base_media[media]).get("schema"),
                _mapping(cand_media[media]).get("schema"),
                direction,
                f"{media_location}/schema",
                emit,
            )


def _diff_schema(base: Any, cand: Any, direction: str, location: str, emit: _Emit) -> None:
    """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
    base = _mapping(base)
    cand = _mapping(cand)

    if "type" in base and "type" in cand and base["type"] != cand["type"]:
        emit("type_changed", location, True, f"type changed from {base['type']!r} to {cand['type']!r}")

    _diff_enum(base.get("enum"), cand.get("enum"), location, emit)

    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_required = set(_list(base.get("required")))
    cand_required = set(_list(cand.get("required")))
    is_request = direction == "request"

    for name in sorted(set(base_props) | set(cand_props)):
        prop_location = f"{location}/properties/{_escape(name)}"
        if name not in cand_props:
            emit("property_removed", prop_location, not is_request, f"{direction} property {name} was removed")
        elif name not in base_props:
            if is_request and name in cand_required:
                emit("required_property_added", prop_location, True, f"required request property {name} was added")
            else:
                emit("optional_property_added", prop_location, False, f"{direction} property {name} was added")
        else:
            if name in cand_required and name not in base_required:
                detail = f"{direction} property {name} became required"
                emit("property_became_required", prop_location, is_request, detail)
            elif name in base_required and name not in cand_required:
                detail = f"{direction} property {name} became optional"
                emit("property_became_optional", prop_location, not is_request, detail)
            _diff_schema(base_props[name], cand_props[name], direction, prop_location, emit)

    if isinstance(base.get("items"), Mapping) and isinstance(cand.get("items"), Mapping):
        _diff_schema(base["items"], cand["items"], direction, f"{location}/items", emit)


def _diff_enum(base: Any, cand: Any, location: str, emit: _Emit) -> None:
    if base is None and cand is None:
        return
    if cand is None:
        emit("enum_widened", location, False, "enum restriction was removed")
        return
    if base is None:
        emit("enum_narrowed", location, True, "enum restriction was added")
        return
    removed = [value for value in _list(base) if value not in _list(cand)]
    added = [value for value in _list(cand) if value not in _list(base)]
    if removed:
        emit("enum_narrowed", location, True, f"enum values removed: {sorted(map(repr, removed))}")
    if added:
        emit("enum_widened", location, False, f"enum values added: {sorted(map(repr, added))}")


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list:
    return list(value) if isinstance(value, (list, tuple)) else []


def _escape(segment: str) -> str:
    """Escape one JSON Pointer reference token."""
    return str(segment).replace("~", "~0").replace("/", "~1")
