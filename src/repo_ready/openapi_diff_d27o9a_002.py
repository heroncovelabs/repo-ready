"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` takes the *base* and *candidate*
documents (mappings, as returned by :func:`json.loads`) and returns an
:class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per difference,
sorted deterministically, plus the boolean gate verdict
:attr:`OpenApiDiffReport.has_breaking_changes`.

Scope: the comparison covers ``paths``, HTTP methods, parameters, request
bodies, request and response schema fields (``properties``, ``items``,
``required``, ``type``, ``enum``) and response status codes.  Other schema
keywords (``allOf``, ``oneOf``, ``format``, ``nullable``, ...) are not
compared.  Only local ``$ref`` pointers (``#/...``) are resolved.

Direction matters.  Request schemas describe what a client may send and
response schemas describe what a client receives, so the same edit can be
breaking in one and harmless in the other.  The rules are:

Breaking
    * a path or an HTTP method removed;
    * a status code, or a media type of a request body or response, removed;
    * a parameter that is newly required, or became required;
    * a request body that is newly required, or became required;
    * a request field that is newly required, or became required;
    * a response property removed (at any depth);
    * an ``enum`` that narrowed: a value removed, or an ``enum`` added to a
      schema that had none;
    * a changed ``type`` (including a parameter's or field's type).

Non-breaking
    * a path, method, status code, media type or request body added;
    * a request body removed, or made optional;
    * an optional parameter added, a parameter removed, or a parameter made
      optional;
    * an optional request field added, a request field removed, or made
      optional;
    * a response property added;
    * an ``enum`` that widened: a value added, or the ``enum`` removed.

Parameters are request input.  A parameter is required when its ``required``
field is ``true`` or its location is ``path``.  Path-level parameters are
inherited and overridden by an operation's parameter with the same name and
location.

Changes are sorted by path, method, target, kind and detail, so the report
depends only on the documents' contents, not on key order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

# Change kinds.  Each has a fixed breaking/non-breaking classification below.
PATH_REMOVED = "path_removed"
PATH_ADDED = "path_added"
OPERATION_REMOVED = "operation_removed"
OPERATION_ADDED = "operation_added"
PARAMETER_REMOVED = "parameter_removed"
PARAMETER_ADDED = "parameter_added"
PARAMETER_ADDED_REQUIRED = "parameter_added_required"
PARAMETER_MADE_REQUIRED = "parameter_made_required"
PARAMETER_MADE_OPTIONAL = "parameter_made_optional"
REQUEST_BODY_ADDED = "request_body_added"
REQUEST_BODY_ADDED_REQUIRED = "request_body_added_required"
REQUEST_BODY_REMOVED = "request_body_removed"
REQUEST_BODY_MADE_REQUIRED = "request_body_made_required"
REQUEST_BODY_MADE_OPTIONAL = "request_body_made_optional"
REQUEST_MEDIA_TYPE_ADDED = "request_media_type_added"
REQUEST_MEDIA_TYPE_REMOVED = "request_media_type_removed"
REQUEST_FIELD_ADDED = "request_field_added"
REQUEST_FIELD_ADDED_REQUIRED = "request_field_added_required"
REQUEST_FIELD_REMOVED = "request_field_removed"
REQUEST_FIELD_MADE_REQUIRED = "request_field_made_required"
REQUEST_FIELD_MADE_OPTIONAL = "request_field_made_optional"
RESPONSE_ADDED = "response_added"
RESPONSE_REMOVED = "response_removed"
RESPONSE_MEDIA_TYPE_ADDED = "response_media_type_added"
RESPONSE_MEDIA_TYPE_REMOVED = "response_media_type_removed"
RESPONSE_PROPERTY_ADDED = "response_property_added"
RESPONSE_PROPERTY_REMOVED = "response_property_removed"
ENUM_NARROWED = "enum_narrowed"
ENUM_WIDENED = "enum_widened"
TYPE_CHANGED = "type_changed"

#: Whether each kind breaks existing clients.
_BREAKING_KINDS: dict[str, bool] = {
    PATH_REMOVED: True,
    PATH_ADDED: False,
    OPERATION_REMOVED: True,
    OPERATION_ADDED: False,
    PARAMETER_REMOVED: False,
    PARAMETER_ADDED: False,
    PARAMETER_ADDED_REQUIRED: True,
    PARAMETER_MADE_REQUIRED: True,
    PARAMETER_MADE_OPTIONAL: False,
    REQUEST_BODY_ADDED: False,
    REQUEST_BODY_ADDED_REQUIRED: True,
    REQUEST_BODY_REMOVED: False,
    REQUEST_BODY_MADE_REQUIRED: True,
    REQUEST_BODY_MADE_OPTIONAL: False,
    REQUEST_MEDIA_TYPE_ADDED: False,
    REQUEST_MEDIA_TYPE_REMOVED: True,
    REQUEST_FIELD_ADDED: False,
    REQUEST_FIELD_ADDED_REQUIRED: True,
    REQUEST_FIELD_REMOVED: False,
    REQUEST_FIELD_MADE_REQUIRED: True,
    REQUEST_FIELD_MADE_OPTIONAL: False,
    RESPONSE_ADDED: False,
    RESPONSE_REMOVED: True,
    RESPONSE_MEDIA_TYPE_ADDED: False,
    RESPONSE_MEDIA_TYPE_REMOVED: True,
    RESPONSE_PROPERTY_ADDED: False,
    RESPONSE_PROPERTY_REMOVED: True,
    ENUM_NARROWED: True,
    ENUM_WIDENED: False,
    TYPE_CHANGED: True,
}

#: Every change kind, in a stable order.
CHANGE_KINDS = tuple(_BREAKING_KINDS)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"
_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` names the element inside the operation (for example
    ``parameter query:limit``, ``requestBody[application/json].address.zip``
    or ``responses[404]``); it is empty for path and method changes.
    ``breaking`` is derived from ``kind``.
    """

    path: str
    method: str | None
    target: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """``True`` when at least one change breaks existing clients."""
        return any(change.breaking for change in self.changes)


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every difference.

    Raises :class:`TypeError` if either document is not a mapping and
    :class:`ValueError` if a ``$ref`` cannot be resolved locally.
    """
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    ordered = sorted(differ.changes, key=_sort_key)
    return OpenApiDiffReport(changes=tuple(ordered))


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method or "", change.target, change.kind, change.detail)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _resolve(doc: Mapping[str, Any], node: Any) -> Mapping[str, Any]:
    """Follow local ``$ref`` pointers in ``doc`` and return a mapping (``{}`` if absent)."""
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local '#/...' pointers are supported")
        target: Any = doc
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or key not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[key]
        node = target
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too deep at {ref!r}")
    return _as_mapping(node)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def _add(self, path: str, method: str | None, target: str, kind: str, detail: str) -> None:
        self.changes.append(
            OpenApiChange(
                path=path,
                method=method,
                target=target,
                kind=kind,
                breaking=_BREAKING_KINDS[kind],
                detail=detail,
            )
        )

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _as_mapping(self.base.get("paths"))
        cand_paths = _as_mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add(path, None, "", PATH_REMOVED, "path removed")
            elif path not in base_paths:
                self._add(path, None, "", PATH_ADDED, "path added")
            else:
                self._compare_path_item(path, base_paths[path], cand_paths[path])

    def _compare_path_item(self, path: str, base_raw: Any, cand_raw: Any) -> None:
        base_item = _resolve(self.base, base_raw)
        cand_item = _resolve(self.candidate, cand_raw)
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_cand = method in cand_item
            if in_base and not in_cand:
                self._add(path, method, "", OPERATION_REMOVED, "operation removed")
            elif in_cand and not in_base:
                self._add(path, method, "", OPERATION_ADDED, "operation added")
            elif in_base and in_cand:
                self._compare_operation(path, method, base_item, cand_item)

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping[str, Any],
        cand_item: Mapping[str, Any],
    ) -> None:
        base_op = _as_mapping(base_item[method])
        cand_op = _as_mapping(cand_item[method])
        self._compare_parameters(path, method, base_item, base_op, cand_item, cand_op)
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # -- parameters -----------------------------------------------------------

    def _parameters(
        self,
        doc: Mapping[str, Any],
        item: Mapping[str, Any],
        op: Mapping[str, Any],
    ) -> dict[tuple[str, str], Mapping[str, Any]]:
        merged: dict[tuple[str, str], Mapping[str, Any]] = {}
        for raw in _as_list(item.get("parameters")) + _as_list(op.get("parameters")):
            param = _resolve(doc, raw)
            location = param.get("in")
            name = param.get("name")
            if isinstance(location, str) and isinstance(name, str):
                merged[(location, name)] = param
        return merged

    @staticmethod
    def _is_required_param(param: Mapping[str, Any]) -> bool:
        return param.get("in") == "path" or param.get("required") is True

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping[str, Any],
        base_op: Mapping[str, Any],
        cand_item: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        base_params = self._parameters(self.base, base_item, base_op)
        cand_params = self._parameters(self.candidate, cand_item, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            target = f"parameter {location}:{name}"
            if key not in cand_params:
                self._add(path, method, target, PARAMETER_REMOVED, "parameter removed")
                continue
            cand_param = cand_params[key]
            if key not in base_params:
                if self._is_required_param(cand_param):
                    self._add(path, method, target, PARAMETER_ADDED_REQUIRED, "required parameter added")
                else:
                    self._add(path, method, target, PARAMETER_ADDED, "optional parameter added")
                continue
            base_param = base_params[key]
            was_required = self._is_required_param(base_param)
            is_required = self._is_required_param(cand_param)
            if not was_required and is_required:
                self._add(path, method, target, PARAMETER_MADE_REQUIRED, "parameter made required")
            elif was_required and not is_required:
                self._add(path, method, target, PARAMETER_MADE_OPTIONAL, "parameter made optional")
            self._diff_schema(
                path,
                method,
                target,
                base_param.get("schema"),
                cand_param.get("schema"),
                _REQUEST,
            )

    # -- request bodies -------------------------------------------------------

    def _compare_request_body(
        self,
        path: str,
        method: str,
        base_op: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        target = "requestBody"
        in_base = base_op.get("requestBody") is not None
        in_cand = cand_op.get("requestBody") is not None
        if not in_base and not in_cand:
            return
        if not in_base:
            body = _resolve(self.candidate, cand_op["requestBody"])
            if body.get("required") is True:
                self._add(path, method, target, REQUEST_BODY_ADDED_REQUIRED, "required request body added")
            else:
                self._add(path, method, target, REQUEST_BODY_ADDED, "optional request body added")
            return
        if not in_cand:
            self._add(path, method, target, REQUEST_BODY_REMOVED, "request body removed")
            return
        base_body = _resolve(self.base, base_op["requestBody"])
        cand_body = _resolve(self.candidate, cand_op["requestBody"])
        was_required = base_body.get("required") is True
        is_required = cand_body.get("required") is True
        if not was_required and is_required:
            self._add(path, method, target, REQUEST_BODY_MADE_REQUIRED, "request body made required")
        elif was_required and not is_required:
            self._add(path, method, target, REQUEST_BODY_MADE_OPTIONAL, "request body made optional")
        self._compare_content(
            path,
            method,
            target,
            base_body.get("content"),
            cand_body.get("content"),
            _REQUEST,
        )

    # -- responses ------------------------------------------------------------

    def _compare_responses(
        self,
        path: str,
        method: str,
        base_op: Mapping[str, Any],
        cand_op: Mapping[str, Any],
    ) -> None:
        base_responses = _as_mapping(base_op.get("responses"))
        cand_responses = _as_mapping(cand_op.get("responses"))
        for code in sorted(set(base_responses) | set(cand_responses), key=str):
            target = f"responses[{code}]"
            if code not in cand_responses:
                self._add(path, method, target, RESPONSE_REMOVED, f"response {code} removed")
            elif code not in base_responses:
                self._add(path, method, target, RESPONSE_ADDED, f"response {code} added")
            else:
                base_resp = _resolve(self.base, base_responses[code])
                cand_resp = _resolve(self.candidate, cand_responses[code])
                self._compare_content(
                    path,
                    method,
                    target,
                    base_resp.get("content"),
                    cand_resp.get("content"),
                    _RESPONSE,
                )

    # -- content and schemas --------------------------------------------------

    def _compare_content(
        self,
        path: str,
        method: str,
        target: str,
        base_content: Any,
        cand_content: Any,
        direction: str,
    ) -> None:
        base_types = _as_mapping(base_content)
        cand_types = _as_mapping(cand_content)
        prefix = "request" if direction == _REQUEST else "response"
        for media_type in sorted(set(base_types) | set(cand_types)):
            media_target = f"{target}[{media_type}]"
            if media_type not in cand_types:
                self._add(
                    path,
                    method,
                    media_target,
                    f"{prefix}_media_type_removed",
                    f"{media_type} removed",
                )
            elif media_type not in base_types:
                self._add(
                    path,
                    method,
                    media_target,
                    f"{prefix}_media_type_added",
                    f"{media_type} added",
                )
            else:
                self._diff_schema(
                    path,
                    method,
                    media_target,
                    _as_mapping(base_types[media_type]).get("schema"),
                    _as_mapping(cand_types[media_type]).get("schema"),
                    direction,
                )

    def _diff_schema(
        self,
        path: str,
        method: str,
        target: str,
        base_raw: Any,
        cand_raw: Any,
        direction: str,
        _stack: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        base = _resolve(self.base, base_raw)
        cand = _resolve(self.candidate, cand_raw)
        # Recursive schemas: stop when this pair of resolved schemas is already being compared.
        key = (id(base), id(cand))
        if key in _stack:
            return
        stack = _stack | {key}

        if base.get("type") != cand.get("type"):
            self._add(
                path,
                method,
                target,
                TYPE_CHANGED,
                f"type {base.get('type')!r} -> {cand.get('type')!r}",
            )

        self._diff_enum(path, method, target, base.get("enum"), cand.get("enum"))

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_required = set(_as_list(base.get("required")))
        cand_required = set(_as_list(cand.get("required")))
        for name in sorted(set(base_props) | set(cand_props)):
            field_target = _join(target, name)
            if name not in cand_props:
                if direction == _RESPONSE:
                    self._add(path, method, field_target, RESPONSE_PROPERTY_REMOVED, f"property {name} removed")
                else:
                    self._add(path, method, field_target, REQUEST_FIELD_REMOVED, f"field {name} removed")
                continue
            if name not in base_props:
                if direction == _RESPONSE:
                    self._add(path, method, field_target, RESPONSE_PROPERTY_ADDED, f"property {name} added")
                elif name in cand_required:
                    self._add(path, method, field_target, REQUEST_FIELD_ADDED_REQUIRED, f"required field {name} added")
                else:
                    self._add(path, method, field_target, REQUEST_FIELD_ADDED, f"optional field {name} added")
                continue
            if direction == _REQUEST:
                if name not in base_required and name in cand_required:
                    self._add(path, method, field_target, REQUEST_FIELD_MADE_REQUIRED, f"field {name} made required")
                elif name in base_required and name not in cand_required:
                    self._add(path, method, field_target, REQUEST_FIELD_MADE_OPTIONAL, f"field {name} made optional")
            self._diff_schema(path, method, field_target, base_props[name], cand_props[name], direction, stack)

        # Array element schemas.  When only one side declares ``items`` it compares as an empty schema.
        if "items" in base or "items" in cand:
            self._diff_schema(path, method, f"{target}[]", base.get("items"), cand.get("items"), direction, stack)

    def _diff_enum(
        self,
        path: str,
        method: str,
        target: str,
        base_enum: Any,
        cand_enum: Any,
    ) -> None:
        if base_enum == cand_enum:
            return
        if base_enum is None:
            self._add(path, method, target, ENUM_NARROWED, f"enum added: {list(cand_enum)!r}")
            return
        if cand_enum is None:
            self._add(path, method, target, ENUM_WIDENED, "enum removed")
            return
        base_values = _as_list(base_enum)
        cand_values = _as_list(cand_enum)
        removed = [value for value in base_values if value not in cand_values]
        added = [value for value in cand_values if value not in base_values]
        if removed:
            self._add(path, method, target, ENUM_NARROWED, f"enum values removed: {removed!r}")
        if added:
            self._add(path, method, target, ENUM_WIDENED, f"enum values added: {added!r}")
