"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApi` takes the base and candidate
documents (mappings as returned by :func:`json.loads`, or the JSON text) and
returns an :class:`OpenApiDiffReport` holding one :class:`ApiChange` per
difference in the supported subset:

* paths, HTTP methods, and the parameters of each operation (path-level
  ``parameters`` overridden by operation-level ones, keyed by ``in`` and name);
* request bodies and their media types;
* response status codes, their media types, and their schemas;
* request and response schemas: ``properties``, ``required``, ``enum``,
  ``type`` and ``items``, recursing into nested objects and arrays.

Local ``$ref`` pointers (``#/components/...``) are resolved.  Other schema
keywords (``allOf``, ``oneOf``, ``anyOf``, ``additionalProperties`` ...) are
not compared.

Classification
--------------
Every kind has a fixed verdict, listed in :data:`BREAKING_KINDS` and
:data:`NON_BREAKING_KINDS`.  The rules are:

* Removing a path, an HTTP method, a response status code or a response
  media type breaks clients.  Adding one does not.
* A required parameter that is new, or was optional, breaks clients.  Making a
  parameter optional does not.
* A request body that is new and required, or was optional, breaks clients.
  Making it optional, or adding or removing an optional one, does not.
* Request fields: a field that is newly required breaks; an optional field
  that is added, removed, or made optional does not.  A field removed from a
  request is treated as harmless because servers ignore unknown input.
* Response properties: removing one or making one optional (the server may
  omit it) breaks; adding one or making one required does not.
* Enums apply to parameters, request fields and response properties alike.
  Removing values from an enum, or adding an enum where there was none,
  narrows the accepted or returned values and breaks.  Adding values, or
  removing the enum altogether, does not.
* A changed ``type`` breaks.  A type that is only added or only removed is
  not compared.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
target text, kind and message, so the result depends only on the contents of
the documents.  :attr:`OpenApiDiffReport.has_breaking_changes` is the gate
verdict.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ApiChange",
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "OpenApiDiffReport",
    "compareOpenApi",
]

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "endpoint_removed",
        "required_parameter_added",
        "request_body_required",
        "media_type_removed",
        "response_removed",
        "request_field_required",
        "response_property_removed",
        "response_property_made_optional",
        "enum_narrowed",
        "type_changed",
    }
)

#: Kinds of change that do not break existing clients.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "endpoint_added",
        "parameter_added",
        "parameter_removed",
        "parameter_made_optional",
        "request_body_added",
        "request_body_removed",
        "request_body_made_optional",
        "media_type_added",
        "response_added",
        "request_field_added",
        "request_field_removed",
        "request_field_made_optional",
        "response_property_added",
        "response_property_made_required",
        "enum_widened",
        "enum_removed",
    }
)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` locates the change inside the operation, for example
    ``"query:limit"``, ``"requestBody[application/json].user.name"`` or
    ``"responses.200[application/json].id"``; it is empty for path-level
    changes.  ``breaking`` is derived from ``kind``.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes between two documents, with the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    # -- reporting -------------------------------------------------------

    def emit(
        self,
        kind: str,
        path: str,
        method: str | None,
        target: str,
        message: str,
    ) -> None:
        if kind in BREAKING_KINDS:
            breaking = True
        elif kind in NON_BREAKING_KINDS:
            breaking = False
        else:  # pragma: no cover - programming error guard
            raise ValueError(f"unknown change kind {kind!r}")
        self.changes.append(ApiChange(kind, breaking, path, method, target, message))

    # -- documents -------------------------------------------------------

    def run(self) -> list[ApiChange]:
        base_paths = _paths(self.base, "base")
        candidate_paths = _paths(self.candidate, "candidate")
        for path in sorted(base_paths):
            if path not in candidate_paths:
                self.emit("path_removed", path, None, "", f"path {path} was removed")
                continue
            self._compare_path_item(
                path, base_paths[path], candidate_paths[path]
            )
        for path in sorted(candidate_paths):
            if path not in base_paths:
                self.emit("path_added", path, None, "", f"path {path} was added")
        return self.changes

    def _compare_path_item(self, path: str, before: Mapping, after: Mapping) -> None:
        before_ops = _operations(before)
        after_ops = _operations(after)
        for method in before_ops:
            if method not in after_ops:
                self.emit(
                    "endpoint_removed", path, method, "",
                    f"{method.upper()} {path} was removed",
                )
        for method in after_ops:
            if method not in before_ops:
                self.emit(
                    "endpoint_added", path, method, "",
                    f"{method.upper()} {path} was added",
                )
        for method in before_ops:
            if method in after_ops:
                self._compare_operation(
                    path, method,
                    before_ops[method], after_ops[method],
                    _effective_parameters(self.base, before, before_ops[method]),
                    _effective_parameters(self.candidate, after, after_ops[method]),
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        before_op: Mapping,
        after_op: Mapping,
        before_params: Mapping,
        after_params: Mapping,
    ) -> None:
        self._compare_parameters(path, method, before_params, after_params)
        self._compare_request_body(path, method, before_op, after_op)
        self._compare_responses(path, method, before_op, after_op)

    # -- parameters ------------------------------------------------------

    def _compare_parameters(
        self, path: str, method: str, before: Mapping, after: Mapping
    ) -> None:
        for key in sorted(before):
            location, name = key
            target = f"{location}:{name}"
            if key not in after:
                self.emit(
                    "parameter_removed", path, method, target,
                    f"{location} parameter {name} was removed",
                )
        for key in sorted(after):
            location, name = key
            target = f"{location}:{name}"
            if key not in before:
                if _is_required(after[key]):
                    self.emit(
                        "required_parameter_added", path, method, target,
                        f"new required {location} parameter {name}",
                    )
                else:
                    self.emit(
                        "parameter_added", path, method, target,
                        f"new optional {location} parameter {name}",
                    )
                continue
            was, now = _is_required(before[key]), _is_required(after[key])
            if not was and now:
                self.emit(
                    "required_parameter_added", path, method, target,
                    f"{location} parameter {name} became required",
                )
            elif was and not now:
                self.emit(
                    "parameter_made_optional", path, method, target,
                    f"{location} parameter {name} became optional",
                )
            self._compare_schema(
                path, method, target,
                _schema_of(before[key]), _schema_of(after[key]),
                side="request",
            )

    # -- request bodies --------------------------------------------------

    def _compare_request_body(
        self, path: str, method: str, before_op: Mapping, after_op: Mapping
    ) -> None:
        before = _resolve_node(self.base, before_op.get("requestBody"), "base")
        after = _resolve_node(self.candidate, after_op.get("requestBody"), "candidate")
        if before is None and after is None:
            return
        if before is None:
            if _is_required(after):
                self.emit(
                    "request_body_required", path, method, "requestBody",
                    "request body was added and is required",
                )
            else:
                self.emit(
                    "request_body_added", path, method, "requestBody",
                    "optional request body was added",
                )
            return
        if after is None:
            self.emit(
                "request_body_removed", path, method, "requestBody",
                "request body was removed",
            )
            return
        was, now = _is_required(before), _is_required(after)
        if not was and now:
            self.emit(
                "request_body_required", path, method, "requestBody",
                "request body became required",
            )
        elif was and not now:
            self.emit(
                "request_body_made_optional", path, method, "requestBody",
                "request body became optional",
            )
        self._compare_content(
            path, method, "requestBody", before, after, side="request"
        )

    # -- responses -------------------------------------------------------

    def _compare_responses(
        self, path: str, method: str, before_op: Mapping, after_op: Mapping
    ) -> None:
        before = _responses(self.base, before_op, "base")
        after = _responses(self.candidate, after_op, "candidate")
        for code in sorted(before):
            if code not in after:
                self.emit(
                    "response_removed", path, method, f"responses.{code}",
                    f"response {code} was removed",
                )
        for code in sorted(after):
            if code not in before:
                self.emit(
                    "response_added", path, method, f"responses.{code}",
                    f"response {code} was added",
                )
        for code in sorted(before):
            if code in after:
                self._compare_content(
                    path, method, f"responses.{code}",
                    before[code], after[code], side="response",
                )

    # -- content and schemas ---------------------------------------------

    def _compare_content(
        self,
        path: str,
        method: str,
        prefix: str,
        before: Mapping,
        after: Mapping,
        side: str,
    ) -> None:
        before_media = _media_types(before)
        after_media = _media_types(after)
        for media in sorted(before_media):
            if media not in after_media:
                self.emit(
                    "media_type_removed", path, method, f"{prefix}[{media}]",
                    f"{prefix} media type {media} was removed",
                )
        for media in sorted(after_media):
            if media not in before_media:
                self.emit(
                    "media_type_added", path, method, f"{prefix}[{media}]",
                    f"{prefix} media type {media} was added",
                )
        for media in sorted(before_media):
            if media in after_media:
                self._compare_schema(
                    path, method, f"{prefix}[{media}]",
                    _schema_of(before_media[media]),
                    _schema_of(after_media[media]),
                    side=side,
                )

    def _compare_schema(
        self,
        path: str,
        method: str | None,
        target: str,
        before: object,
        after: object,
        side: str,
        _stack: tuple = (),
    ) -> None:
        before = _resolve_node(self.base, before, "base") or {}
        after = _resolve_node(self.candidate, after, "candidate") or {}
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            return
        pair = (id(before), id(after))
        if pair in _stack:
            return  # recursive schema already being compared
        _stack = _stack + (pair,)

        before_type, after_type = before.get("type"), after.get("type")
        if before_type is not None and after_type is not None and before_type != after_type:
            self.emit(
                "type_changed", path, method, target,
                f"type changed from {before_type} to {after_type}",
            )
        self._compare_enum(path, method, target, before, after)

        before_items, after_items = before.get("items"), after.get("items")
        if isinstance(before_items, Mapping) and isinstance(after_items, Mapping):
            self._compare_schema(
                path, method, f"{target}[]", before_items, after_items, side, _stack
            )

        before_props = _properties(before)
        after_props = _properties(after)
        before_req = _required_names(before)
        after_req = _required_names(after)
        for name in sorted(before_props):
            child = f"{target}.{name}"
            if name not in after_props:
                if side == "request":
                    self.emit(
                        "request_field_removed", path, method, child,
                        f"request field {name} was removed",
                    )
                else:
                    self.emit(
                        "response_property_removed", path, method, child,
                        f"response property {name} was removed",
                    )
                continue
            was, now = name in before_req, name in after_req
            if side == "request":
                if not was and now:
                    self.emit(
                        "request_field_required", path, method, child,
                        f"request field {name} became required",
                    )
                elif was and not now:
                    self.emit(
                        "request_field_made_optional", path, method, child,
                        f"request field {name} became optional",
                    )
            else:
                if was and not now:
                    self.emit(
                        "response_property_made_optional", path, method, child,
                        f"response property {name} became optional",
                    )
                elif not was and now:
                    self.emit(
                        "response_property_made_required", path, method, child,
                        f"response property {name} became required",
                    )
            self._compare_schema(
                path, method, child,
                before_props[name], after_props[name], side, _stack,
            )
        for name in sorted(after_props):
            if name in before_props:
                continue
            child = f"{target}.{name}"
            if side == "request":
                if name in after_req:
                    self.emit(
                        "request_field_required", path, method, child,
                        f"new required request field {name}",
                    )
                else:
                    self.emit(
                        "request_field_added", path, method, child,
                        f"new optional request field {name}",
                    )
            else:
                self.emit(
                    "response_property_added", path, method, child,
                    f"response property {name} was added",
                )

    def _compare_enum(
        self,
        path: str,
        method: str | None,
        target: str,
        before: Mapping,
        after: Mapping,
    ) -> None:
        before_enum = _enum_keys(before)
        after_enum = _enum_keys(after)
        if before_enum == after_enum:
            return
        if before_enum is None:
            self.emit(
                "enum_narrowed", path, method, target,
                "enum was added, restricting the allowed values",
            )
            return
        if after_enum is None:
            self.emit("enum_removed", path, method, target, "enum was removed")
            return
        removed = before_enum - after_enum
        added = after_enum - before_enum
        if removed:
            self.emit(
                "enum_narrowed", path, method, target,
                f"enum values removed: {sorted(removed)}",
            )
        if added:
            self.emit(
                "enum_widened", path, method, target,
                f"enum values added: {sorted(added)}",
            )


# -- module helpers ----------------------------------------------------------

def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _paths(document: Mapping, label: str) -> Mapping:
    paths = document.get("paths")
    if paths is None:
        return {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


def _resolve_node(document: Mapping, node: object, label: str, _depth: int = 0) -> object:
    """Follow local ``$ref`` pointers from ``node``; ``None`` stays ``None``."""
    while isinstance(node, Mapping) and "$ref" in node:
        if _depth > 100:
            raise ValueError(f"{label}: $ref chain is too deep or cyclic")
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        target: object = document
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or key not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[key]
        node = target
        _depth += 1
    return node


def _operations(item: Mapping) -> dict[str, Mapping]:
    return {
        method: item[method]
        for method in HTTP_METHODS
        if isinstance(item.get(method), Mapping)
    }


def _effective_parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
    """Map ``(in, name)`` to the parameter object, operation overriding the path item."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters") or [], operation.get("parameters") or []):
        if not isinstance(source, list):
            raise ValueError("'parameters' must be a list")
        for raw in source:
            param = _resolve_node(document, raw, "parameter")
            if not isinstance(param, Mapping):
                raise ValueError("parameter must be an object")
            merged[(str(param.get("in")), str(param.get("name")))] = param
    return merged


def _is_required(node: object) -> bool:
    return isinstance(node, Mapping) and node.get("required") is True


def _schema_of(node: object) -> object:
    if isinstance(node, Mapping) and "schema" in node:
        return node["schema"]
    return {}


def _responses(document: Mapping, operation: Mapping, label: str) -> dict[str, Mapping]:
    responses = operation.get("responses") or {}
    if not isinstance(responses, Mapping):
        raise ValueError(f"{label}: 'responses' must be an object")
    resolved: dict[str, Mapping] = {}
    for code, raw in responses.items():
        node = _resolve_node(document, raw, label)
        if not isinstance(node, Mapping):
            raise ValueError(f"{label}: response {code!r} must be an object")
        resolved[str(code)] = node
    return resolved


def _media_types(node: Mapping) -> dict[str, Mapping]:
    content = node.get("content")
    if content is None:
        return {}
    if not isinstance(content, Mapping):
        raise ValueError("'content' must be an object")
    return {str(media): value for media, value in content.items() if isinstance(value, Mapping)}


def _properties(schema: Mapping) -> dict[str, object]:
    props = schema.get("properties")
    if not isinstance(props, Mapping):
        return {}
    return dict(props)


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {str(name) for name in required}


def _enum_keys(schema: Mapping) -> frozenset[str] | None:
    """Canonical text of each enum value, or ``None`` when there is no enum."""
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return frozenset(json.dumps(value, sort_keys=True) for value in values)


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.target,
        change.kind,
        change.message,
    )


def compareOpenApi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted report.

    Both arguments are OpenAPI 3.x documents: mappings, or JSON text.  Raises
    :class:`TypeError` or :class:`ValueError` for malformed input or
    unresolvable local ``$ref`` pointers.
    """
    base_doc = _load(base, "base")
    candidate_doc = _load(candidate, "candidate")
    changes = _Differ(base_doc, candidate_doc).run()
    unique = dict.fromkeys(changes)  # identical changes can repeat via path-level parameters
    return OpenApiDiffReport(changes=tuple(sorted(unique, key=_sort_key)))
