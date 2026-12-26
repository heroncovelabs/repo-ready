"""Compare two OpenAPI 3.x documents (a subset) and classify each change.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
``base`` and a ``candidate`` document and reports every difference it
understands as a :class:`ChangeRecord`, with ``breaking`` set to whether a
client written against ``base`` can fail against ``candidate``.

Compared, per path and HTTP method:

* paths and operations (added / removed);
* parameters, identified by ``(in, name)``, with path-level parameters
  merged into each operation (added, removed, required-ness, schema);
* the request body (added, removed, required-ness) and its media types;
* response status codes and their media types;
* request and response schemas, recursively through ``properties`` and
  ``items``: fields added or removed, request fields newly required,
  changed ``type``, and changed ``enum``.

Classification (``breaking`` is ``True`` for the breaking kinds):

=========================================  =========  ===========================
kind                                       breaking   note
=========================================  =========  ===========================
``path_added`` / ``operation_added``       no
``path_removed`` / ``operation_removed``   yes
``parameter_added``                        no         optional parameter
``parameter_added_required``               yes
``parameter_became_required``              yes
``parameter_became_optional``              no
``parameter_removed``                      no         server stops reading it
``request_body_added``                     no         optional body
``request_body_added_required``            yes
``request_body_became_required``           yes
``request_body_became_optional``           no
``request_body_removed``                   no
``media_type_added``                       no
``media_type_removed``                     yes        clients may send it
``response_added``                         no
``response_removed``                       yes
``field_added``                            no         any side
``field_added_required``                   yes        request side only
``field_became_required``                  yes        request side only
``field_became_optional``                  no         request side only
``field_removed``                          yes        response side
``field_removed`` (request side)           no         server stops reading it
``type_changed``                           yes        both sides declare a type
``enum_narrowed``                          yes        values removed, or an enum
                                                      added where there was none
``enum_widened``                           no         values added, or enum removed
=========================================  =========  ===========================

Request-side removals are non-breaking because the server simply stops
reading the input; response-side removals are breaking because clients
may read the value.  Enum narrowing is breaking on both sides.

Records are returned sorted by path, method (in :data:`HTTP_METHODS` order),
location, name, field, kind and message, so the result depends only on the
documents' contents.  :attr:`ApiDiffResult.has_breaking_changes` is the gate
verdict: ``True`` when any record is breaking.

Documents are mappings, as returned by :func:`json.loads`, or JSON text.
Only local ``$ref`` pointers (``#/...``) are supported; recursive schemas
are compared once per pair of references.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ApiDiffResult",
    "ChangeRecord",
    "HTTP_METHODS",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_PARAMETER_LOCATIONS_FIXED_REQUIRED = frozenset({"path"})


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` is the
    parameter ``in`` value, ``"requestBody"`` or ``"response"`` where that
    applies.  ``name`` is the parameter name, the media type, or the response
    status code.  ``field`` is the dotted schema pointer (``address.zip``,
    ``tags[]``) for schema-level changes and ``None`` otherwise.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    name: str | None
    field: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ApiDiffResult:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _deref(root: Mapping, node: object, label: str) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers from ``node``.

    Returns the resolved node and the last reference followed (``None`` when
    ``node`` was inline).
    """
    last_ref: str | None = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        last_ref = ref
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node, last_ref


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _string_list(value: object, label: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return frozenset(value)


def _paths(document: Mapping, label: str) -> Mapping:
    paths = _mapping(document.get("paths"), f"{label}: 'paths'")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


class _Comparison:
    """Accumulates change records while walking two documents."""

    def __init__(self, before: Mapping, after: Mapping) -> None:
        self.roots = {"before": before, "after": after}
        self.changes: list[ChangeRecord] = []

    def emit(
        self,
        kind: str,
        breaking: bool,
        path: str,
        method: str | None,
        message: str,
        location: str | None = None,
        name: str | None = None,
        field: str | None = None,
    ) -> None:
        self.changes.append(
            ChangeRecord(kind, breaking, path, method, location, name, field, message)
        )

    def deref(self, side: str, node: object, label: str) -> tuple[object, str | None]:
        return _deref(self.roots[side], node, label)

    # -- paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        before_paths = _paths(self.roots["before"], "before")
        after_paths = _paths(self.roots["after"], "after")
        for path in before_paths:
            if path not in after_paths:
                self.emit("path_removed", True, path, None, f"path {path} was removed")
        for path in after_paths:
            if path not in before_paths:
                self.emit("path_added", False, path, None, f"path {path} was added")
        for path in before_paths:
            if path in after_paths:
                self.compare_path_item(path, before_paths[path], after_paths[path])

    def compare_path_item(self, path: str, before_item: Mapping, after_item: Mapping) -> None:
        before_shared = self.parameters("before", before_item.get("parameters"), f"before {path}")
        after_shared = self.parameters("after", after_item.get("parameters"), f"after {path}")
        before_ops = self.operations(before_item, path, "before")
        after_ops = self.operations(after_item, path, "after")
        for method in before_ops:
            if method not in after_ops:
                self.emit(
                    "operation_removed", True, path, method,
                    f"operation {method.upper()} {path} was removed",
                )
        for method in after_ops:
            if method not in before_ops:
                self.emit(
                    "operation_added", False, path, method,
                    f"operation {method.upper()} {path} was added",
                )
        for method in before_ops:
            if method not in after_ops:
                continue
            route = f"{method.upper()} {path}"
            before_params = {
                **before_shared,
                **self.parameters("before", before_ops[method].get("parameters"),
                                  f"before {route}"),
            }
            after_params = {
                **after_shared,
                **self.parameters("after", after_ops[method].get("parameters"),
                                  f"after {route}"),
            }
            self.compare_parameters(path, method, before_params, after_params)
            self.compare_request_body(path, method, before_ops[method], after_ops[method])
            self.compare_responses(path, method, before_ops[method], after_ops[method])

    def operations(self, item: Mapping, path: str, side: str) -> dict[str, Mapping]:
        result: dict[str, Mapping] = {}
        for method in HTTP_METHODS:
            if method not in item:
                continue
            operation = item[method]
            if not isinstance(operation, Mapping):
                raise ValueError(f"{side} {path}: operation {method} must be an object")
            result[method] = operation
        return result

    # -- parameters -----------------------------------------------------------

    def parameters(self, side: str, declared: object, label: str) -> dict[tuple[str, str], dict]:
        """Map each parameter's ``(in, name)`` to its required flag and schema."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"{label}: 'parameters' must be an array")
        result: dict[tuple[str, str], dict] = {}
        for entry in declared:
            parameter, _ = self.deref(side, entry, label)
            if not isinstance(parameter, Mapping):
                raise ValueError(f"{label}: parameter must be an object")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
            required = location in _PARAMETER_LOCATIONS_FIXED_REQUIRED or (
                parameter.get("required") is True
            )
            result[(location, name)] = {"required": required, "schema": parameter.get("schema")}
        return result

    def compare_parameters(
        self, path: str, method: str, before: dict, after: dict
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in before:
            if key not in after:
                location, name = key
                self.emit(
                    "parameter_removed", False, path, method,
                    f"{route} no longer declares {location} parameter {name!r}",
                    location, name,
                )
        for key, new in after.items():
            location, name = key
            if key not in before:
                if new["required"]:
                    self.emit(
                        "parameter_added_required", True, path, method,
                        f"{route} now requires {location} parameter {name!r}",
                        location, name,
                    )
                else:
                    self.emit(
                        "parameter_added", False, path, method,
                        f"{route} adds optional {location} parameter {name!r}",
                        location, name,
                    )
                continue
            old = before[key]
            if new["required"] and not old["required"]:
                self.emit(
                    "parameter_became_required", True, path, method,
                    f"{route} {location} parameter {name!r} became required",
                    location, name,
                )
            elif old["required"] and not new["required"]:
                self.emit(
                    "parameter_became_optional", False, path, method,
                    f"{route} {location} parameter {name!r} became optional",
                    location, name,
                )
            self.compare_schema(
                "request", path, method, f"{route} {location} parameter {name!r}",
                old["schema"], new["schema"], f"before {route}", f"after {route}",
                location, name,
            )

    # -- request body and responses -------------------------------------------

    def compare_request_body(
        self, path: str, method: str, before_op: Mapping, after_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        before_body, _ = self.deref("before", before_op.get("requestBody"), f"before {route}")
        after_body, _ = self.deref("after", after_op.get("requestBody"), f"after {route}")
        before_body = _mapping(before_body, f"before {route} requestBody") or None
        after_body = _mapping(after_body, f"after {route} requestBody") or None
        if before_body is None and after_body is None:
            return
        if before_body is None:
            if after_body.get("required") is True:
                self.emit(
                    "request_body_added_required", True, path, method,
                    f"{route} now requires a request body",
                    "requestBody",
                )
            else:
                self.emit(
                    "request_body_added", False, path, method,
                    f"{route} adds an optional request body", "requestBody",
                )
        if after_body is None:
            self.emit(
                "request_body_removed", False, path, method,
                f"{route} no longer accepts a request body", "requestBody",
            )
        if before_body is None or after_body is None:
            return
        was_required = before_body.get("required") is True
        is_required = after_body.get("required") is True
        if is_required and not was_required:
            self.emit(
                "request_body_became_required", True, path, method,
                f"{route} request body became required", "requestBody",
            )
        elif was_required and not is_required:
            self.emit(
                "request_body_became_optional", False, path, method,
                f"{route} request body became optional", "requestBody",
            )
        self.compare_content(
            "request", path, method, "requestBody", None,
            before_body.get("content"), after_body.get("content"),
        )

    def compare_responses(
        self, path: str, method: str, before_op: Mapping, after_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        before_responses = _mapping(before_op.get("responses"), f"before {route}: 'responses'")
        after_responses = _mapping(after_op.get("responses"), f"after {route}: 'responses'")
        for status in before_responses:
            if status not in after_responses:
                self.emit(
                    "response_removed", True, path, method,
                    f"{route} no longer documents response {status}", "response", str(status),
                )
        for status in after_responses:
            if status not in before_responses:
                self.emit(
                    "response_added", False, path, method,
                    f"{route} now documents response {status}", "response", str(status),
                )
        for status in before_responses:
            if status not in after_responses:
                continue
            before_response, _ = self.deref("before", before_responses[status], f"before {route}")
            after_response, _ = self.deref("after", after_responses[status], f"after {route}")
            before_response = _mapping(before_response, f"before {route} response {status}")
            after_response = _mapping(after_response, f"after {route} response {status}")
            self.compare_content(
                "response", path, method, "response", str(status),
                before_response.get("content"), after_response.get("content"),
            )

    def compare_content(
        self,
        side: str,
        path: str,
        method: str,
        location: str,
        status: str | None,
        before_content: object,
        after_content: object,
    ) -> None:
        """Compare the media types of a request body or response."""
        route = f"{method.upper()} {path}"
        target = f"{location} {status}" if status else location
        before_media = _mapping(before_content, f"before {route} {target} content")
        after_media = _mapping(after_content, f"after {route} {target} content")
        for media in before_media:
            if media not in after_media:
                self.emit(
                    "media_type_removed", True, path, method,
                    f"{route} {target} no longer uses media type {media}", location,
                    media if status is None else f"{status} {media}",
                )
        for media in after_media:
            if media not in before_media:
                self.emit(
                    "media_type_added", False, path, method,
                    f"{route} {target} adds media type {media}", location,
                    media if status is None else f"{status} {media}",
                )
        for media in before_media:
            if media not in after_media:
                continue
            before_entry = _mapping(
                self.deref("before", before_media[media], f"before {route}")[0],
                f"before {route} media type {media}",
            )
            after_entry = _mapping(
                self.deref("after", after_media[media], f"after {route}")[0],
                f"after {route} media type {media}",
            )
            name = media if status is None else f"{status} {media}"
            self.compare_schema(
                side, path, method, f"{route} {target} {media}",
                before_entry.get("schema"), after_entry.get("schema"),
                f"before {route}", f"after {route}",
                location, name,
            )

    # -- schemas --------------------------------------------------------------

    def compare_schema(
        self,
        side: str,
        path: str,
        method: str,
        site: str,
        before_raw: object,
        after_raw: object,
        before_label: str,
        after_label: str,
        location: str | None,
        name: str | None,
    ) -> None:
        """Compare two root schemas; ``site`` prefixes every message."""
        self._compare_schema(
            side, path, method, site, before_raw, after_raw,
            before_label, after_label, location, name, None, frozenset(),
        )

    def _compare_schema(
        self,
        side: str,
        path: str,
        method: str,
        site: str,
        before_raw: object,
        after_raw: object,
        before_label: str,
        after_label: str,
        location: str | None,
        name: str | None,
        field: str | None,
        active: frozenset,
    ) -> None:
        before_node, before_ref = self.deref("before", before_raw, before_label)
        after_node, after_ref = self.deref("after", after_raw, after_label)
        before = _mapping(before_node, f"{before_label} schema")
        after = _mapping(after_node, f"{after_label} schema")
        if before_ref is not None and after_ref is not None:
            pair = (before_ref, after_ref)
            if pair in active:
                return  # recursive schema already being compared
            active = active | {pair}

        where = f"{site} at {field}" if field else site

        if "type" in before and "type" in after and before["type"] != after["type"]:
            self.emit(
                "type_changed", True, path, method,
                f"{where}: type changed from {before['type']!r} to {after['type']!r}",
                location, name, field,
            )

        self._compare_enum(path, method, where, before, after, location, name, field)

        before_props = _mapping(before.get("properties"), f"{before_label} 'properties'")
        after_props = _mapping(after.get("properties"), f"{after_label} 'properties'")
        before_required = _string_list(before.get("required"), f"{before_label} 'required'")
        after_required = _string_list(after.get("required"), f"{after_label} 'required'")

        for key in before_props:
            if key not in after_props:
                child = _join(field, key)
                if side == "response":
                    self.emit(
                        "field_removed", True, path, method,
                        f"{site}: response property {child} was removed",
                        location, name, child,
                    )
                else:
                    self.emit(
                        "field_removed", False, path, method,
                        f"{site}: request field {child} is no longer read",
                        location, name, child,
                    )
        for key in after_props:
            child = _join(field, key)
            if key not in before_props:
                if side == "request" and key in after_required:
                    self.emit(
                        "field_added_required", True, path, method,
                        f"{site}: new required request field {child}",
                        location, name, child,
                    )
                else:
                    self.emit(
                        "field_added", False, path, method,
                        f"{site}: added field {child}",
                        location, name, child,
                    )
        for key in before_props:
            if key not in after_props:
                continue
            child = _join(field, key)
            if side == "request":
                was, now = key in before_required, key in after_required
                if now and not was:
                    self.emit(
                        "field_became_required", True, path, method,
                        f"{site}: request field {child} became required",
                        location, name, child,
                    )
                elif was and not now:
                    self.emit(
                        "field_became_optional", False, path, method,
                        f"{site}: request field {child} became optional",
                        location, name, child,
                    )
            self._compare_schema(
                side, path, method, site, before_props[key], after_props[key],
                before_label, after_label, location, name, child, active,
            )

        before_items, after_items = before.get("items"), after.get("items")
        if before_items is not None and after_items is not None:
            child = f"{field or ''}[]"
            self._compare_schema(
                side, path, method, site, before_items, after_items,
                before_label, after_label, location, name, child, active,
            )

    def _compare_enum(
        self,
        path: str,
        method: str,
        where: str,
        before: Mapping,
        after: Mapping,
        location: str | None,
        name: str | None,
        field: str | None,
    ) -> None:
        old = before.get("enum")
        new = after.get("enum")
        if old is None and new is None:
            return
        if old is None:
            self.emit(
                "enum_narrowed", True, path, method,
                f"{where}: enum added, values {_show(new)}",
                location, name, field,
            )
            return
        if new is None:
            self.emit(
                "enum_widened", False, path, method,
                f"{where}: enum removed, any value allowed",
                location, name, field,
            )
            return
        if not isinstance(old, list) or not isinstance(new, list):
            raise ValueError(f"{where}: 'enum' must be an array")
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.emit(
                "enum_narrowed", True, path, method,
                f"{where}: enum values removed {_show(removed)}",
                location, name, field,
            )
        if added:
            self.emit(
                "enum_widened", False, path, method,
                f"{where}: enum values added {_show(added)}",
                location, name, field,
            )


def _join(prefix: str | None, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def _show(values: object) -> str:
    return json.dumps(values, sort_keys=True)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.name or "",
        change.field or "",
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> ApiDiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        An :class:`ApiDiffResult` whose ``changes`` are every recognised
        difference, sorted deterministically, and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a part this module
            reads (``paths``, path items, operations, parameters, request
            bodies, responses, schemas) is malformed, or a ``$ref`` is not
            local or cannot be resolved.
    """
    before = _load(base, "base")
    after = _load(candidate, "candidate")
    comparison = _Comparison(before, after)
    comparison.compare_paths()
    changes = sorted(comparison.changes, key=_sort_key)
    return ApiDiffResult(
        changes=tuple(changes),
        has_breaking_changes=any(change.breaking for change in changes),
    )
