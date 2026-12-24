"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns a :class:`DiffResult`
holding one :class:`Change` per difference plus a ``has_breaking_changes``
gate verdict.

The comparison covers a subset of the specification:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation parameters, merged with path-level parameters and keyed by
  ``(in, name)``; path parameters always count as required;
* ``requestBody`` presence, ``required`` flag, media types and schemas;
* ``responses`` status codes, media types and schemas.

Schemas are walked recursively through ``properties`` and ``items``.  Local
``$ref`` pointers (``#/components/...``) are followed in the document they
belong to; recursive references are visited once.

A change is *breaking* when a client written against the base document may
stop working against the candidate.  Request schemas (including parameter
schemas) and response schemas are judged from opposite sides: a request may
not start demanding more than before, a response may not start promising
less.  Hence a narrowed enum breaks requests while a widened enum breaks
responses.  :data:`CHANGE_KINDS` maps every kind to its classification.

Changes are sorted by path, method, location, then kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

#: Every kind of change mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_removed": True,
    "parameter_added_required": True,
    "parameter_added_optional": False,
    "parameter_became_required": True,
    "parameter_became_optional": False,
    "request_body_removed": True,
    "request_body_added_required": True,
    "request_body_added_optional": False,
    "request_body_became_required": True,
    "request_body_became_optional": False,
    "media_type_removed": True,
    "media_type_added": False,
    "response_removed": True,
    "response_added": False,
    "request_type_changed": True,
    "request_enum_narrowed": True,
    "request_enum_widened": False,
    "request_property_removed": True,
    "request_property_added_required": True,
    "request_property_added_optional": False,
    "request_property_became_required": True,
    "request_property_became_optional": False,
    "response_type_changed": True,
    "response_enum_narrowed": False,
    "response_enum_widened": True,
    "response_property_removed": True,
    "response_property_added": False,
}


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is upper-case and empty for path-level changes.  ``location``
    names the part of the operation that changed, such as
    ``parameter query:limit`` or ``responses 200 application/json#/properties/id``,
    and is empty for path- and operation-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class DiffResult:
    """Sorted changes and the overall gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool


def diff_openapi(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> DiffResult:
    """Compare *base* against *candidate* and classify every change."""
    differ = _Differ(base, candidate)
    differ.diff_paths()
    changes = tuple(sorted(differ.changes))
    return DiffResult(changes, any(change.breaking for change in changes))


def _deref(document: Mapping[str, Any], node: Any) -> tuple[Mapping[str, Any], tuple[str, ...]]:
    """Follow local ``$ref`` chains in *document*; return the node and refs followed.

    Missing, external or cyclic references resolve to an empty mapping.
    """
    followed: list[str] = []
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in followed:
            return {}, tuple(followed)
        followed.append(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            node = node.get(token) if isinstance(node, Mapping) else None
    return (node if isinstance(node, Mapping) else {}), tuple(followed)


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _format_values(values: list[Any]) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


class _Differ:
    def __init__(self, base: Mapping[str, Any], candidate: Mapping[str, Any]) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def emit(self, path: str, method: str, location: str, kind: str, detail: str) -> None:
        self.changes.append(Change(path, method.upper(), location, kind, CHANGE_KINDS[kind], detail))

    def diff_paths(self) -> None:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.emit(path, "", "", "path_removed", f"path {path} was removed")
            elif path not in old_paths:
                self.emit(path, "", "", "path_added", f"path {path} was added")
            else:
                old_item, _ = _deref(self.base, old_paths[path])
                new_item, _ = _deref(self.candidate, new_paths[path])
                self.diff_path_item(path, old_item, new_item)

    def diff_path_item(self, path: str, old_item: Mapping[str, Any], new_item: Mapping[str, Any]) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            label = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.emit(path, method, "", "operation_removed", f"operation {label} was removed")
            elif old_op is None:
                self.emit(path, method, "", "operation_added", f"operation {label} was added")
            else:
                self.diff_parameters(path, method, old_item, old_op, new_item, new_op)
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping[str, Any],
        old_op: Mapping[str, Any],
        new_item: Mapping[str, Any],
        new_op: Mapping[str, Any],
    ) -> None:
        old_params = _parameters(self.base, old_item, old_op)
        new_params = _parameters(self.candidate, new_item, new_op)
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameter {key[0]}:{key[1]}"
            old_param, new_param = old_params.get(key), new_params.get(key)
            if new_param is None:
                self.emit(path, method, location, "parameter_removed", f"{location} was removed")
            elif old_param is None:
                if _is_required_param(new_param):
                    self.emit(path, method, location, "parameter_added_required", f"required {location} was added")
                else:
                    self.emit(path, method, location, "parameter_added_optional", f"optional {location} was added")
            else:
                was_required, is_required = _is_required_param(old_param), _is_required_param(new_param)
                if is_required and not was_required:
                    self.emit(path, method, location, "parameter_became_required", f"{location} became required")
                elif was_required and not is_required:
                    self.emit(path, method, location, "parameter_became_optional", f"{location} became optional")
                self.diff_schema(
                    path, method, location, "#", old_param.get("schema"), new_param.get("schema"), "request", frozenset()
                )

    def diff_request_body(self, path: str, method: str, old_op: Mapping[str, Any], new_op: Mapping[str, Any]) -> None:
        old_body, _ = _deref(self.base, old_op.get("requestBody"))
        new_body, _ = _deref(self.candidate, new_op.get("requestBody"))
        location = "requestBody"
        if not old_body and not new_body:
            return
        if not new_body:
            self.emit(path, method, location, "request_body_removed", "request body was removed")
        elif not old_body:
            if new_body.get("required"):
                self.emit(path, method, location, "request_body_added_required", "required request body was added")
            else:
                self.emit(path, method, location, "request_body_added_optional", "optional request body was added")
        else:
            was_required, is_required = bool(old_body.get("required")), bool(new_body.get("required"))
            if is_required and not was_required:
                self.emit(path, method, location, "request_body_became_required", "request body became required")
            elif was_required and not is_required:
                self.emit(path, method, location, "request_body_became_optional", "request body became optional")
            self.diff_content(path, method, location, old_body.get("content"), new_body.get("content"), "request")

    def diff_responses(self, path: str, method: str, old_op: Mapping[str, Any], new_op: Mapping[str, Any]) -> None:
        old_responses = {str(status): value for status, value in (old_op.get("responses") or {}).items()}
        new_responses = {str(status): value for status, value in (new_op.get("responses") or {}).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses {status}"
            if status not in new_responses:
                self.emit(path, method, location, "response_removed", f"response {status} was removed")
            elif status not in old_responses:
                self.emit(path, method, location, "response_added", f"response {status} was added")
            else:
                old_response, _ = _deref(self.base, old_responses[status])
                new_response, _ = _deref(self.candidate, new_responses[status])
                self.diff_content(
                    path, method, location, old_response.get("content"), new_response.get("content"), "response"
                )

    def diff_content(
        self, path: str, method: str, location: str, old_content: Any, new_content: Any, direction: str
    ) -> None:
        old_content = old_content or {}
        new_content = new_content or {}
        for media_type in sorted(old_content.keys() | new_content.keys()):
            where = f"{location} {media_type}"
            if media_type not in new_content:
                self.emit(path, method, where, "media_type_removed", f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.emit(path, method, where, "media_type_added", f"media type {media_type} was added")
            else:
                old_schema = (old_content[media_type] or {}).get("schema")
                new_schema = (new_content[media_type] or {}).get("schema")
                self.diff_schema(path, method, where, "#", old_schema, new_schema, direction, frozenset())

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        pointer: str,
        old_raw: Any,
        new_raw: Any,
        direction: str,
        seen: frozenset[tuple[tuple[str, ...], tuple[str, ...]]],
    ) -> None:
        old, old_refs = _deref(self.base, old_raw)
        new, new_refs = _deref(self.candidate, new_raw)
        if old_refs or new_refs:
            if (old_refs, new_refs) in seen:
                return
            seen = seen | {(old_refs, new_refs)}
        location = f"{where}{pointer}"

        def emit(suffix: str, detail: str) -> None:
            self.emit(path, method, location, f"{direction}_{suffix}", detail)

        if old.get("type") != new.get("type"):
            emit("type_changed", f"type changed from {old.get('type')!r} to {new.get('type')!r}")

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is not None or new_enum is not None:
            if new_enum is not None and (old_enum is None or any(v not in new_enum for v in old_enum)):
                removed = [] if old_enum is None else [v for v in old_enum if v not in new_enum]
                emit("enum_narrowed", f"enum narrowed; removed values: {_format_values(removed) or '(enum added)'}")
            if old_enum is not None and (new_enum is None or any(v not in old_enum for v in new_enum)):
                added = [] if new_enum is None else [v for v in new_enum if v not in old_enum]
                emit("enum_widened", f"enum widened; added values: {_format_values(added) or '(enum removed)'}")

        old_props = old.get("properties") or {}
        new_props = new.get("properties") or {}
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{pointer}/properties/{_escape(name)}"
            child_location = f"{where}{child}"
            if name not in new_props:
                self.emit(path, method, child_location, f"{direction}_property_removed", f"property {name!r} was removed")
            elif name not in old_props:
                if direction == "response":
                    kind = "response_property_added"
                elif name in new_required:
                    kind = "request_property_added_required"
                else:
                    kind = "request_property_added_optional"
                self.emit(path, method, child_location, kind, f"property {name!r} was added")
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    self.emit(
                        path, method, child_location, "request_property_became_required", f"property {name!r} became required"
                    )
                elif direction == "request" and name in old_required and name not in new_required:
                    self.emit(
                        path, method, child_location, "request_property_became_optional", f"property {name!r} became optional"
                    )
                self.diff_schema(path, method, where, child, old_props[name], new_props[name], direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, where, f"{pointer}/items", old["items"], new["items"], direction, seen)


def _parameters(
    document: Mapping[str, Any], path_item: Mapping[str, Any], operation: Mapping[str, Any]
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Merge path-level and operation-level parameters; the operation wins."""
    params: dict[tuple[str, str], Mapping[str, Any]] = {}
    for raw in [*(path_item.get("parameters") or []), *(operation.get("parameters") or [])]:
        param, _ = _deref(document, raw)
        if "name" in param and "in" in param:
            params[(str(param["in"]), str(param["name"]))] = param
    return params


def _is_required_param(param: Mapping[str, Any]) -> bool:
    return param.get("in") == "path" or bool(param.get("required"))
