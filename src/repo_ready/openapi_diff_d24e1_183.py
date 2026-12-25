"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the subset of an
OpenAPI 3 document that describes the HTTP contract and returns an
:class:`OpenApiDiff`:

- ``paths`` and HTTP methods (removed endpoints are breaking);
- operation parameters, merged from path-level and operation-level
  ``parameters`` and identified by ``(in, name)``;
- ``requestBody`` presence, ``required`` flag and media types;
- ``responses`` status codes and media types;
- JSON schemas of those bodies: ``type``, ``enum``, object ``properties``
  with their ``required`` lists, and array ``items`` (nested to any depth).

Local ``$ref`` pointers (``#/components/...``) are resolved on both sides.
Schemas, parameters, bodies and responses may be referenced; recursive
schemas are compared once per pair of nodes.  Unsupported keywords such as
``allOf``, ``oneOf``, ``anyOf`` and ``additionalProperties`` are ignored.

Breaking versus non-breaking follows the client's point of view, and each
kind's verdict is fixed in :data:`CHANGE_KINDS`:

- request fields and parameters: a newly required field or parameter, an
  optional one that became required, a removed field or parameter, a changed
  ``type`` and a narrowed ``enum`` (including an ``enum`` added where none
  existed) are breaking; a new optional field, a field that became optional,
  and a widened ``enum`` are not;
- responses: a removed property, a property that became optional, a changed
  ``type`` and a narrowed ``enum`` (including one added where none existed)
  are breaking; a new property, a property that became required, and a
  widened ``enum`` are not;
- endpoints, methods, status codes and media types: removing one is
  breaking, adding one is not.

``has_breaking_changes`` is the gate verdict.  Changes are sorted by path,
method, status, location, name, kind and message, so the result depends only
on the documents' contents.  Only the Python standard library is used.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Every change kind mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "parameter_removed": True,
    "parameter_added": False,
    "required_parameter_added": True,
    "parameter_made_optional": False,
    "request_body_removed": True,
    "request_body_added": False,
    "request_body_required": True,
    "request_body_made_optional": False,
    "media_type_removed": True,
    "media_type_added": False,
    "request_field_removed": True,
    "request_field_added": False,
    "request_field_required": True,
    "request_field_made_optional": False,
    "response_status_removed": True,
    "response_status_added": False,
    "response_field_removed": True,
    "response_field_added": False,
    "response_field_made_optional": True,
    "response_field_made_required": False,
    "type_changed": True,
    "enum_narrowed": True,
    "enum_widened": False,
}

_MAX_REF_DEPTH = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One change between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``status`` is the response status code (``"default"`` included).
    ``location`` is the parameter's ``in`` value, ``"request_body"`` or
    ``"response"``.  ``name`` is the parameter name, the media type, or the
    dotted property path inside a schema (array items appear as ``[]``).
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    status: str | None
    location: str | None
    name: str | None
    message: str

    def sort_key(self) -> tuple[str, str, str, str, str, str, str]:
        return (
            self.path,
            self.method or "",
            self.status or "",
            self.location or "",
            self.name or "",
            self.kind,
            self.message,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[OpenApiChange, ...] = field(default=())

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Scope:
    path: str
    method: str | None = None
    status: str | None = None
    location: str | None = None
    direction: str | None = None  # "request" or "response" for schema fields


def _load(document: object, label: str) -> Mapping:
    if document is None:
        return {}
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise ValueError(f"{label} must be an OpenAPI object or JSON text")
    version = document.get("openapi")
    if not (isinstance(version, str) and version.startswith("3.")):
        raise ValueError(f"{label} is not an OpenAPI 3.x document: openapi={version!r}")
    paths = document.get("paths", {})
    if paths is not None and not isinstance(paths, Mapping):
        raise ValueError(f"{label} paths must be an object")
    return document


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; ``None`` becomes an empty mapping."""
    if node is None:
        return {}
    depth = 0
    while isinstance(node, Mapping) and "$ref" in node:
        depth += 1
        if depth > _MAX_REF_DEPTH:
            raise ValueError(f"$ref chain too deep at {node['$ref']!r}")
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported: {ref!r}")
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[token]
        node = target
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"expected an object, found {type(node).__name__}")
    return node


def _join(prefix: str | None, name: str) -> str:
    return name if not prefix else f"{prefix}.{name}"


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self._active: set[tuple[int, int]] = set()

    def _emit(self, kind: str, scope: _Scope, name: str | None, message: str) -> None:
        self.changes.append(
            OpenApiChange(
                kind=kind,
                breaking=CHANGE_KINDS[kind],
                path=scope.path,
                method=scope.method,
                status=scope.status,
                location=scope.location,
                name=name,
                message=message,
            )
        )

    # -- paths and operations -------------------------------------------------

    def run(self) -> tuple[OpenApiChange, ...]:
        base_paths = self.base.get("paths") or {}
        cand_paths = self.candidate.get("paths") or {}
        for path in sorted(set(base_paths) | set(cand_paths)):
            scope = _Scope(path=path)
            if path not in cand_paths:
                self._emit("path_removed", scope, None, f"path {path} was removed")
                continue
            if path not in base_paths:
                self._emit("path_added", scope, None, f"path {path} was added")
                continue
            base_item = _resolve(self.base, base_paths[path])
            cand_item = _resolve(self.candidate, cand_paths[path])
            for method in HTTP_METHODS:
                in_base = method in base_item
                in_cand = method in cand_item
                op_scope = _Scope(path=path, method=method)
                if in_base and not in_cand:
                    self._emit("operation_removed", op_scope, None,
                               f"{method.upper()} {path} was removed")
                elif in_cand and not in_base:
                    self._emit("operation_added", op_scope, None,
                               f"{method.upper()} {path} was added")
                elif in_base and in_cand:
                    self._diff_operation(
                        op_scope,
                        self._operation(self.base, base_item, base_item[method]),
                        self._operation(self.candidate, cand_item, cand_item[method]),
                    )
        return tuple(sorted(self.changes, key=OpenApiChange.sort_key))

    def _operation(self, doc: Mapping, item: Mapping, op: object) -> Mapping:
        """Return the operation with its effective (path-merged) parameters."""
        op = _resolve(doc, op)
        merged: dict[tuple[str, str], Mapping] = {}
        for param in list(item.get("parameters") or []) + list(op.get("parameters") or []):
            resolved = _resolve(doc, param)
            merged[(str(resolved.get("in")), str(resolved.get("name")))] = resolved
        return {"parameters": merged, "requestBody": op.get("requestBody"),
                "responses": op.get("responses") or {}}

    def _diff_operation(self, scope: _Scope, base: Mapping, cand: Mapping) -> None:
        self._diff_parameters(scope, base["parameters"], cand["parameters"])
        self._diff_request_body(scope, base["requestBody"], cand["requestBody"])
        self._diff_responses(scope, base["responses"], cand["responses"])

    # -- parameters -----------------------------------------------------------

    def _diff_parameters(self, scope: _Scope, base: Mapping, cand: Mapping) -> None:
        for key in sorted(set(base) | set(cand)):
            location, name = key
            param_scope = _Scope(path=scope.path, method=scope.method,
                                 location=location)
            if key not in cand:
                self._emit("parameter_removed", param_scope, name,
                           f"{location} parameter {name} was removed")
                continue
            cand_param = cand[key]
            if key not in base:
                if cand_param.get("required") is True or location == "path":
                    self._emit("required_parameter_added", param_scope, name,
                               f"new required {location} parameter {name}")
                else:
                    self._emit("parameter_added", param_scope, name,
                               f"new optional {location} parameter {name}")
                continue
            base_param = base[key]
            base_req = base_param.get("required") is True or location == "path"
            cand_req = cand_param.get("required") is True or location == "path"
            if not base_req and cand_req:
                self._emit("required_parameter_added", param_scope, name,
                           f"{location} parameter {name} became required")
            elif base_req and not cand_req:
                self._emit("parameter_made_optional", param_scope, name,
                           f"{location} parameter {name} became optional")
            self._diff_scalar(
                param_scope, name,
                _resolve(self.base, base_param.get("schema")),
                _resolve(self.candidate, cand_param.get("schema")),
            )

    # -- request bodies and responses -----------------------------------------

    def _diff_request_body(self, scope: _Scope, base_raw: object, cand_raw: object) -> None:
        base = _resolve(self.base, base_raw) if base_raw is not None else None
        cand = _resolve(self.candidate, cand_raw) if cand_raw is not None else None
        body_scope = _Scope(path=scope.path, method=scope.method,
                            location="request_body", direction="request")
        if base is None and cand is None:
            return
        if base is None:
            if cand.get("required") is True:
                self._emit("request_body_required", body_scope, None,
                           "new required request body")
            else:
                self._emit("request_body_added", body_scope, None, "new optional request body")
            return
        if cand is None:
            self._emit("request_body_removed", body_scope, None, "request body was removed")
            return
        if base.get("required") is not True and cand.get("required") is True:
            self._emit("request_body_required", body_scope, None,
                       "request body became required")
        elif base.get("required") is True and cand.get("required") is not True:
            self._emit("request_body_made_optional", body_scope, None,
                       "request body became optional")
        self._diff_media_types(body_scope, base, cand)

    def _diff_responses(self, scope: _Scope, base: Mapping, cand: Mapping) -> None:
        for status in sorted(set(base) | set(cand), key=str):
            status_str = str(status)
            resp_scope = _Scope(path=scope.path, method=scope.method, status=status_str,
                                location="response", direction="response")
            if status not in cand:
                self._emit("response_status_removed", resp_scope, None,
                           f"response {status_str} was removed")
                continue
            if status not in base:
                self._emit("response_status_added", resp_scope, None,
                           f"response {status_str} was added")
                continue
            self._diff_media_types(
                resp_scope,
                _resolve(self.base, base[status]),
                _resolve(self.candidate, cand[status]),
            )

    def _diff_media_types(self, scope: _Scope, base: Mapping, cand: Mapping) -> None:
        base_content = _resolve_content(base.get("content"))
        cand_content = _resolve_content(cand.get("content"))
        for media in sorted(set(base_content) | set(cand_content)):
            if media not in cand_content:
                self._emit("media_type_removed", scope, media,
                           f"media type {media} was removed")
            elif media not in base_content:
                self._emit("media_type_added", scope, media,
                           f"media type {media} was added")
            else:
                self._diff_schema(
                    scope,
                    _resolve(self.base, base_content[media].get("schema")),
                    _resolve(self.candidate, cand_content[media].get("schema")),
                    None,
                )

    # -- schemas ----------------------------------------------------------------

    def _diff_scalar(self, scope: _Scope, name: str | None,
                     base: Mapping, cand: Mapping) -> bool:
        """Compare ``type`` and ``enum``.  Returns False when the type changed."""
        base_type = base.get("type")
        cand_type = cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._emit("type_changed", scope, name,
                       f"type of {name or 'value'} changed from {base_type} to {cand_type}")
            return False
        if "enum" in cand:
            if "enum" not in base:
                self._emit("enum_narrowed", scope, name,
                           f"enum added to {name or 'value'}: {_json(cand['enum'])}")
            else:
                base_values = list(base["enum"])
                cand_values = list(cand["enum"])
                removed = [v for v in base_values if v not in cand_values]
                added = [v for v in cand_values if v not in base_values]
                if removed:
                    self._emit("enum_narrowed", scope, name,
                               f"enum of {name or 'value'} lost values {_json(removed)}")
                if added:
                    self._emit("enum_widened", scope, name,
                               f"enum of {name or 'value'} gained values {_json(added)}")
        elif "enum" in base:
            self._emit("enum_widened", scope, name,
                       f"enum constraint removed from {name or 'value'}")
        return True

    def _diff_schema(self, scope: _Scope, base: Mapping, cand: Mapping,
                     prefix: str | None) -> None:
        key = (id(base), id(cand))
        if key in self._active:
            return  # recursive schema already being compared on this path
        self._active.add(key)
        try:
            if not self._diff_scalar(scope, prefix, base, cand):
                return
            base_props = _resolve_props(base.get("properties"))
            cand_props = _resolve_props(cand.get("properties"))
            base_req = set(base.get("required") or [])
            cand_req = set(cand.get("required") or [])
            for name in sorted(set(base_props) | set(cand_props)):
                full = _join(prefix, name)
                if name not in cand_props:
                    if scope.direction == "request":
                        self._emit("request_field_removed", scope, full,
                                   f"request field {full} was removed")
                    else:
                        self._emit("response_field_removed", scope, full,
                                   f"response field {full} was removed")
                    continue
                if name not in base_props:
                    if scope.direction == "request" and name in cand_req:
                        self._emit("request_field_required", scope, full,
                                   f"new required request field {full}")
                    elif scope.direction == "request":
                        self._emit("request_field_added", scope, full,
                                   f"new optional request field {full}")
                    else:
                        self._emit("response_field_added", scope, full,
                                   f"new response field {full}")
                    continue
                self._diff_property_required(scope, full, name in base_req, name in cand_req)
                self._diff_schema(
                    scope,
                    _resolve(self.base, base_props[name]),
                    _resolve(self.candidate, cand_props[name]),
                    full,
                )
            base_items = base.get("items")
            cand_items = cand.get("items")
            if base_items is not None and cand_items is not None:
                self._diff_schema(
                    scope,
                    _resolve(self.base, base_items),
                    _resolve(self.candidate, cand_items),
                    _join(prefix, "[]"),
                )
        finally:
            self._active.discard(key)

    def _diff_property_required(self, scope: _Scope, full: str,
                                base_required: bool, cand_required: bool) -> None:
        if scope.direction == "request":
            if not base_required and cand_required:
                self._emit("request_field_required", scope, full,
                           f"request field {full} became required")
            elif base_required and not cand_required:
                self._emit("request_field_made_optional", scope, full,
                           f"request field {full} became optional")
        else:
            if base_required and not cand_required:
                self._emit("response_field_made_optional", scope, full,
                           f"response field {full} is no longer guaranteed")
            elif not base_required and cand_required:
                self._emit("response_field_made_required", scope, full,
                           f"response field {full} is now always present")


def _resolve_content(content: object) -> dict[str, Mapping]:
    if content is None:
        return {}
    if not isinstance(content, Mapping):
        raise ValueError("content must be an object")
    return {str(media): value for media, value in content.items()}


def _resolve_props(props: object) -> dict[str, object]:
    if props is None:
        return {}
    if not isinstance(props, Mapping):
        raise ValueError("properties must be an object")
    return dict(props)


def compare_openapi(base: object, candidate: object) -> OpenApiDiff:
    """Compare two OpenAPI 3.x documents (mappings or JSON text).

    Returns an :class:`OpenApiDiff` whose ``changes`` are sorted and whose
    ``has_breaking_changes`` is the gate verdict.
    """
    base_doc = _load(base, "base")
    cand_doc = _load(candidate, "candidate")
    changes = _Differ(base_doc, cand_doc).run()
    return OpenApiDiff(changes=changes)
