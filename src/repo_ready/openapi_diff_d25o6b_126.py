"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of an older
(base) and a newer (candidate) document and returns an
:class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per difference.

A change is *breaking* when clients or data written against the base document
may stop working with the candidate:

``path_removed`` / ``operation_removed`` (breaking)
    An endpoint, or one HTTP method on an endpoint, is gone.
``parameter_removed`` (breaking)
    A parameter identified by ``(in, name)`` is gone.
``parameter_required_added`` (breaking) / ``parameter_required_removed`` (compatible)
    A parameter became required (or a new required parameter appeared).
``parameter_added`` (compatible)
    A new optional parameter.
``property_removed`` (request: compatible, response: breaking)
    A schema property disappeared.  Removing a field a server accepts is
    harmless to clients; removing a field a server returns breaks readers.
``property_added`` (compatible)
    A new optional schema property.
``required_added`` (request: breaking, response: compatible)
    A property became required.  Requests must now send it; responses now
    always include it.
``required_removed`` (request: compatible, response: breaking)
    A property stopped being required.
``enum_narrowed`` (breaking) / ``enum_widened`` (compatible)
    ``enum`` lost or gained values, or was introduced or dropped.
``type_narrowed`` (breaking) / ``type_widened`` (compatible)
    The ``type`` set lost or gained members.
``response_removed`` (breaking) / ``response_added`` (compatible)
    A response status code is gone or new.
``media_type_removed`` (breaking) / ``media_type_added`` (compatible)
    A content media type is gone or new under a request body or response.
``request_body_required_added`` (breaking)
    A request body became required.
``path_added`` / ``operation_added`` (compatible)
    A new endpoint or HTTP method.

The schema walk recurses into ``properties``, ``items`` and schema-valued
``additionalProperties``.  ``$ref`` and the combinators (``allOf``, ...) are
not resolved.  Findings are sorted, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")


@dataclass(frozen=True, order=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is empty for path-level changes and ``location`` is empty for
    operation-level changes.  Fields are declared in sort order.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


@dataclass
class _Walk:
    """Collects changes for one operation, or one path when method is empty."""

    path: str
    method: str
    out: list[OpenApiChange]

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.out.append(
            OpenApiChange(self.path, self.method, location, kind, breaking, message)
        )


def compare_openapi(base: dict, candidate: dict) -> OpenApiDiffReport:
    """Compare two OpenAPI dicts and return the sorted change report.

    Raises :class:`TypeError` when either document, or its ``paths`` value,
    is not a dict.  A missing ``paths`` key means no endpoints.
    """
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be OpenAPI documents (dict)")
    old_paths = _paths(base)
    new_paths = _paths(candidate)
    out: list[OpenApiChange] = []

    for path in sorted(old_paths):
        if path not in new_paths:
            out.append(OpenApiChange(path, "", "", "path_removed", True, f"path {path} removed"))
            continue
        _diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]), out)
    for path in sorted(set(new_paths) - set(old_paths)):
        out.append(OpenApiChange(path, "", "", "path_added", False, f"path {path} added"))

    return OpenApiDiffReport(tuple(sorted(out)))


def _paths(spec: dict) -> dict:
    paths = spec.get("paths", {})
    if paths is None:
        return {}
    if not isinstance(paths, dict):
        raise TypeError("OpenAPI 'paths' must be a dict")
    return paths


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _diff_path_item(path: str, old_item: dict, new_item: dict, out: list[OpenApiChange]) -> None:
    old_ops = {m: old_item[m] for m in HTTP_METHODS if m in old_item}
    new_ops = {m: new_item[m] for m in HTTP_METHODS if m in new_item}

    for method in sorted(old_ops):
        if method not in new_ops:
            out.append(
                OpenApiChange(
                    path, method, "", "operation_removed", True,
                    f"{method.upper()} {path} removed",
                )
            )
            continue
        _diff_operation(
            _Walk(path, method, out),
            old_item,
            new_item,
            _mapping(old_ops[method]),
            _mapping(new_ops[method]),
        )
    for method in sorted(set(new_ops) - set(old_ops)):
        out.append(
            OpenApiChange(
                path, method, "", "operation_added", False,
                f"{method.upper()} {path} added",
            )
        )


def _effective_params(item: dict, op: dict) -> dict:
    """Map ``(in, name)`` to a parameter; operation-level entries override path-level."""
    merged: dict = {}
    for source in (item, op):
        params = source.get("parameters", [])
        if not isinstance(params, list):
            continue
        for param in params:
            if isinstance(param, dict) and "in" in param and "name" in param:
                merged[(param["in"], param["name"])] = param
    return merged


def _diff_operation(walk: _Walk, old_item: dict, new_item: dict, old_op: dict, new_op: dict) -> None:
    old_params = _effective_params(old_item, old_op)
    new_params = _effective_params(new_item, new_op)
    for key in sorted(set(old_params) | set(new_params), key=str):
        location = f"parameter:{key[0]}:{key[1]}"
        if key not in new_params:
            walk.add(location, "parameter_removed", True, f"parameter {key[1]} ({key[0]}) removed")
            continue
        new_param = new_params[key]
        if key not in old_params:
            if new_param.get("required"):
                walk.add(location, "parameter_required_added", True, f"new required parameter {key[1]} ({key[0]})")
            else:
                walk.add(location, "parameter_added", False, f"new optional parameter {key[1]} ({key[0]})")
            continue
        old_param = old_params[key]
        if not old_param.get("required") and new_param.get("required"):
            walk.add(location, "parameter_required_added", True, f"parameter {key[1]} ({key[0]}) became required")
        elif old_param.get("required") and not new_param.get("required"):
            walk.add(location, "parameter_required_removed", False, f"parameter {key[1]} ({key[0]}) no longer required")
        _diff_schema(walk, _mapping(old_param.get("schema")), _mapping(new_param.get("schema")), location + ".schema", True)

    old_body = _mapping(old_op.get("requestBody"))
    new_body = _mapping(new_op.get("requestBody"))
    if new_body.get("required") and not old_body.get("required"):
        walk.add("request_body", "request_body_required_added", True, "request body became required")
    _diff_content(walk, "request_body", old_body, new_body, True)

    old_responses = _mapping(old_op.get("responses"))
    new_responses = _mapping(new_op.get("responses"))
    for status in sorted(old_responses, key=str):
        location = f"response:{status}"
        if status not in new_responses:
            walk.add(location, "response_removed", True, f"response {status} removed")
            continue
        _diff_content(walk, location, _mapping(old_responses[status]), _mapping(new_responses[status]), False)
    for status in sorted(set(new_responses) - set(old_responses), key=str):
        walk.add(f"response:{status}", "response_added", False, f"response {status} added")


def _diff_content(walk: _Walk, prefix: str, old_owner: dict, new_owner: dict, request: bool) -> None:
    old_content = _mapping(old_owner.get("content"))
    new_content = _mapping(new_owner.get("content"))
    for media in sorted(old_content):
        location = f"{prefix}[{media}]"
        if media not in new_content:
            walk.add(location, "media_type_removed", True, f"media type {media} removed")
            continue
        _diff_schema(
            walk,
            _mapping(_mapping(old_content[media]).get("schema")),
            _mapping(_mapping(new_content[media]).get("schema")),
            location + ".schema",
            request,
        )
    for media in sorted(set(new_content) - set(old_content)):
        walk.add(f"{prefix}[{media}]", "media_type_added", False, f"media type {media} added")


def _types(schema: dict) -> frozenset | None:
    value = schema.get("type")
    if isinstance(value, str):
        return frozenset([value])
    if isinstance(value, list):
        return frozenset(v for v in value if isinstance(v, str))
    return None


def _required(schema: dict) -> set:
    value = schema.get("required")
    return {v for v in value if isinstance(v, str)} if isinstance(value, list) else set()


def _diff_schema(walk: _Walk, old: dict, new: dict, location: str, request: bool) -> None:
    """Diff two schemas.  ``request`` selects request-side or response-side rules."""
    old_types = _types(old)
    new_types = _types(new)
    if old_types is not None and new_types is not None and old_types != new_types:
        if old_types <= new_types:
            walk.add(location, "type_widened", False, f"type widened to {sorted(new_types)}")
        else:
            walk.add(location, "type_narrowed", True, f"type narrowed to {sorted(new_types)}")

    old_enum = old.get("enum") if isinstance(old.get("enum"), list) else None
    new_enum = new.get("enum") if isinstance(new.get("enum"), list) else None
    if old_enum is not None and new_enum is not None:
        if any(v not in new_enum for v in old_enum):
            walk.add(location, "enum_narrowed", True, "enum values removed")
        if any(v not in old_enum for v in new_enum):
            walk.add(location, "enum_widened", False, "enum values added")
    elif new_enum is not None:
        walk.add(location, "enum_narrowed", True, "enum introduced")
    elif old_enum is not None:
        walk.add(location, "enum_widened", False, "enum dropped")

    old_props = _mapping(old.get("properties"))
    new_props = _mapping(new.get("properties"))
    old_required = _required(old)
    new_required = _required(new)
    for name in sorted(set(old_props) | set(new_props)):
        sub = f"{location}.properties.{name}"
        if name not in new_props:
            walk.add(sub, "property_removed", not request, f"property {name} removed")
            continue
        if name not in old_props:
            walk.add(sub, "property_added", False, f"property {name} added")
        if name in new_required and name not in old_required:
            walk.add(sub, "required_added", request, f"property {name} became required")
        elif name in old_required and name not in new_required:
            walk.add(sub, "required_removed", not request, f"property {name} no longer required")
        if name in old_props:
            _diff_schema(walk, _mapping(old_props[name]), _mapping(new_props[name]), sub, request)

    for keyword in ("items", "additionalProperties"):
        if isinstance(old.get(keyword), dict) and isinstance(new.get(keyword), dict):
            _diff_schema(walk, old[keyword], new[keyword], f"{location}.{keyword}", request)
