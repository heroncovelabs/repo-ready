"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_specs` walks a base and a
candidate document side by side across paths, HTTP methods, parameters,
request body schemas and response status codes.  It returns an
:class:`OpenApiDiffReport` holding one :class:`OpenApiChange` per difference,
sorted deterministically, and a ``has_breaking_changes`` gate verdict.

Breaking changes (``breaking=True``):

``path_removed`` / ``operation_removed`` / ``response_removed``
    An endpoint, HTTP method or status code that existed before is gone.
``required_parameter_added``
    A new required parameter, or an existing one that became required.
``request_body_required_added``
    The operation now requires a request body it did not require before.
``required_request_field``
    A request field is new and required, or an existing optional request
    field became required.
``response_field_removed``
    A property that a response schema declared is gone.
``enum_narrowed`` / ``type_changed``
    Values were removed from an ``enum`` (or an ``enum`` was introduced), or
    the ``type`` of a schema changed.

Non-breaking changes (``breaking=False``):

``path_added`` / ``operation_added`` / ``response_added``
``parameter_added`` / ``parameter_removed`` / ``parameter_made_optional``
``request_field_added`` / ``request_field_removed`` / ``response_field_added``
``enum_widened``

Schemas are compared recursively through ``properties``, ``items`` and local
``$ref`` pointers such as ``#/components/schemas/Pet``.  Nested locations are
reported as dotted paths, for example ``responses.200.address.zip`` or
``requestBody.tags[]``.  Recursive schemas are compared once per pair and do
not loop.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is empty for path-level changes.  ``location`` is empty for
    changes to a whole path or operation.
    """

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    detail: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: list[OpenApiChange] = field(default_factory=list)

    @property
    def breaking_changes(self) -> list[OpenApiChange]:
        return [change for change in self.changes if change.breaking]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare two OpenAPI documents given as mappings.

    Raises :class:`TypeError` when a document or one of its sections is not
    a mapping, and :class:`ValueError` for a ``$ref`` that cannot be resolved
    locally.
    """
    old_doc = _document(base, "base")
    new_doc = _document(candidate, "candidate")
    old_paths = _mapping(old_doc.get("paths"), "base paths")
    new_paths = _mapping(new_doc.get("paths"), "candidate paths")

    changes: list[OpenApiChange] = []
    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            _emit(changes, path, "", "", "path_removed", True, "path removed")
        elif path not in old_paths:
            _emit(changes, path, "", "", "path_added", False, "path added")
        else:
            _compare_path_item(
                changes, (old_doc, new_doc), path, old_paths[path], new_paths[path]
            )

    changes.sort(key=lambda c: (c.path, c.method, c.location, c.kind, c.detail))
    return OpenApiDiffReport(changes=changes)


def _document(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} document must be a mapping, got {type(value).__name__}")
    return value


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _resolve(doc: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers until a non-reference node is reached."""
    for _ in range(_MAX_REF_HOPS):
        if not isinstance(node, Mapping) or "$ref" not in node:
            return node
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: unsupported $ref {ref!r}")
        target: object = doc
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolvable $ref {ref!r}")
            target = target[token]
        node = target
    raise ValueError(f"{label}: $ref chain longer than {_MAX_REF_HOPS} hops")


def _emit(
    changes: list[OpenApiChange],
    path: str,
    method: str,
    location: str,
    kind: str,
    breaking: bool,
    detail: str,
) -> None:
    changes.append(
        OpenApiChange(
            kind=kind,
            path=path,
            method=method,
            location=location,
            breaking=breaking,
            detail=detail,
        )
    )


def _compare_path_item(
    changes: list[OpenApiChange],
    docs: tuple[Mapping, Mapping],
    path: str,
    old_raw: object,
    new_raw: object,
) -> None:
    old_doc, new_doc = docs
    old_item = _mapping(_resolve(old_doc, old_raw, path), path)
    new_item = _mapping(_resolve(new_doc, new_raw, path), path)
    for method in HTTP_METHODS:
        in_old = method in old_item
        in_new = method in new_item
        if in_old and not in_new:
            _emit(changes, path, method, "", "operation_removed", True, "operation removed")
        elif in_new and not in_old:
            _emit(changes, path, method, "", "operation_added", False, "operation added")
        elif in_old and in_new:
            _compare_operation(
                changes,
                (old_doc, new_doc),
                path,
                method,
                old_item,
                new_item,
                _mapping(old_item[method], f"{path} {method}"),
                _mapping(new_item[method], f"{path} {method}"),
            )


def _parameters(doc: Mapping, item: Mapping, operation: Mapping, label: str) -> dict:
    """Merge path-level and operation-level parameters; operation wins."""
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters"), operation.get("parameters")):
        if not isinstance(source, list):
            continue
        for raw in source:
            param = _resolve(doc, raw, label)
            if not isinstance(param, Mapping):
                raise TypeError(f"{label}: parameter must be a mapping")
            merged[(str(param.get("in", "")), str(param.get("name", "")))] = param
    return merged


def _is_required(param: Mapping) -> bool:
    return param.get("required") is True or param.get("in") == "path"


def _compare_operation(
    changes: list[OpenApiChange],
    docs: tuple[Mapping, Mapping],
    path: str,
    method: str,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
) -> None:
    old_doc, new_doc = docs
    label = f"{path} {method}"

    old_params = _parameters(old_doc, old_item, old_op, label)
    new_params = _parameters(new_doc, new_item, new_op, label)
    for key in sorted(set(old_params) | set(new_params)):
        location = f"parameters.{key[0]}.{key[1]}"
        old_p = old_params.get(key)
        new_p = new_params.get(key)
        if old_p is None:
            if _is_required(new_p):
                _emit(changes, path, method, location, "required_parameter_added", True,
                      "required parameter added")
            else:
                _emit(changes, path, method, location, "parameter_added", False,
                      "optional parameter added")
            continue
        if new_p is None:
            _emit(changes, path, method, location, "parameter_removed", False,
                  "parameter removed")
            continue
        was_required = _is_required(old_p)
        now_required = _is_required(new_p)
        if now_required and not was_required:
            _emit(changes, path, method, location, "required_parameter_added", True,
                  "parameter became required")
        elif was_required and not now_required:
            _emit(changes, path, method, location, "parameter_made_optional", False,
                  "parameter became optional")
        _diff_schema(
            changes, docs, old_p.get("schema"), new_p.get("schema"),
            (path, method, "request"), location,
        )

    old_rb = _mapping(_resolve(old_doc, old_op.get("requestBody"), label), label)
    new_rb = _mapping(_resolve(new_doc, new_op.get("requestBody"), label), label)
    if new_rb.get("required") is True and old_rb.get("required") is not True:
        _emit(changes, path, method, "requestBody", "request_body_required_added", True,
              "request body is now required")
    _diff_content(
        changes, docs, old_rb.get("content"), new_rb.get("content"),
        (path, method, "request"), "requestBody", label,
    )

    old_responses = _mapping(old_op.get("responses"), f"{label} responses")
    new_responses = _mapping(new_op.get("responses"), f"{label} responses")
    for code in sorted(set(old_responses) | set(new_responses)):
        location = f"responses.{code}"
        if code not in new_responses:
            _emit(changes, path, method, location, "response_removed", True,
                  f"response {code} removed")
        elif code not in old_responses:
            _emit(changes, path, method, location, "response_added", False,
                  f"response {code} added")
        else:
            old_resp = _mapping(_resolve(old_doc, old_responses[code], label), label)
            new_resp = _mapping(_resolve(new_doc, new_responses[code], label), label)
            _diff_content(
                changes, docs, old_resp.get("content"), new_resp.get("content"),
                (path, method, "response"), location, label,
            )


def _diff_content(
    changes: list[OpenApiChange],
    docs: tuple[Mapping, Mapping],
    old_content: object,
    new_content: object,
    site: tuple[str, str, str],
    location: str,
    label: str,
) -> None:
    old_map = _mapping(old_content, f"{label} content")
    new_map = _mapping(new_content, f"{label} content")
    for media in sorted(set(old_map) & set(new_map)):
        old_media = _mapping(old_map[media], f"{label} content")
        new_media = _mapping(new_map[media], f"{label} content")
        _diff_schema(
            changes, docs, old_media.get("schema"), new_media.get("schema"),
            site, f"{location}.{media}",
        )


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _diff_schema(
    changes: list[OpenApiChange],
    docs: tuple[Mapping, Mapping],
    old_raw: object,
    new_raw: object,
    site: tuple[str, str, str],
    location: str,
    seen: set[tuple[int, int]] | None = None,
) -> None:
    """Diff two schemas.  ``site`` is ``(path, method, side)``; side is
    ``"request"`` or ``"response"`` and decides which field changes break."""
    old_doc, new_doc = docs
    old = _resolve(old_doc, old_raw, location)
    new = _resolve(new_doc, new_raw, location)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    if seen is None:
        seen = set()
    pair = (id(old), id(new))
    if pair in seen:
        return
    seen.add(pair)  # only the active recursion stack, so siblings are still compared

    path, method, side = site
    is_request = side == "request"

    old_type = old.get("type")
    new_type = new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        _emit(changes, path, method, location, "type_changed", True,
              f"type changed from {old_type!r} to {new_type!r}")

    old_enum = old.get("enum")
    new_enum = new.get("enum")
    if isinstance(old_enum, list) and isinstance(new_enum, list):
        removed = [v for v in old_enum if v not in new_enum]
        added = [v for v in new_enum if v not in old_enum]
        if removed:
            _emit(changes, path, method, location, "enum_narrowed", True,
                  "enum values removed: " + _format_values(removed))
        if added:
            _emit(changes, path, method, location, "enum_widened", False,
                  "enum values added: " + _format_values(added))
    elif isinstance(new_enum, list):
        _emit(changes, path, method, location, "enum_narrowed", True, "enum introduced")
    elif isinstance(old_enum, list):
        _emit(changes, path, method, location, "enum_widened", False, "enum dropped")

    old_props = _mapping(old.get("properties"), f"{location} properties")
    new_props = _mapping(new.get("properties"), f"{location} properties")
    old_required = _required_names(old)
    new_required = _required_names(new)
    for name in sorted(set(old_props) | set(new_props)):
        child = f"{location}.{name}"
        if name in old_props and name in new_props:
            _diff_schema(changes, docs, old_props[name], new_props[name], site, child, seen)
            if is_request and name in new_required and name not in old_required:
                _emit(changes, path, method, child, "required_request_field", True,
                      f"field {name!r} became required")
        elif name in old_props:
            if is_request:
                _emit(changes, path, method, child, "request_field_removed", False,
                      f"request field {name!r} removed")
            else:
                _emit(changes, path, method, child, "response_field_removed", True,
                      f"response field {name!r} removed")
        elif is_request and name in new_required:
            _emit(changes, path, method, child, "required_request_field", True,
                  f"required field {name!r} added")
        elif is_request:
            _emit(changes, path, method, child, "request_field_added", False,
                  f"optional request field {name!r} added")
        else:
            _emit(changes, path, method, child, "response_field_added", False,
                  f"response field {name!r} added")

    if "items" in old and "items" in new:
        _diff_schema(changes, docs, old["items"], new["items"], site, f"{location}[]", seen)
    seen.discard(pair)


def _format_values(values: list) -> str:
    return ", ".join(json.dumps(value, sort_keys=True) for value in values)
