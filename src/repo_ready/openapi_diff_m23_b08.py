"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) across a
subset of the specification: paths, HTTP methods, parameters, request body
schemas and response status codes and schemas.  Every difference becomes one
:class:`ApiChange` with a ``severity`` of ``"breaking"`` or ``"non_breaking"``:

======================================  ============  ==========================
kind                                    severity      meaning
======================================  ============  ==========================
``path_removed``                        breaking      a path disappeared
``path_added``                          non_breaking  a new path
``operation_removed``                   breaking      a method of a kept path
                                                      disappeared
``operation_added``                     non_breaking  a new method on a kept path
``parameter_newly_required``            breaking      a parameter is required now
                                                      and was not before
``optional_parameter_added``            non_breaking  a new optional parameter
``request_body_newly_required``         breaking      the request body became
                                                      required
``request_field_newly_required``        breaking      a request schema field is
                                                      required now and was not
``request_field_added``                 non_breaking  a new optional request field
``enum_narrowed``                       breaking      an enum lost values
``enum_widened``                        non_breaking  an enum gained values
``response_status_removed``             breaking      a status code disappeared
``response_status_added``               non_breaking  a new status code
``response_property_removed``           breaking      a response schema property
                                                      disappeared
``response_property_added``             non_breaking  a new response property
======================================  ============  ==========================

Schemas are compared recursively through ``properties`` and array ``items``
for every media type both documents declare.  Local ``$ref`` pointers are
resolved, and recursive schemas are walked only once per pair of schemas.

Each change's ``location`` names where it happened, for example
``parameter:query:limit``, ``request:application/json:address.zip`` or
``response:200:application/json:[].name`` (``[]`` marks array items).
Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is empty for path and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when the candidate breaks existing clients."""
        return any(change.is_breaking for change in self.changes)


class _Collector:
    """Hold both documents and accumulate the changes found between them."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, severity: str, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(severity, kind, path, method, location, message))


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(document: Mapping, node: object) -> Mapping:
    resolved = _resolve(document, node)
    return resolved if isinstance(resolved, Mapping) else {}


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(location, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters") or [], operation.get("parameters") or []):
        for entry in declared:
            parameter = _mapping(document, entry)
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if not prefix.endswith(":") else f"{prefix}{name}"


def _diff_enum(
    out: _Collector, path: str, method: str, location: str, old: Mapping, new: Mapping
) -> None:
    if "enum" not in old or "enum" not in new:
        return
    old_values, new_values = list(old["enum"]), list(new["enum"])
    removed = [value for value in old_values if value not in new_values]
    added = [value for value in new_values if value not in old_values]
    if removed:
        out.add(BREAKING, "enum_narrowed", path, method, location,
                f"enum at {location} no longer allows {', '.join(sorted(map(repr, removed)))}")
    if added:
        out.add(NON_BREAKING, "enum_widened", path, method, location,
                f"enum at {location} now also allows {', '.join(sorted(map(repr, added)))}")


def _diff_schema(
    out: _Collector,
    path: str,
    method: str,
    location: str,
    old_node: object,
    new_node: object,
    is_request: bool,
    visited: frozenset[tuple[int, int]] = frozenset(),
) -> None:
    """Recursively compare a request or response schema pair."""
    old = _mapping(out.base, old_node)
    new = _mapping(out.candidate, new_node)
    pair = (id(old), id(new))
    if pair in visited:
        return
    visited = visited | {pair}

    _diff_enum(out, path, method, location, old, new)

    old_props = _mapping(out.base, old.get("properties"))
    new_props = _mapping(out.candidate, new.get("properties"))
    old_required = set(old.get("required") or [])
    new_required = set(new.get("required") or [])
    for name in sorted(set(old_props) | set(new_props)):
        field = _join(location, name)
        if is_request:
            if name in new_required and name not in old_required:
                out.add(BREAKING, "request_field_newly_required", path, method, field,
                        f"request field {field} is now required")
            elif name not in old_props:
                out.add(NON_BREAKING, "request_field_added", path, method, field,
                        f"optional request field {field} was added")
        elif name not in new_props:
            out.add(BREAKING, "response_property_removed", path, method, field,
                    f"response property {field} was removed")
        elif name not in old_props:
            out.add(NON_BREAKING, "response_property_added", path, method, field,
                    f"response property {field} was added")
        if name in old_props and name in new_props:
            _diff_schema(out, path, method, field, old_props[name], new_props[name],
                         is_request, visited)

    if "items" in old and "items" in new:
        _diff_schema(out, path, method, f"{location}[]", old["items"], new["items"],
                     is_request, visited)


def _diff_content(
    out: _Collector, path: str, method: str, prefix: str, old: Mapping, new: Mapping,
    is_request: bool,
) -> None:
    old_content = _mapping(out.base, old.get("content"))
    new_content = _mapping(out.candidate, new.get("content"))
    for media_type in sorted(set(old_content) & set(new_content)):
        old_media = _mapping(out.base, old_content[media_type])
        new_media = _mapping(out.candidate, new_content[media_type])
        _diff_schema(out, path, method, f"{prefix}:{media_type}:", old_media.get("schema"),
                     new_media.get("schema"), is_request)


def _diff_operation(
    out: _Collector, path: str, method: str,
    old_item: Mapping, new_item: Mapping, old_op: Mapping, new_op: Mapping,
) -> None:
    route = f"{method.upper()} {path}"

    old_params = _parameters(out.base, old_item, old_op)
    new_params = _parameters(out.candidate, new_item, new_op)
    for (location, name), required in sorted(new_params.items()):
        where = f"parameter:{location}:{name}"
        if required and not old_params.get((location, name), False):
            out.add(BREAKING, "parameter_newly_required", path, method, where,
                    f"{route} now requires {location} parameter {name!r}")
        elif (location, name) not in old_params:
            out.add(NON_BREAKING, "optional_parameter_added", path, method, where,
                    f"{route} accepts new optional {location} parameter {name!r}")

    old_body = _mapping(out.base, old_op.get("requestBody"))
    new_body = _mapping(out.candidate, new_op.get("requestBody"))
    if new_body.get("required") is True and old_body.get("required") is not True:
        out.add(BREAKING, "request_body_newly_required", path, method, "request",
                f"{route} now requires a request body")
    _diff_content(out, path, method, "request", old_body, new_body, is_request=True)

    old_responses = _mapping(out.base, old_op.get("responses"))
    new_responses = _mapping(out.candidate, new_op.get("responses"))
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        where = f"response:{status}"
        old_response = _response(old_responses, status)
        new_response = _response(new_responses, status)
        if new_response is None:
            out.add(BREAKING, "response_status_removed", path, method, where,
                    f"{route} no longer returns status {status}")
        elif old_response is None:
            out.add(NON_BREAKING, "response_status_added", path, method, where,
                    f"{route} may now return status {status}")
        else:
            _diff_content(out, path, method, where,
                          _mapping(out.base, old_response),
                          _mapping(out.candidate, new_response), is_request=False)


def _response(responses: Mapping, status: str) -> object | None:
    """Return the response for ``status``, accepting integer keys from YAML loaders."""
    for key, value in responses.items():
        if str(key) == status:
            return value
    return None


def _paths(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    paths = document.get("paths") or {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label}: 'paths' must be an object")
    return paths


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths`` is not an object or a ``$ref`` is not
            local, circular or unresolvable.
    """
    old_paths = _paths(base, "base")
    new_paths = _paths(candidate, "candidate")
    out = _Collector(base, candidate)

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            out.add(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
            continue
        if path not in old_paths:
            out.add(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
            continue
        old_item = _mapping(base, old_paths[path])
        new_item = _mapping(candidate, new_paths[path])
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                out.add(BREAKING, "operation_removed", path, method, "",
                        f"operation {route} was removed")
            elif old_op is None and new_op is not None:
                out.add(NON_BREAKING, "operation_added", path, method, "",
                        f"operation {route} was added")
            elif old_op is not None:
                _diff_operation(out, path, method, old_item, new_item,
                                _mapping(base, old_op), _mapping(candidate, new_op))

    return OpenApiDiff(tuple(sorted(out.changes, key=_sort_key)))
