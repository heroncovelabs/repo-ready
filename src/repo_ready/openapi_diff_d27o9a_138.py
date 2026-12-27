"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents -- paths, HTTP methods, parameters, JSON request body
schemas and response status codes with their schemas -- and returns a
:class:`OpenApiDiff` holding one :class:`Change` per difference, each marked
:data:`BREAKING` or :data:`NON_BREAKING`:

Breaking
    ``path_removed``, ``operation_removed``, ``required_parameter_added``
    (new required parameter, or an optional one made required),
    ``request_field_required`` (new required request field, or an optional
    one made required), ``enum_narrowed`` (a request enum lost a value),
    ``response_status_removed`` and ``response_property_removed``.
Non-breaking
    ``path_added``, ``operation_added``, ``optional_parameter_added``,
    ``request_field_added`` (new optional request field), ``enum_widened``
    (a request enum gained a value), ``response_status_added`` and
    ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved and recursive schemas are visited once
per reference pair.  Changes are sorted by path, method, location and kind,
so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, such
    as ``"parameter query:limit"`` or ``"response 200 application/json
    .items[].id"``, and is ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, path: str, method: str, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def diff(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                self.add(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.diff_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def diff_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            base_op, candidate_op = base_item.get(method), candidate_item.get(method)
            route = f"{method.upper()} {path}"
            if base_op is None and candidate_op is None:
                continue
            if candidate_op is None:
                self.add(path, method, "", "operation_removed", BREAKING, f"operation {route} was removed")
            elif base_op is None:
                self.add(path, method, "", "operation_added", NON_BREAKING, f"operation {route} was added")
            else:
                base_params = _parameters(self.base, base_item, _mapping(base_op))
                candidate_params = _parameters(self.candidate, candidate_item, _mapping(candidate_op))
                self.diff_parameters(path, method, base_params, candidate_params)
                self.diff_request_body(path, method, _mapping(base_op), _mapping(candidate_op))
                self.diff_responses(path, method, _mapping(base_op), _mapping(candidate_op))

    def diff_parameters(
        self, path: str, method: str, base_params: dict[str, Mapping], candidate_params: dict[str, Mapping]
    ) -> None:
        for key, parameter in sorted(candidate_params.items()):
            location = f"parameter {key}"
            required = _is_required_parameter(parameter)
            if key not in base_params:
                if required:
                    self.add(path, method, location, "required_parameter_added", BREAKING,
                             f"new required parameter {key}")
                else:
                    self.add(path, method, location, "optional_parameter_added", NON_BREAKING,
                             f"new optional parameter {key}")
                continue
            if required and not _is_required_parameter(base_params[key]):
                self.add(path, method, location, "required_parameter_added", BREAKING,
                         f"parameter {key} became required")
            self.diff_schema(path, method, location, base_params[key].get("schema"),
                             parameter.get("schema"), "", _REQUEST, frozenset())

    def diff_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body = _mapping(_resolve(self.base, base_op.get("requestBody"))[0])
        candidate_body = _mapping(_resolve(self.candidate, candidate_op.get("requestBody"))[0])
        self.diff_content(path, method, "requestBody", base_body, candidate_body, _REQUEST)

    def diff_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        for status in sorted(map(str, base_responses.keys() | candidate_responses.keys())):
            location = f"response {status}"
            if status not in candidate_responses:
                self.add(path, method, location, "response_status_removed", BREAKING,
                         f"response status {status} was removed")
            elif status not in base_responses:
                self.add(path, method, location, "response_status_added", NON_BREAKING,
                         f"response status {status} was added")
            else:
                base_response = _mapping(_resolve(self.base, base_responses[status])[0])
                candidate_response = _mapping(_resolve(self.candidate, candidate_responses[status])[0])
                self.diff_content(path, method, location, base_response, candidate_response, _RESPONSE)

    def diff_content(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self.diff_schema(
                path, method, f"{location} {media_type}",
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                "", direction, frozenset(),
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: object,
        candidate_schema: object,
        pointer: str,
        direction: str,
        visited: frozenset,
    ) -> None:
        base_schema, base_refs = _resolve(self.base, base_schema)
        candidate_schema, candidate_refs = _resolve(self.candidate, candidate_schema)
        if base_refs or candidate_refs:
            ref_pair = (base_refs, candidate_refs)
            if ref_pair in visited:
                return
            visited = visited | {ref_pair}
        base_schema, candidate_schema = _mapping(base_schema), _mapping(candidate_schema)
        where = f"{location} {pointer}" if pointer else location

        if direction == _REQUEST and "enum" in base_schema and "enum" in candidate_schema:
            self.diff_enum(path, method, where, base_schema["enum"], candidate_schema["enum"])

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{pointer}.{name}"
            field_where = f"{location} {field}"
            if direction == _RESPONSE:
                if name not in candidate_props:
                    self.add(path, method, field_where, "response_property_removed", BREAKING,
                             f"response property {field} was removed")
                elif name not in base_props:
                    self.add(path, method, field_where, "response_property_added", NON_BREAKING,
                             f"response property {field} was added")
            elif name in candidate_props:
                newly_required = name in candidate_required and (
                    name not in base_props or name not in base_required
                )
                if newly_required:
                    self.add(path, method, field_where, "request_field_required", BREAKING,
                             f"request field {field} is now required")
                elif name not in base_props:
                    self.add(path, method, field_where, "request_field_added", NON_BREAKING,
                             f"optional request field {field} was added")
            if name in base_props and name in candidate_props:
                self.diff_schema(path, method, location, base_props[name], candidate_props[name],
                                 field, direction, visited)

        if "items" in base_schema and "items" in candidate_schema:
            self.diff_schema(path, method, location, base_schema["items"], candidate_schema["items"],
                             f"{pointer}[]", direction, visited)

    def diff_enum(self, path: str, method: str, where: str, base_enum: object, candidate_enum: object) -> None:
        base_values = {_canonical(value) for value in _list(base_enum)}
        candidate_values = {_canonical(value) for value in _list(candidate_enum)}
        removed, added = sorted(base_values - candidate_values), sorted(candidate_values - base_values)
        if removed:
            self.add(path, method, where, "enum_narrowed", BREAKING,
                     f"enum values removed: {', '.join(removed)}")
        if added:
            self.add(path, method, where, "enum_widened", NON_BREAKING,
                     f"enum values added: {', '.join(added)}")


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return value if isinstance(value, list) else []


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _resolve(document: Mapping, node: object) -> tuple[object, tuple[str, ...]]:
    """Follow local ``$ref`` pointers from ``node``; return it and the refs taken."""
    refs: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in refs:
            raise ValueError(f"circular $ref {ref!r}")
        refs.append(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, tuple(refs)


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, Mapping]:
    """Map ``"in:name"`` to each effective parameter, operation-level winning."""
    result: dict[str, Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in _list(declared):
            parameter = _mapping(_resolve(document, entry)[0])
            if "name" in parameter and "in" in parameter:
                result[f"{parameter['in']}:{parameter['name']}"] = parameter
    return result


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the classified changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiff(tuple(sorted(differ.changes)))
