"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the
specification: paths, HTTP methods, parameters, JSON request body schemas and
response status codes with their schemas.  Each difference becomes one
:class:`SpecChange` whose ``kind`` is a key of :data:`CHANGE_SEVERITY`.

Breaking changes are those that can fail an existing client: a removed path,
method or response status code, a newly required parameter or request field,
a narrowed enum, a changed schema type and a removed response property.
Additions a client may ignore (new paths, methods, status codes, optional
parameters, optional request fields and response properties) and widened
enums are non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``,
so a field is located by a dotted pointer such as ``requestBody.address.zip``
or ``responses.200.items[].id``.  Local ``$ref`` pointers are resolved;
a recursive schema is compared only once per pair of references.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiDiff",
    "SpecChange",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Every change kind and its severity.
CHANGE_SEVERITY = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "method_removed": BREAKING,
    "method_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "parameter_became_required": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "request_field_required_added": BREAKING,
    "request_field_became_required": BREAKING,
    "request_field_optional_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "type_changed": BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_JSON = "application/json"


@dataclass(frozen=True)
class SpecChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the parameter, field or status code involved, empty
    for path and method changes.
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
    """Sorted changes and the gate verdict derived from them."""

    changes: tuple[SpecChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


class _Collector:
    """Accumulate changes for one operation (or one path)."""

    def __init__(self, path: str, method: str = "") -> None:
        self.path = path
        self.method = method
        self.changes: list[SpecChange] = []

    def add(self, kind: str, location: str, message: str) -> None:
        self.changes.append(
            SpecChange(self.path, self.method, location, kind, CHANGE_SEVERITY[kind], message)
        )


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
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
    return node, ref


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
    """Map ``(in, name)`` to the effective parameter of an operation."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters") or [], operation.get("parameters") or []):
        for entry in declared:
            parameter = _mapping(_resolve(document, entry)[0])
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _json_schema(document: Mapping, holder: object) -> object:
    """Return the JSON media type schema of a request body or response."""
    holder = _mapping(_resolve(document, holder)[0])
    return _mapping(_mapping(holder.get("content")).get(_JSON)).get("schema")


class _SchemaDiff:
    """Recursive schema comparison in request or response direction."""

    def __init__(self, base: Mapping, candidate: Mapping, out: _Collector, request: bool) -> None:
        self.base = base
        self.candidate = candidate
        self.out = out
        self.request = request
        self.visited: set[tuple[str | None, str | None]] = set()

    def compare(self, old: object, new: object, pointer: str) -> None:
        old, old_ref = _resolve(self.base, old)
        new, new_ref = _resolve(self.candidate, new)
        if old_ref is not None and new_ref is not None:
            if (old_ref, new_ref) in self.visited:
                return
            self.visited.add((old_ref, new_ref))
        old, new = _mapping(old), _mapping(new)

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.out.add(
                "type_changed", pointer,
                f"{pointer} type changed from {old['type']!r} to {new['type']!r}",
            )
            return
        self._enum(old, new, pointer)
        self._properties(old, new, pointer)
        if "items" in old and "items" in new:
            self.compare(old["items"], new["items"], f"{pointer}[]")

    def _enum(self, old: Mapping, new: Mapping, pointer: str) -> None:
        if "enum" not in new:
            return
        new_values = list(new["enum"])
        if "enum" not in old:
            self.out.add("enum_narrowed", pointer, f"{pointer} is now restricted to {new_values!r}")
            return
        old_values = list(old["enum"])
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self.out.add("enum_narrowed", pointer, f"{pointer} enum no longer allows {removed!r}")
        if added:
            self.out.add("enum_widened", pointer, f"{pointer} enum now also allows {added!r}")

    def _properties(self, old: Mapping, new: Mapping, pointer: str) -> None:
        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])

        for name in sorted(set(old_props) | set(new_props)):
            field = f"{pointer}.{name}"
            if name not in new_props:
                kind = "request_field_removed" if self.request else "response_property_removed"
                self.out.add(kind, field, f"{field} was removed")
            elif name not in old_props:
                if not self.request:
                    self.out.add("response_property_added", field, f"{field} was added")
                elif name in new_required:
                    self.out.add(
                        "request_field_required_added", field, f"required {field} was added"
                    )
                else:
                    self.out.add(
                        "request_field_optional_added", field, f"optional {field} was added"
                    )
            else:
                if self.request and name in new_required and name not in old_required:
                    self.out.add(
                        "request_field_became_required", field, f"{field} is now required"
                    )
                self.compare(old_props[name], new_props[name], field)


def _compare_operation(
    base: Mapping, candidate: Mapping, old_item: Mapping, new_item: Mapping,
    old_op: Mapping, new_op: Mapping, out: _Collector,
) -> None:
    old_params = _parameters(base, old_item, old_op)
    new_params = _parameters(candidate, new_item, new_op)
    for key in sorted(new_params):
        location, name = key
        label = f"{location}.{name}"
        new_param = new_params[key]
        if key not in old_params:
            if _is_required(new_param):
                out.add("required_parameter_added", label, f"required parameter {label} was added")
            else:
                out.add("optional_parameter_added", label, f"optional parameter {label} was added")
            continue
        old_param = old_params[key]
        if _is_required(new_param) and not _is_required(old_param):
            out.add("parameter_became_required", label, f"parameter {label} is now required")
        _SchemaDiff(base, candidate, out, request=True).compare(
            old_param.get("schema"), new_param.get("schema"), label
        )

    if "requestBody" in old_op and "requestBody" in new_op:
        _SchemaDiff(base, candidate, out, request=True).compare(
            _json_schema(base, old_op["requestBody"]),
            _json_schema(candidate, new_op["requestBody"]),
            "requestBody",
        )

    # Status codes are keyed as strings; YAML loaders may produce integers.
    old_responses = {str(k): v for k, v in _mapping(old_op.get("responses")).items()}
    new_responses = {str(k): v for k, v in _mapping(new_op.get("responses")).items()}
    for status in sorted(set(old_responses) | set(new_responses)):
        label = f"responses.{status}"
        if status not in new_responses:
            out.add("response_status_removed", label, f"response {status} was removed")
        elif status not in old_responses:
            out.add("response_status_added", label, f"response {status} was added")
        else:
            _SchemaDiff(base, candidate, out, request=False).compare(
                _json_schema(base, old_responses[status]),
                _json_schema(candidate, new_responses[status]),
                label,
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Raises:
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))
    changes: list[SpecChange] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths or path not in old_paths:
            path_out = _Collector(path)
            if path not in new_paths:
                path_out.add("path_removed", "", f"path {path} was removed")
            else:
                path_out.add("path_added", "", f"path {path} was added")
            changes.extend(path_out.changes)
            continue

        old_item, new_item = _mapping(old_paths[path]), _mapping(new_paths[path])
        for method in HTTP_METHODS:
            out = _Collector(path, method)
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                out.add("method_removed", "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                out.add("method_added", "", f"operation {route} was added")
            elif method in old_item:
                _compare_operation(
                    base, candidate, old_item, new_item,
                    _mapping(old_item[method]), _mapping(new_item[method]), out,
                )
            changes.extend(out.changes)

    changes.sort(key=lambda c: (c.path, c.method, c.location, c.kind))
    return OpenApiDiff(tuple(changes))
