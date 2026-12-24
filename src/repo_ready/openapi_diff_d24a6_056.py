"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document -- paths, HTTP methods, parameters, request
body schemas and response status codes and schemas -- and returns an
:class:`OpenApiDiffReport` holding one :class:`ChangeRecord` per difference
plus a ``has_breaking_changes`` gate verdict.

Kinds of change and their severity are listed in :data:`CHANGE_SEVERITY`.
Breaking changes are those an existing client can trip over: a removed
path, method or response status, a newly required parameter or request
field, a narrowed enum and a removed response property.  Additions that a
client may ignore, such as a new optional request field, are non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``
for every media type present in both documents.  Field names are joined
with ``.`` and array items are written as ``[]``, so ``order.lines[].sku``
names the ``sku`` property of the items of ``lines`` in ``order``.  Local
``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are compared once per pair of resolved nodes.

Records are sorted by path, method in :data:`HTTP_METHODS` order, target
and kind, so the report depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Severity of every kind of change the comparator reports.
CHANGE_SEVERITY = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "method_removed": BREAKING,
    "method_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "parameter_became_required": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "required_request_field_added": BREAKING,
    "request_field_became_required": BREAKING,
    "optional_request_field_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``target`` names what changed inside the operation, for example
    ``query:limit``, ``request application/json:address.city`` or
    ``response 200 application/json:items[].id``; it is empty for path and
    method changes.
    """

    kind: str
    severity: str
    path: str
    method: str | None
    target: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


Emit = Callable[[str, str, str], None]


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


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


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
    """Map each effective parameter, as ``in:name``, to whether it is required."""
    result: dict[str, bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(_resolve(document, entry), "parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            required = location == "path" or parameter.get("required") is True
            result[f"{location}:{name}"] = required
    return result


def _schemas(document: Mapping, holder: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    resolved = _mapping(_resolve(document, holder), "request body or response")
    content = _mapping(resolved.get("content"), "content")
    return {
        media_type: _mapping(media, f"media type {media_type}").get("schema")
        for media_type, media in content.items()
    }


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


class _SchemaComparer:
    """Recursively compare a base and a candidate schema of one direction."""

    def __init__(self, base: Mapping, candidate: Mapping, is_request: bool, emit: Emit):
        self._base = base
        self._candidate = candidate
        self._is_request = is_request
        self._emit = emit
        self._seen: set[tuple[int, int]] = set()

    def compare(self, old: object, new: object, field: str) -> None:
        old = _resolve(self._base, old)
        new = _resolve(self._candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if (id(old), id(new)) in self._seen:
            return
        self._seen.add((id(old), id(new)))
        self._compare_enum(old, new, field)
        self._compare_properties(old, new, field)
        if "items" in old and "items" in new:
            self.compare(old["items"], new["items"], f"{field}[]")

    def _compare_enum(self, old: Mapping, new: Mapping, field: str) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if not isinstance(old_enum, list) or not isinstance(new_enum, list):
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        label = field or "<root>"
        if removed:
            self._emit("enum_narrowed", field, f"enum of {label} no longer allows {removed!r}")
        if added:
            self._emit("enum_widened", field, f"enum of {label} now also allows {added!r}")

    def _compare_properties(self, old: Mapping, new: Mapping, field: str) -> None:
        old_properties = _mapping(old.get("properties"), "properties")
        new_properties = _mapping(new.get("properties"), "properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_properties) | set(new_properties)):
            child = _join(field, name)
            if name not in new_properties:
                if self._is_request:
                    self._emit("request_field_removed", child, f"request field {child} was removed")
                else:
                    self._emit(
                        "response_property_removed", child, f"response property {child} was removed"
                    )
                continue
            if name not in old_properties:
                if not self._is_request:
                    self._emit(
                        "response_property_added", child, f"response property {child} was added"
                    )
                elif name in new_required:
                    self._emit(
                        "required_request_field_added", child,
                        f"required request field {child} was added",
                    )
                else:
                    self._emit(
                        "optional_request_field_added", child,
                        f"optional request field {child} was added",
                    )
                continue
            if self._is_request and name in new_required and name not in old_required:
                self._emit(
                    "request_field_became_required", child, f"request field {child} is now required"
                )
            self.compare(old_properties[name], new_properties[name], child)


def _compare_operation(
    base: Mapping,
    candidate: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    method: str,
    emit: Emit,
) -> None:
    old_operation = _mapping(old_item[method], f"operation {method}")
    new_operation = _mapping(new_item[method], f"operation {method}")

    old_parameters = _parameters(base, old_item, old_operation)
    new_parameters = _parameters(candidate, new_item, new_operation)
    for key in sorted(set(old_parameters) | set(new_parameters)):
        if key not in new_parameters:
            emit("parameter_removed", key, f"parameter {key} was removed")
        elif key not in old_parameters:
            if new_parameters[key]:
                emit("required_parameter_added", key, f"required parameter {key} was added")
            else:
                emit("optional_parameter_added", key, f"optional parameter {key} was added")
        elif new_parameters[key] and not old_parameters[key]:
            emit("parameter_became_required", key, f"parameter {key} is now required")

    def scoped(prefix: str) -> Emit:
        return lambda kind, field, message: emit(kind, f"{prefix}:{field}", message)

    old_body = _schemas(base, old_operation.get("requestBody"))
    new_body = _schemas(candidate, new_operation.get("requestBody"))
    for media_type in sorted(set(old_body) & set(new_body)):
        comparer = _SchemaComparer(base, candidate, True, scoped(f"request {media_type}"))
        comparer.compare(old_body[media_type], new_body[media_type], "")

    old_responses = _mapping(old_operation.get("responses"), "responses")
    new_responses = _mapping(new_operation.get("responses"), "responses")
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        old_response = old_responses.get(status, old_responses.get(_as_int(status)))
        new_response = new_responses.get(status, new_responses.get(_as_int(status)))
        target = f"response {status}"
        if new_response is None:
            emit("response_status_removed", target, f"response status {status} was removed")
            continue
        if old_response is None:
            emit("response_status_added", target, f"response status {status} was added")
            continue
        old_content = _schemas(base, old_response)
        new_content = _schemas(candidate, new_response)
        for media_type in sorted(set(old_content) & set(new_content)):
            comparer = _SchemaComparer(base, candidate, False, scoped(f"{target} {media_type}"))
            comparer.compare(old_content[media_type], new_content[media_type], "")


def _as_int(status: str) -> int | None:
    """Status codes parsed from YAML may be integer keys."""
    return int(status) if status.isdigit() else None


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.target,
        change.kind,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A report whose ``changes`` are sorted by path, method, target and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed or a ``$ref``
            is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    old_paths = _mapping(base.get("paths"), "base paths")
    new_paths = _mapping(candidate.get("paths"), "candidate paths")
    changes: list[ChangeRecord] = []

    def record(kind: str, path: str, method: str | None, target: str, message: str) -> None:
        changes.append(ChangeRecord(kind, CHANGE_SEVERITY[kind], path, method, target, message))

    def operation_recorder(path: str, method: str) -> Emit:
        route = f"{method.upper()} {path}"
        return lambda kind, target, message: record(
            kind, path, method, target, f"{route}: {message}"
        )

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            record("path_removed", path, None, "", f"path {path} was removed")
            continue
        if path not in old_paths:
            record("path_added", path, None, "", f"path {path} was added")
            continue
        old_item = _mapping(old_paths[path], f"base path {path}")
        new_item = _mapping(new_paths[path], f"candidate path {path}")
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                record("method_removed", path, method, "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                record("method_added", path, method, "", f"operation {route} was added")
            elif method in old_item:
                _compare_operation(
                    base, candidate, old_item, new_item, method,
                    operation_recorder(path, method),
                )

    return OpenApiDiffReport(tuple(sorted(changes, key=_sort_key)))
