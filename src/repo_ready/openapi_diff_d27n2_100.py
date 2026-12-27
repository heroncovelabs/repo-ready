"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` OpenAPI document (mappings, as returned by :func:`json.loads`)
across this subset of the specification:

* ``paths`` and their HTTP methods;
* operation parameters, identified by location (``in``) and name, with the
  path-level ``parameters`` overridden by the operation's own;
* request body schemas, per media type, including nested ``properties`` and
  array ``items``;
* response status codes, and their schemas per media type.

Breaking changes are removed paths, methods and response status codes; new
required parameters and request fields (or ones that became required);
values removed from a request or parameter ``enum``; and removed response
properties.  Additions that clients may ignore (paths, methods, optional
parameters, optional request fields, response properties, status codes and
enum values) are non-breaking, as are removed request fields.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved; a
recursive schema is compared only once along each branch.  Changes are sorted
by path, method in :data:`HTTP_METHODS` order, location and kind, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element inside the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json.address.city``
    or ``responses.200``; it is empty for path and method changes.
    """

    kind: str
    path: str
    method: str | None
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes from base to candidate, sorted deterministically."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


Emit = Callable[[str, str, bool, str], None]


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(
    document: Mapping, node: object, seen: frozenset[str] = frozenset()
) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers from ``node``; return it and the refs followed."""
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            return {}, seen
        seen = seen | {ref}
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node), seen


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emitter(self, path: str, method: str | None) -> Emit:
        def emit(kind: str, location: str, breaking: bool, message: str) -> None:
            self.changes.append(ChangeRecord(kind, path, method, location, breaking, message))

        return emit

    def compare(self) -> list[ChangeRecord]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            emit = self.emitter(path, None)
            if path not in new_paths:
                emit("path_removed", "", True, f"path {path} was removed")
            elif path not in old_paths:
                emit("path_added", "", False, f"path {path} was added")
            else:
                self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            emit = self.emitter(path, method)
            route = f"{method.upper()} {path}"
            if new_op is None:
                emit("method_removed", "", True, f"operation {route} was removed")
            elif old_op is None:
                emit("method_added", "", False, f"operation {route} was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.compare_parameters(emit, route, old_item, old_op, new_item, new_op)
                self.compare_request(emit, old_op, new_op)
                self.compare_responses(emit, route, old_op, new_op)

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter, _ = _resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def compare_parameters(
        self, emit: Emit, route: str, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(old_params.keys() | new_params.keys()):
            location, name = key
            pointer = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r} of {route}"
            if key not in new_params:
                emit("parameter_removed", pointer, False, f"{label} was removed")
                continue
            new_required = _is_required(new_params[key])
            if key not in old_params:
                if new_required:
                    emit("required_parameter_added", pointer, True, f"required {label} was added")
                else:
                    emit("optional_parameter_added", pointer, False, f"optional {label} was added")
                continue
            if new_required and not _is_required(old_params[key]):
                emit("parameter_became_required", pointer, True, f"{label} became required")
            self.compare_schema(
                emit,
                pointer,
                old_params[key].get("schema"),
                new_params[key].get("schema"),
                request=True,
                seen=(frozenset(), frozenset()),
            )

    def compare_request(self, emit: Emit, old_op: Mapping, new_op: Mapping) -> None:
        old_body, old_seen = _resolve(self.base, old_op.get("requestBody"))
        new_body, new_seen = _resolve(self.candidate, new_op.get("requestBody"))
        self.compare_content(emit, "requestBody", old_body, new_body, request=True, seen=(old_seen, new_seen))

    def compare_responses(self, emit: Emit, route: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        for status in sorted(str(code) for code in old_responses.keys() | new_responses.keys()):
            pointer = f"responses.{status}"
            old_response = old_responses.get(status, old_responses.get(_as_int(status)))
            new_response = new_responses.get(status, new_responses.get(_as_int(status)))
            if new_response is None:
                emit("response_status_removed", pointer, True, f"response {status} of {route} was removed")
            elif old_response is None:
                emit("response_status_added", pointer, False, f"response {status} of {route} was added")
            else:
                old_response, old_seen = _resolve(self.base, old_response)
                new_response, new_seen = _resolve(self.candidate, new_response)
                self.compare_content(
                    emit, pointer, old_response, new_response, request=False, seen=(old_seen, new_seen)
                )

    def compare_content(
        self,
        emit: Emit,
        pointer: str,
        old_holder: Mapping,
        new_holder: Mapping,
        *,
        request: bool,
        seen: tuple[frozenset[str], frozenset[str]],
    ) -> None:
        old_content = _mapping(old_holder.get("content"))
        new_content = _mapping(new_holder.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                emit,
                f"{pointer}.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                request=request,
                seen=seen,
            )

    def compare_schema(
        self,
        emit: Emit,
        pointer: str,
        old_node: object,
        new_node: object,
        *,
        request: bool,
        seen: tuple[frozenset[str], frozenset[str]],
    ) -> None:
        old_schema, old_seen = _resolve(self.base, old_node, seen[0])
        new_schema, new_seen = _resolve(self.candidate, new_node, seen[1])
        if not old_schema or not new_schema:
            return
        seen = (old_seen, new_seen)

        old_enum, new_enum = old_schema.get("enum"), new_schema.get("enum")
        if isinstance(old_enum, list) and isinstance(new_enum, list):
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                emit("enum_narrowed", pointer, request, f"{pointer} no longer allows {_values(removed)}")
            if added:
                emit("enum_widened", pointer, False, f"{pointer} now also allows {_values(added)}")

        old_props = _mapping(old_schema.get("properties"))
        new_props = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        side = "request" if request else "response"
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{pointer}.{name}"
            if name not in new_props:
                emit(f"{side}_field_removed", field, not request, f"{side} field {field} was removed")
            elif request and name in new_required and name not in old_required:
                kind = "required_request_field_added" if name not in old_props else "request_field_became_required"
                emit(kind, field, True, f"request field {field} is now required")
            elif name not in old_props:
                emit(f"{side}_field_added", field, False, f"{side} field {field} was added")
            if name in old_props and name in new_props:
                self.compare_schema(emit, field, old_props[name], new_props[name], request=request, seen=seen)

        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                emit, f"{pointer}[]", old_schema["items"], new_schema["items"], request=request, seen=seen
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _as_int(status: str) -> object:
    return int(status) if status.isdigit() else status


def _values(values: list) -> str:
    return ", ".join(repr(value) for value in values)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiffReport(tuple(_Comparer(base, candidate).compare()))
