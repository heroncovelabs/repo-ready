"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document -- paths, HTTP methods, parameters, request
body schemas and response status codes with their schemas -- and returns an
:class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` verdict suitable for a CI gate.

Breaking changes (a client written against ``base`` may fail on
``candidate``):

* a removed path, operation, response status code or media type;
* a parameter or request field that is newly required, either added as
  required or turned from optional to required, and a request body that
  became required;
* a removed response property;
* a narrowed enum (allowed values removed) or a changed ``type``.

Non-breaking changes: added paths, operations, status codes, optional
parameters and request fields, added response properties, removed
parameters and request fields, relaxed requirements and widened enums.

Schemas are compared recursively through ``properties`` and array ``items``,
so nested object diffs are reported with a dotted location such as
``request.application/json.address.zip``.  Local ``$ref`` pointers
(``#/components/...``) are resolved; recursion into a self-referencing
schema stops where the same pair of schemas is already being compared.

Records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that break existing clients; every other kind is additive.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_required",
        "request_body_required",
        "media_type_removed",
        "request_field_required",
        "response_removed",
        "response_field_removed",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element within the operation, for example
    ``parameter.query.limit`` or ``response.200.application/json.items[].id``,
    and is empty for path and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes from base to candidate and the resulting gate verdict."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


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


_EMPTY: Mapping = MappingProxyType({})


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(self, path: str, method: str | None, location: str, kind: str, message: str) -> None:
        self.changes.append(
            ApiChange(path, method, location, kind, kind in BREAKING_KINDS, message)
        )

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() - candidate_paths.keys()):
            self.emit(path, None, "", "path_removed", f"path {path} was removed")
        for path in sorted(candidate_paths.keys() - base_paths.keys()):
            self.emit(path, None, "", "path_added", f"path {path} was added")
        for path in sorted(base_paths.keys() & candidate_paths.keys()):
            self.diff_path_item(
                path,
                _mapping(_resolve(self.base, base_paths[path])),
                _mapping(_resolve(self.candidate, candidate_paths[path])),
            )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            route = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.emit(path, method, "", "operation_removed", f"operation {route} was removed")
            elif in_candidate and not in_base:
                self.emit(path, method, "", "operation_added", f"operation {route} was added")
            elif in_base:
                operation = _Operation(self, path, method)
                base_op = _mapping(base_item[method])
                candidate_op = _mapping(candidate_item[method])
                operation.diff_parameters(
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                operation.diff_request_body(
                    _mapping(_resolve(self.base, base_op.get("requestBody"))),
                    _mapping(_resolve(self.candidate, candidate_op.get("requestBody"))),
                )
                operation.diff_responses(
                    _mapping(base_op.get("responses")), _mapping(candidate_op.get("responses"))
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result


class _Operation:
    """Diffs the parameters, request body and responses of one operation."""

    def __init__(self, differ: _Differ, path: str, method: str) -> None:
        self.differ = differ
        self.path = path
        self.method = method
        self.route = f"{method.upper()} {path}"

    def emit(self, location: str, kind: str, message: str) -> None:
        self.differ.emit(self.path, self.method, location, kind, f"{self.route}: {message}")

    def diff_parameters(
        self, base: dict[tuple[str, str], bool], candidate: dict[tuple[str, str], bool]
    ) -> None:
        for key in sorted(base.keys() | candidate.keys()):
            location, name = key
            where = f"parameter.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in candidate:
                self.emit(where, "parameter_removed", f"{label} was removed")
            elif candidate[key] and not base.get(key, False):
                self.emit(where, "parameter_required", f"{label} is now required")
            elif key not in base:
                self.emit(where, "parameter_added", f"optional {label} was added")

    def diff_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if candidate.get("required") is True and base.get("required") is not True:
            self.emit("request", "request_body_required", "request body is now required")
        self.diff_content(
            "request", _mapping(base.get("content")), _mapping(candidate.get("content")), "request"
        )

    def diff_responses(self, base: Mapping, candidate: Mapping) -> None:
        for status in sorted({str(code) for code in base.keys() | candidate.keys()}):
            base_response = base.get(status, base.get(_as_int(status)))
            candidate_response = candidate.get(status, candidate.get(_as_int(status)))
            where = f"response.{status}"
            if candidate_response is None:
                self.emit(where, "response_removed", f"response {status} was removed")
            elif base_response is None:
                self.emit(where, "response_added", f"response {status} was added")
            else:
                base_response = _mapping(_resolve(self.differ.base, base_response))
                candidate_response = _mapping(_resolve(self.differ.candidate, candidate_response))
                self.diff_content(
                    where,
                    _mapping(base_response.get("content")),
                    _mapping(candidate_response.get("content")),
                    "response",
                )

    def diff_content(self, where: str, base: Mapping, candidate: Mapping, direction: str) -> None:
        for media_type in sorted(base.keys() | candidate.keys()):
            location = f"{where}.{media_type}"
            if media_type not in candidate:
                self.emit(location, "media_type_removed", f"media type {media_type} was removed")
            elif media_type in base:
                _SchemaDiff(self, direction).diff(
                    _mapping(base[media_type]).get("schema"),
                    _mapping(candidate[media_type]).get("schema"),
                    location,
                )


class _SchemaDiff:
    """Recursively diffs two schemas used as a request (input) or response (output)."""

    def __init__(self, operation: _Operation, direction: str) -> None:
        self.operation = operation
        self.direction = direction
        self.active: set[tuple[int, int]] = set()

    def diff(self, base: object, candidate: object, where: str) -> None:
        base = _mapping(_resolve(self.operation.differ.base, base))
        candidate = _mapping(_resolve(self.operation.differ.candidate, candidate))
        pair = (id(base), id(candidate))
        if pair in self.active:
            return  # A recursive schema: this pair is already being compared.
        self.active.add(pair)
        try:
            self.diff_resolved(base, candidate, where)
        finally:
            self.active.discard(pair)

    def diff_resolved(self, base: Mapping, candidate: Mapping, where: str) -> None:
        emit = self.operation.emit

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            emit(
                where, "type_changed",
                f"type of {where} changed from {base_type} to {candidate_type}",
            )
            return

        if isinstance(base.get("enum"), list) and isinstance(candidate.get("enum"), list):
            removed = [value for value in base["enum"] if value not in candidate["enum"]]
            added = [value for value in candidate["enum"] if value not in base["enum"]]
            if removed:
                emit(where, "enum_narrowed", f"enum of {where} no longer allows {removed!r}")
            if added:
                emit(where, "enum_widened", f"enum of {where} now also allows {added!r}")

        if "items" in base and "items" in candidate:
            self.diff(base["items"], candidate["items"], f"{where}[]")

        self.diff_properties(base, candidate, where)

    def diff_properties(self, base: Mapping, candidate: Mapping, where: str) -> None:
        emit = self.operation.emit
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            field = f"{where}.{name}"
            if self.direction == "response":
                if name not in candidate_properties:
                    emit(field, "response_field_removed", f"response property {field} was removed")
                elif name not in base_properties:
                    emit(field, "response_field_added", f"response property {field} was added")
            elif name not in candidate_properties:
                emit(field, "request_field_removed", f"request field {field} was removed")
            elif name in candidate_required and name not in base_required:
                emit(field, "request_field_required", f"request field {field} is now required")
            elif name not in base_properties:
                emit(field, "request_field_added", f"optional request field {field} was added")
            if name in base_properties and name in candidate_properties:
                self.diff(base_properties[name], candidate_properties[name], field)


def _as_int(status: str) -> object:
    """Return ``status`` as an int key, since YAML loaders may parse codes as ints."""
    return int(status) if status.isdigit() else status


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method or "", change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
