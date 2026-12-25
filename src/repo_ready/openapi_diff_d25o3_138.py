"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document (paths, HTTP methods, parameters, request
body schemas and response schemas per status code) and returns an
:class:`OpenApiDiff` holding one :class:`OpenApiChange` per difference.

Each change is classified from the point of view of an existing client:

* Removed paths, operations, response status codes and media types are
  breaking; added ones are not.
* A new required parameter, or an optional parameter that became required,
  is breaking; a new optional parameter or a removed parameter is not.
* Schemas are compared recursively through ``properties`` and array
  ``items``.  Request schemas (request bodies and parameters) break when a
  required field is added, a field becomes required, an enum is narrowed or
  a type changes.  Response schemas break when a property is removed,
  becomes optional, an enum is widened or a type changes.  Every other
  schema difference, such as an added optional field, is non-breaking.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are walked once per pair of references.  Changes are sorted by path,
method in :data:`HTTP_METHODS` order, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_BREAKING_KINDS = {
    "operation": {
        "path_removed",
        "operation_removed",
        "parameter_added_required",
        "parameter_became_required",
        "response_removed",
    },
    "request": {
        "media_type_removed",
        "field_added_required",
        "field_became_required",
        "enum_narrowed",
        "type_changed",
    },
    "response": {
        "media_type_removed",
        "field_removed",
        "field_became_optional",
        "enum_widened",
        "type_changed",
    },
}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` points inside the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for path
    and operation changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple[str, int, str, str]:
        return (self.path, _METHOD_ORDER.get(self.method, -1), self.location, self.kind)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers; unresolvable references yield ``{}``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target: object = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                return {}
            target = target[part]
        node = target
    return _mapping(node)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def emit(
        self, path: str, method: str | None, location: str, direction: str, kind: str, message: str
    ) -> None:
        breaking = kind in _BREAKING_KINDS[direction]
        self.changes.append(OpenApiChange(path, method, location, kind, breaking, message))

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.emit(path, None, "", "operation", "path_removed", f"path {path} was removed")
            elif path not in base_paths:
                self.emit(path, None, "", "operation", "path_added", f"path {path} was added")
            else:
                self.diff_path_item(
                    path,
                    _resolve(self.base, base_paths[path]),
                    _resolve(self.candidate, candidate_paths[path]),
                )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.emit(path, method, "", "operation", "operation_removed", f"{label} was removed")
            elif method in candidate_item and method not in base_item:
                self.emit(path, method, "", "operation", "operation_added", f"{label} was added")
            elif method in base_item:
                base_op = _mapping(base_item[method])
                candidate_op = _mapping(candidate_item[method])
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.diff_request_body(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            parameter = _resolve(document, raw)
            if isinstance(parameter.get("name"), str) and isinstance(parameter.get("in"), str):
                merged[(parameter["in"], parameter["name"])] = parameter
        return merged

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_params) | set(candidate_params)):
            location = f"parameters.{key[0]}.{key[1]}"
            name = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_params:
                self.emit(path, method, location, "operation", "parameter_removed", f"{name} was removed")
                continue
            required = _is_required(candidate_params[key])
            if key not in base_params:
                kind = "parameter_added_required" if required else "parameter_added_optional"
                self.emit(path, method, location, "operation", kind, f"{name} was added")
                continue
            if required and not _is_required(base_params[key]):
                self.emit(
                    path, method, location, "operation", "parameter_became_required", f"{name} became required"
                )
            self.diff_schema(
                path,
                method,
                location,
                "request",
                base_params[key].get("schema"),
                candidate_params[key].get("schema"),
                frozenset(),
            )

    def diff_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        self.diff_content(
            path,
            method,
            "requestBody",
            "request",
            _resolve(self.base, base_op.get("requestBody")),
            _resolve(self.candidate, candidate_op.get("requestBody")),
        )

    def diff_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = {str(code): value for code, value in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(code): value for code, value in _mapping(candidate_op.get("responses")).items()
        }
        for code in sorted(set(base_responses) | set(candidate_responses)):
            location = f"responses.{code}"
            if code not in candidate_responses:
                self.emit(path, method, location, "operation", "response_removed", f"response {code} was removed")
            elif code not in base_responses:
                self.emit(path, method, location, "operation", "response_added", f"response {code} was added")
            else:
                self.diff_content(
                    path,
                    method,
                    location,
                    "response",
                    _resolve(self.base, base_responses[code]),
                    _resolve(self.candidate, candidate_responses[code]),
                )

    def diff_content(
        self, path: str, method: str, prefix: str, direction: str, base: Mapping, candidate: Mapping
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) | set(candidate_content)):
            location = f"{prefix}.{media_type}"
            if media_type not in candidate_content:
                self.emit(path, method, location, direction, "media_type_removed", f"{location} was removed")
            elif media_type not in base_content:
                self.emit(path, method, location, direction, "media_type_added", f"{location} was added")
            else:
                self.diff_schema(
                    path,
                    method,
                    location,
                    direction,
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_raw: object,
        candidate_raw: object,
        visiting: frozenset[tuple[object, object]],
    ) -> None:
        refs = (_mapping(base_raw).get("$ref"), _mapping(candidate_raw).get("$ref"))
        if refs[0] is not None and refs[1] is not None:
            if refs in visiting:
                return
            visiting = visiting | {refs}
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)

        if base.get("type") != candidate.get("type"):
            self.emit(
                path,
                method,
                location,
                direction,
                "type_changed",
                f"{location} type changed from {base.get('type')!r} to {candidate.get('type')!r}",
            )
            return
        self.diff_enum(path, method, location, direction, base.get("enum"), candidate.get("enum"))

        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or [])
        candidate_required = set(candidate.get("required") or [])
        for name in sorted(set(base_props) | set(candidate_props)):
            field = f"{location}.{name}"
            if name not in candidate_props:
                self.emit(path, method, field, direction, "field_removed", f"{field} was removed")
            elif name not in base_props:
                required = name in candidate_required
                kind = "field_added_required" if required else "field_added_optional"
                label = "required" if required else "optional"
                self.emit(path, method, field, direction, kind, f"{label} {field} was added")
            else:
                if name in candidate_required and name not in base_required:
                    self.emit(path, method, field, direction, "field_became_required", f"{field} became required")
                elif name in base_required and name not in candidate_required:
                    self.emit(path, method, field, direction, "field_became_optional", f"{field} became optional")
                self.diff_schema(
                    path, method, field, direction, base_props[name], candidate_props[name], visiting
                )

        if "items" in base and "items" in candidate:
            self.diff_schema(
                path, method, f"{location}[]", direction, base["items"], candidate["items"], visiting
            )

    def diff_enum(
        self, path: str, method: str, location: str, direction: str, base: object, candidate: object
    ) -> None:
        if base == candidate:
            return
        if candidate is None:
            self.emit(path, method, location, direction, "enum_widened", f"{location} enum was removed")
            return
        if base is None:
            self.emit(path, method, location, direction, "enum_narrowed", f"{location} enum was introduced")
            return
        removed = [value for value in base if value not in candidate]
        added = [value for value in candidate if value not in base]
        if removed:
            self.emit(
                path, method, location, direction, "enum_narrowed", f"{location} enum lost values {removed!r}"
            )
        if added:
            self.emit(
                path, method, location, direction, "enum_widened", f"{location} enum gained values {added!r}"
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted, classified changes."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=OpenApiChange.sort_key)))
