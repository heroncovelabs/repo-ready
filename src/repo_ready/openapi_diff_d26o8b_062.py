"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec,
``base`` (what clients rely on today) against ``candidate`` (the proposed
version), and reports one :class:`Change` per difference:

Endpoints
    ``path_removed`` / ``operation_removed`` are breaking;
    ``path_added`` / ``operation_added`` are not.
Parameters
    ``parameter_required`` (a new required parameter, or an optional one that
    became required) is breaking; ``parameter_added`` (new optional) is not.
Request bodies
    ``request_body_required`` (the body became required) is breaking.  In the
    JSON schema of each media type present in both documents,
    ``request_field_required`` (a field newly required) is breaking, while
    ``request_field_added`` (new optional field) and ``request_field_removed``
    are not.
Responses
    ``response_removed`` (a status code dropped) and
    ``response_property_removed`` are breaking; ``response_added`` and
    ``response_property_added`` are not.
Any schema
    ``enum_narrowed`` (allowed values removed) and ``type_changed`` are
    breaking; ``enum_widened`` is not.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers (``#/components/...``) are resolved.  Changes are
sorted by path, method, location and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, such
    as ``query.limit``, ``request.application/json.address.city`` or
    ``response.200.application/json.items[].id``; ``""`` for endpoint changes.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes from base to candidate, sorted, plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(severity, kind, path, method, location, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif old_op is None:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            else:
                old_params = _parameters(self.base, old_item, _mapping(old_op))
                new_params = _parameters(self.candidate, new_item, _mapping(new_op))
                self.compare_parameters(path, method, old_params, new_params)
                self.compare_request(path, method, _mapping(old_op), _mapping(new_op))
                self.compare_responses(path, method, _mapping(old_op), _mapping(new_op))

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (where, name), required in new.items():
            location = f"{where}.{name}"
            if required and not old.get((where, name), False):
                self.add(
                    BREAKING, "parameter_required", path, method, location,
                    f"{route} now requires {where} parameter {name!r}",
                )
            elif (where, name) not in old:
                self.add(
                    NON_BREAKING, "parameter_added", path, method, location,
                    f"{route} accepts new optional {where} parameter {name!r}",
                )

    def compare_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(
                BREAKING, "request_body_required", path, method, "request",
                f"{method.upper()} {path} now requires a request body",
            )
        self.compare_content(
            path, method, "request", "request", old_body.get("content"), new_body.get("content")
        )

    def compare_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        route = f"{method.upper()} {path}"
        for status in sorted(old_responses.keys() - new_responses.keys()):
            self.add(
                BREAKING, "response_removed", path, method, f"response.{status}",
                f"{route} no longer returns status {status}",
            )
        for status in sorted(new_responses.keys() - old_responses.keys()):
            self.add(
                NON_BREAKING, "response_added", path, method, f"response.{status}",
                f"{route} may now return status {status}",
            )
        for status in sorted(old_responses.keys() & new_responses.keys()):
            old_response = _mapping(_resolve(self.base, old_responses[status]))
            new_response = _mapping(_resolve(self.candidate, new_responses[status]))
            self.compare_content(
                path, method, "response", f"response.{status}",
                old_response.get("content"), new_response.get("content"),
            )

    def compare_content(
        self, path: str, method: str, direction: str, prefix: str, old: object, new: object
    ) -> None:
        old_content, new_content = _mapping(old), _mapping(new)
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                path, method, direction, f"{prefix}.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                frozenset(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        direction: str,
        location: str,
        old: object,
        new: object,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        # ``seen`` holds the (base, candidate) $ref pairs on the current branch
        # so recursive schemas terminate.
        key = (_ref(old), _ref(new))
        if key != ("", "") and key in seen:
            return
        seen = seen | {key}
        old_schema = _mapping(_resolve(self.base, old))
        new_schema = _mapping(_resolve(self.candidate, new))

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                BREAKING, "type_changed", path, method, location,
                f"{location} changed type from {old_type!r} to {new_type!r}",
            )
            return

        self.compare_enum(path, method, location, old_schema.get("enum"), new_schema.get("enum"))
        self.compare_properties(path, method, direction, location, old_schema, new_schema, seen)
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                path, method, direction, f"{location}[]",
                old_schema["items"], new_schema["items"], seen,
            )

    def compare_enum(
        self, path: str, method: str, location: str, old: object, new: object
    ) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(
                BREAKING, "enum_narrowed", path, method, location,
                f"{location} no longer allows {_values(removed)}",
            )
        if added:
            self.add(
                NON_BREAKING, "enum_widened", path, method, location,
                f"{location} now also allows {_values(added)}",
            )

    def compare_properties(
        self,
        path: str,
        method: str,
        direction: str,
        location: str,
        old_schema: Mapping,
        new_schema: Mapping,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        old_props = _mapping(old_schema.get("properties"))
        new_props = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())

        for name in sorted(old_props.keys() - new_props.keys()):
            field = f"{location}.{name}"
            if direction == "response":
                self.add(
                    BREAKING, "response_property_removed", path, method, field,
                    f"response property {field} was removed",
                )
            else:
                self.add(
                    NON_BREAKING, "request_field_removed", path, method, field,
                    f"request field {field} was removed",
                )
        for name in sorted(new_props.keys()):
            field = f"{location}.{name}"
            if direction == "request" and name in new_required and name not in old_required:
                self.add(
                    BREAKING, "request_field_required", path, method, field,
                    f"request field {field} is now required",
                )
            elif name not in old_props:
                kind = "request_field_added" if direction == "request" else "response_property_added"
                self.add(
                    NON_BREAKING, kind, path, method, field, f"{direction} field {field} was added"
                )
            if name in old_props:
                self.compare_schema(
                    path, method, direction, field, old_props[name], new_props[name], seen
                )


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return ""


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node``; unresolvable ones yield ``None``."""
    seen: set[str] = set()
    while ref := _ref(node):
        if not ref.startswith("#/") or ref in seen:
            return None
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                return None
            node = node[token]
    return node


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping
) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared if isinstance(declared, list) else ():
            parameter = _mapping(_resolve(document, entry))
            name, where = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(where, str):
                result[(where, name)] = where == "path" or parameter.get("required") is True
    return result


def _values(values: list) -> str:
    return ", ".join(repr(value) for value in values)


def _sort_key(change: Change) -> tuple[str, int, str, str]:
    method_order = HTTP_METHODS.index(change.method) if change.method else -1
    return (change.path, method_order, change.location, change.kind)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=_sort_key)))
