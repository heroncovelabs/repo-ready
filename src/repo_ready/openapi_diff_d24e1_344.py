"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- of a
``base`` and a ``candidate`` document and returns a :class:`DiffReport`.

Breaking changes:

``path_removed`` / ``operation_removed``
    An endpoint of ``base`` is missing from ``candidate``.
``required_parameter_added`` / ``parameter_became_required``
    An operation requires a parameter it did not require before.
``required_request_field_added`` / ``request_field_became_required``
    A request body schema requires a property it did not require before.
``enum_narrowed``
    An ``enum`` in a request or response schema lost values.
``response_removed``
    An operation no longer declares a response status code.
``response_property_removed``
    A response schema no longer declares a property.

Non-breaking changes: ``path_added``, ``operation_added``,
``optional_parameter_added``, ``optional_request_field_added``,
``enum_widened``, ``response_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``
for every media type both documents declare; local ``$ref`` pointers are
resolved.  Changes are sorted by path, method in :data:`HTTP_METHODS` order,
location, kind and message, so the report depends only on the documents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, such
    as ``parameter:query:limit``, ``request:application/json#address.zip``
    or ``response:200:application/json#items[].id``.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes from ``base`` to ``candidate``."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.severity == NON_BREAKING)


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; ``{}`` stands in for absent nodes."""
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
    return node if isinstance(node, Mapping) else {}


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for entry in [*item.get("parameters", []), *operation.get("parameters", [])]:
        parameter = _resolve(document, entry)
        location, name = parameter.get("in", ""), parameter.get("name", "")
        result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _content(document: Mapping, node: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _resolve(document, node).get("content") or {}
    return {media: (entry or {}).get("schema", {}) for media, entry in content.items()}


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def _add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(severity, kind, self.path, self.method, location, message))

    def run(self) -> DiffReport:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, ""
            if path not in new_paths:
                self._add(BREAKING, "path_removed", "", f"path {path} was removed")
            elif path not in old_paths:
                self._add(NON_BREAKING, "path_added", "", f"path {path} was added")
            else:
                self._diff_path_item(old_paths[path], new_paths[path])
        return DiffReport(tuple(sorted(self.changes, key=_sort_key)))

    def _diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            if old_operation is None and new_operation is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if new_operation is None:
                self._add(BREAKING, "operation_removed", "", f"operation {route} was removed")
            elif old_operation is None:
                self._add(NON_BREAKING, "operation_added", "", f"operation {route} was added")
            else:
                self._diff_parameters(
                    _parameters(self.base, old_item, old_operation),
                    _parameters(self.candidate, new_item, new_operation),
                )
                self._diff_request_body(old_operation, new_operation)
                self._diff_responses(old_operation, new_operation)

    def _diff_parameters(
        self, old: dict[tuple[str, str], bool], new: dict[tuple[str, str], bool]
    ) -> None:
        for (location, name), required in sorted(new.items()):
            where = f"parameter:{location}:{name}"
            if (location, name) not in old:
                if required:
                    self._add(BREAKING, "required_parameter_added", where,
                              f"new required {location} parameter {name!r}")
                else:
                    self._add(NON_BREAKING, "optional_parameter_added", where,
                              f"new optional {location} parameter {name!r}")
            elif required and not old[(location, name)]:
                self._add(BREAKING, "parameter_became_required", where,
                          f"{location} parameter {name!r} is now required")

    def _diff_request_body(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_content = _content(self.base, old_operation.get("requestBody"))
        new_content = _content(self.candidate, new_operation.get("requestBody"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self._diff_schema(
                f"request:{media}", "", old_content[media], new_content[media], True, frozenset()
            )

    def _diff_responses(self, old_operation: Mapping, new_operation: Mapping) -> None:
        old_responses = {str(code): r for code, r in (old_operation.get("responses") or {}).items()}
        new_responses = {str(code): r for code, r in (new_operation.get("responses") or {}).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            where = f"response:{status}"
            if status not in new_responses:
                self._add(BREAKING, "response_removed", where, f"response {status} was removed")
            elif status not in old_responses:
                self._add(NON_BREAKING, "response_added", where, f"response {status} was added")
            else:
                old_content = _content(self.base, old_responses[status])
                new_content = _content(self.candidate, new_responses[status])
                for media in sorted(old_content.keys() & new_content.keys()):
                    self._diff_schema(
                        f"{where}:{media}", "", old_content[media], new_content[media],
                        False, frozenset(),
                    )

    def _diff_schema(
        self,
        prefix: str,
        field: str,
        old_node: object,
        new_node: object,
        is_request: bool,
        visiting: frozenset[tuple[int, int]],
    ) -> None:
        """Compare two schemas at ``field``; ``visiting`` stops recursive ``$ref`` loops."""
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in visiting:
            return
        visiting = visiting | {pair}
        where = f"{prefix}#{field}" if field else prefix
        label = repr(field) if field else "schema"

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is not None and new_enum is not None:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self._add(BREAKING, "enum_narrowed", where,
                          f"enum of {label} no longer allows {removed!r}")
            if added:
                self._add(NON_BREAKING, "enum_widened", where,
                          f"enum of {label} now also allows {added!r}")

        old_properties = old.get("properties") or {}
        new_properties = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{field}.{name}" if field else name
            child_where = f"{prefix}#{child}"
            if name in old_properties and name in new_properties:
                if is_request and name in new_required and name not in old_required:
                    self._add(BREAKING, "request_field_became_required", child_where,
                              f"request field {child!r} is now required")
                self._diff_schema(prefix, child, old_properties[name], new_properties[name],
                                  is_request, visiting)
            elif is_request and name in new_properties:
                if name in new_required:
                    self._add(BREAKING, "required_request_field_added", child_where,
                              f"new required request field {child!r}")
                else:
                    self._add(NON_BREAKING, "optional_request_field_added", child_where,
                              f"new optional request field {child!r}")
            elif not is_request and name in old_properties:
                self._add(BREAKING, "response_property_removed", child_where,
                          f"response property {child!r} was removed")
            elif not is_request:
                self._add(NON_BREAKING, "response_property_added", child_where,
                          f"new response property {child!r}")

        if "items" in old and "items" in new:
            self._diff_schema(prefix, f"{field}[]", old["items"], new["items"],
                              is_request, visiting)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    return _Differ(base, candidate).run()
