"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of the
base and candidate documents (as returned by :func:`json.loads`) and returns
an :class:`OpenApiDiff` whose ``changes`` are :class:`Change` records and whose
``has_breaking_changes`` is the gate verdict.  The subset is:

* ``paths`` and the HTTP methods under each path item;
* parameters (path-level overridden by operation-level, keyed by ``in`` and
  ``name``), their ``required`` flag and their schema;
* ``requestBody`` schemas per media type;
* ``responses`` status codes and their schemas per media type.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers are resolved; self-referencing schemas are compared
once per pair of nodes.  Each change kind has a fixed severity, listed in
:data:`CHANGE_SEVERITY`.  Enums are compared on the request side only (request
fields and parameters), where removing a value rejects existing clients.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location and
kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Severity of every change kind this module reports.
CHANGE_SEVERITY = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "parameter_removed": NON_BREAKING,
    "request_field_required": BREAKING,
    "request_field_added": NON_BREAKING,
    "request_field_removed": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "type_changed": BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level changes.
    ``location`` names the changed element, for example ``parameter[query].limit``,
    ``request[application/json].address.zip`` or ``response[200]``.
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


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes from the base document to the candidate document."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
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
    return _mapping(node)


class _Comparison:
    """Accumulates the changes of one base/candidate comparison."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def report(self, kind: str, path: str, method: str, location: str, detail: str) -> None:
        route = f"{method.upper()} {path}" if method else path
        self.changes.append(
            Change(CHANGE_SEVERITY[kind], kind, path, method, location, f"{route}: {detail}")
        )

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.report("path_removed", path, "", "", "path was removed")
            elif path not in old_paths:
                self.report("path_added", path, "", "", "path was added")
            else:
                self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            if method not in new_item:
                self.report("operation_removed", path, method, "", "operation was removed")
            elif method not in old_item:
                self.report("operation_added", path, method, "", "operation was added")
            else:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.compare_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location_in, name = key
            location = f"parameter[{location_in}].{name}"
            if key not in new_parameters:
                self.report("parameter_removed", path, method, location, f"{location} was removed")
                continue
            new_required = _is_required(new_parameters[key])
            if key not in old_parameters:
                kind = "required_parameter_added" if new_required else "optional_parameter_added"
                self.report(kind, path, method, location, f"{location} was added")
                continue
            if new_required and not _is_required(old_parameters[key]):
                self.report(
                    "required_parameter_added", path, method, location,
                    f"{location} became required",
                )
            self.compare_schema(
                path, method, location, True,
                old_parameters[key].get("schema"), new_parameters[key].get("schema"),
                frozenset(),
            )

    def compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_media = _media_schemas(self.base, old_operation.get("requestBody"))
        new_media = _media_schemas(self.candidate, new_operation.get("requestBody"))
        for media_type in sorted(old_media.keys() | new_media.keys()):
            self.compare_schema(
                path, method, f"request[{media_type}]", True,
                old_media.get(media_type), new_media.get(media_type), frozenset(),
            )

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_responses = {str(k): v for k, v in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(new_operation.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"response[{status}]"
            if status not in new_responses:
                self.report(
                    "response_status_removed", path, method, location,
                    f"response status {status} was removed",
                )
            elif status not in old_responses:
                self.report(
                    "response_status_added", path, method, location,
                    f"response status {status} was added",
                )
            else:
                old_media = _media_schemas(self.base, old_responses[status])
                new_media = _media_schemas(self.candidate, new_responses[status])
                for media_type in sorted(old_media.keys() | new_media.keys()):
                    self.compare_schema(
                        path, method, f"{location}[{media_type}]", False,
                        old_media.get(media_type), new_media.get(media_type), frozenset(),
                    )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        is_request: bool,
        old_node: object,
        new_node: object,
        active: frozenset[tuple[int, int]],
    ) -> None:
        """Compare two schemas; ``is_request`` selects the request-side rules."""
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.report(
                "type_changed", path, method, location,
                f"{location} type changed from {old_type!r} to {new_type!r}",
            )
            return

        if is_request and "enum" in old and "enum" in new:
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.report(
                    "enum_narrowed", path, method, location,
                    f"{location} enum no longer allows {removed!r}",
                )
            if added:
                self.report(
                    "enum_widened", path, method, location,
                    f"{location} enum now allows {added!r}",
                )

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{location}.{name}"
            if name not in new_properties:
                kind = "request_field_removed" if is_request else "response_property_removed"
                self.report(kind, path, method, field, f"{field} was removed")
            elif name not in old_properties:
                if not is_request:
                    kind = "response_property_added"
                elif name in new_required:
                    kind = "request_field_required"
                else:
                    kind = "request_field_added"
                self.report(kind, path, method, field, f"{field} was added")
            else:
                if is_request and name in new_required and name not in old_required:
                    self.report(
                        "request_field_required", path, method, field, f"{field} became required"
                    )
                self.compare_schema(
                    path, method, field, is_request,
                    old_properties[name], new_properties[name], active,
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, f"{location}[]", is_request, old["items"], new["items"], active
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _media_schemas(document: Mapping, container: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_resolve(document, container).get("content"))
    return {str(media): _mapping(entry).get("schema") for media, entry in content.items()}


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.compare()
    return OpenApiDiff(tuple(sorted(comparison.changes, key=_sort_key)))
