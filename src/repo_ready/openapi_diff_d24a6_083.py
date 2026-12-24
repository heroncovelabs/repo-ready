"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base and
a candidate document (mappings, as returned by :func:`json.loads`) and reports
one :class:`Change` per difference in this subset of the specification:

* paths and HTTP methods: removed is breaking, added is not;
* parameters, keyed by ``in`` and ``name`` (path-level ones are inherited and
  overridden by the operation's own): a new required parameter or an optional
  one that became required is breaking; a new optional or a removed parameter
  is not;
* request body schemas, per media type: a new required field or an optional
  field that became required is breaking; a new optional or a removed field
  is not;
* responses, per status code: a removed status code, media type or response
  property is breaking; added ones are not;
* schemas, recursively through ``properties`` and array ``items``: a changed
  ``type`` is always breaking.  A narrowed ``enum`` (values removed, or an
  enum introduced) is breaking for request data (parameters and request
  bodies) because clients may still send the removed values; a widened enum
  is breaking for responses because clients may not handle the new values.

Local ``$ref`` pointers (``#/components/...``) are resolved, and recursive
schemas are walked only once per pair of nodes.  The returned changes are
sorted by path, method, location, kind and message, so the result depends only
on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the element inside the operation, such as
    ``parameter[query:limit]``, ``request[application/json].address.zip`` or
    ``response[200][application/json].items[].id``; it is ``""`` for path and
    operation changes.  Field order is the sort order.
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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else _EMPTY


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


def _format_values(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(Change(path, method, location, kind, severity, message))

    def diff(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "operation_added", False, f"{route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.diff_request_body(
                    path,
                    method,
                    _resolve(self.base, old_operation.get("requestBody")),
                    _resolve(self.candidate, new_operation.get("requestBody")),
                )
                self.diff_responses(
                    path,
                    method,
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map the operation's effective parameters by ``(in, name)``."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location_in, name = key
            location = f"parameter[{location_in}:{name}]"
            old, new = old_parameters.get(key), new_parameters.get(key)
            if new is None:
                self.add(
                    path, method, location, "parameter_removed", False,
                    f"{location_in} parameter {name!r} was removed",
                )
                continue
            new_required = location_in == "path" or new.get("required") is True
            if old is None:
                kind = "required_parameter_added" if new_required else "parameter_added"
                label = "required" if new_required else "optional"
                self.add(
                    path, method, location, kind, new_required,
                    f"{label} {location_in} parameter {name!r} was added",
                )
                continue
            old_required = location_in == "path" or old.get("required") is True
            if new_required and not old_required:
                self.add(
                    path, method, location, "parameter_became_required", True,
                    f"{location_in} parameter {name!r} became required",
                )
            self.diff_schema(
                path, method, location, "request", old.get("schema"), new.get("schema"), set()
            )

    def diff_request_body(
        self, path: str, method: str, old_body: Mapping, new_body: Mapping
    ) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(
                path, method, "request", "request_body_became_required", True,
                "request body became required",
            )
        self.diff_content(
            path, method, "request", "request",
            _mapping(old_body.get("content")), _mapping(new_body.get("content")),
        )

    def diff_responses(
        self, path: str, method: str, old_responses: Mapping, new_responses: Mapping
    ) -> None:
        old_by_status = {str(status): value for status, value in old_responses.items()}
        new_by_status = {str(status): value for status, value in new_responses.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            location = f"response[{status}]"
            if status not in new_by_status:
                self.add(
                    path, method, location, "response_removed", True,
                    f"response {status} was removed",
                )
            elif status not in old_by_status:
                self.add(
                    path, method, location, "response_added", False,
                    f"response {status} was added",
                )
            else:
                old = _resolve(self.base, old_by_status[status])
                new = _resolve(self.candidate, new_by_status[status])
                self.diff_content(
                    path, method, location, "response",
                    _mapping(old.get("content")), _mapping(new.get("content")),
                )

    def diff_content(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_content: Mapping,
        new_content: Mapping,
    ) -> None:
        for media_type in sorted(old_content.keys() | new_content.keys()):
            media_location = f"{location}[{media_type}]"
            if media_type not in new_content:
                self.add(
                    path, method, media_location, f"{direction}_media_type_removed", True,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in old_content:
                self.add(
                    path, method, media_location, f"{direction}_media_type_added", False,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.diff_schema(
                    path, method, media_location, direction,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    set(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_node: object,
        new_node: object,
        visited: set[tuple[int, int]],
    ) -> None:
        """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        if (id(old), id(new)) in visited:
            return
        visited = visited | {(id(old), id(new))}
        is_request = direction == "request"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, location, "type_changed", True,
                f"type changed from {old_type!r} to {new_type!r}",
            )

        self.diff_enum(path, method, location, is_request, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{location}.{name}"
            if name not in new_properties:
                self.add(
                    path, method, field, f"{direction}_property_removed", not is_request,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in old_properties:
                required = is_request and name in new_required
                prefix = "required_" if required else ""
                label = "required" if required else "optional"
                self.add(
                    path, method, field, f"{prefix}{direction}_property_added", required,
                    f"{label} {direction} property {name!r} was added",
                )
            else:
                if is_request and name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "request_property_became_required", True,
                        f"request property {name!r} became required",
                    )
                if not is_request and name in old_required and name not in new_required:
                    self.add(
                        path, method, field, "response_property_became_optional", True,
                        f"response property {name!r} is no longer guaranteed",
                    )
                self.diff_schema(
                    path, method, field, direction,
                    old_properties[name], new_properties[name], visited,
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{location}[]", direction, old["items"], new["items"], visited
            )

    def diff_enum(
        self,
        path: str,
        method: str,
        location: str,
        is_request: bool,
        old_enum: object,
        new_enum: object,
    ) -> None:
        old_values = old_enum if isinstance(old_enum, list) else None
        new_values = new_enum if isinstance(new_enum, list) else None
        if old_values is None and new_values is None:
            return
        if old_values is None:
            narrowed = f"enum {_format_values(new_values)} was introduced"
            widened = None
        elif new_values is None:
            narrowed = None
            widened = "enum restriction was removed"
        else:
            removed = [value for value in old_values if value not in new_values]
            added = [value for value in new_values if value not in old_values]
            narrowed = f"enum values {_format_values(removed)} were removed" if removed else None
            widened = f"enum values {_format_values(added)} were added" if added else None
        if narrowed:
            self.add(path, method, location, "enum_narrowed", is_request, narrowed)
        if widened:
            self.add(path, method, location, "enum_widened", not is_request, widened)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The current, published document.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).diff()
