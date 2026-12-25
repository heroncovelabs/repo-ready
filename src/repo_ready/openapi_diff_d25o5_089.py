"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec in a
``base`` and a ``candidate`` document (both mappings, as returned by
:func:`json.loads`) and returns a :class:`DiffResult`:

* **Paths and methods** -- a removed path or operation is breaking, an added
  one is not.
* **Parameters** -- an operation's parameters are the path-level
  ``parameters`` overridden by its own, keyed by ``in`` and ``name``.  A new
  required parameter, an optional parameter that became required and a
  removed parameter are breaking; a new optional parameter is not.  Path
  parameters are always required.
* **Request bodies** -- the schema of each ``requestBody`` media type is
  compared field by field, recursing into ``properties`` and array
  ``items``.  A new required field, a field that became required, a
  changed ``type``, a narrowed ``enum`` and a removed media type are
  breaking; a new optional field, a removed field (servers ignore unknown
  fields) and a widened ``enum`` are not.
* **Responses** -- a removed status code, response media type or response
  property, a changed ``type`` and a narrowed ``enum`` are breaking; added
  status codes, media types and properties are not.

Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per reference cycle.  Change records are sorted
by path, method, location, field and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the part of the operation that changed
    (``parameters.query.limit``, ``requestBody[application/json]``,
    ``responses.200[application/json]``) and ``field`` the dotted schema
    property path inside it, with ``[]`` marking array items.
    """

    path: str
    method: str
    location: str
    field: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(parent: str, child: str) -> str:
    return f"{parent}.{child}" if parent else child


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, location: str, field: str,
        kind: str, breaking: bool, detail: str,
    ) -> None:
        route = f"{method.upper()} {path}" if method else path
        self.changes.append(
            ChangeRecord(path, method, location, field, kind, breaking, f"{route}: {detail}")
        )

    def resolve(self, document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node``; unresolvable refs yield ``{}``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return {}
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
        return _mapping(node)

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() | candidate_paths.keys():
            if path not in candidate_paths:
                self.add(path, "", "", "", "path_removed", True, "path was removed")
            elif path not in base_paths:
                self.add(path, "", "", "", "path_added", False, "path was added")
            else:
                self.compare_path(
                    path, _mapping(base_paths[path]), _mapping(candidate_paths[path])
                )

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.add(path, method, "", "", "operation_removed", True, "operation was removed")
            elif old_operation is None:
                self.add(path, method, "", "", "operation_added", False, "operation was added")
            else:
                old_parameters = self.parameters(self.base, old_item, _mapping(old_operation))
                new_parameters = self.parameters(
                    self.candidate, new_item, _mapping(new_operation)
                )
                self.compare_parameters(path, method, old_parameters, new_parameters)
                self.compare_request(path, method, _mapping(old_operation), _mapping(new_operation))
                self.compare_responses(
                    path, method, _mapping(old_operation), _mapping(new_operation)
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self.resolve(document, entry)
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    def compare_parameters(
        self, path: str, method: str,
        old: dict[tuple[str, str], bool], new: dict[tuple[str, str], bool],
    ) -> None:
        for key in old.keys() | new.keys():
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(path, method, location, "", "parameter_removed", True,
                         f"{label} was removed")
            elif key not in old:
                if new[key]:
                    self.add(path, method, location, "", "required_parameter_added", True,
                             f"required {label} was added")
                else:
                    self.add(path, method, location, "", "optional_parameter_added", False,
                             f"optional {label} was added")
            elif new[key] and not old[key]:
                self.add(path, method, location, "", "parameter_became_required", True,
                         f"{label} became required")

    def compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = self.resolve(self.base, old_operation.get("requestBody"))
        new_body = self.resolve(self.candidate, new_operation.get("requestBody"))
        self.compare_content(path, method, "requestBody", old_body, new_body, request=True)

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_responses = _mapping(old_operation.get("responses"))
        new_responses = _mapping(new_operation.get("responses"))
        for status in old_responses.keys() | new_responses.keys():
            location = f"responses.{status}"
            if status not in new_responses:
                self.add(path, method, location, "", "response_removed", True,
                         f"response {status} was removed")
            elif status not in old_responses:
                self.add(path, method, location, "", "response_added", False,
                         f"response {status} was added")
            else:
                old_response = self.resolve(self.base, old_responses[status])
                new_response = self.resolve(self.candidate, new_responses[status])
                self.compare_content(
                    path, method, location, old_response, new_response, request=False
                )

    def compare_content(
        self, path: str, method: str, prefix: str,
        old_body: Mapping, new_body: Mapping, request: bool,
    ) -> None:
        old_content = _mapping(old_body.get("content"))
        new_content = _mapping(new_body.get("content"))
        for media in old_content.keys() | new_content.keys():
            location = f"{prefix}[{media}]"
            if media not in new_content:
                self.add(path, method, location, "", "media_type_removed", True,
                         f"{prefix} media type {media} was removed")
            elif media not in old_content:
                self.add(path, method, location, "", "media_type_added", False,
                         f"{prefix} media type {media} was added")
            else:
                self.compare_schema(
                    path, method, location, "",
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    request, frozenset(),
                )

    def compare_schema(
        self, path: str, method: str, location: str, field: str,
        old_node: object, new_node: object, request: bool,
        visiting: frozenset[tuple[int, int]],
    ) -> None:
        old = self.resolve(self.base, old_node)
        new = self.resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in visiting:
            return
        visiting = visiting | {pair}
        side = "request" if request else "response"
        name = repr(field) if field else "schema"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, field, "type_changed", True,
                     f"{side} {name} type changed from {old_type!r} to {new_type!r}")

        self.compare_enum(path, method, location, field, old, new, f"{side} {name}")

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for prop in old_properties.keys() | new_properties.keys():
            child = _join(field, prop)
            if prop not in new_properties:
                self.add(path, method, location, child, "property_removed", not request,
                         f"{side} property {child!r} was removed")
            elif prop not in old_properties:
                if request and prop in new_required:
                    self.add(path, method, location, child, "required_property_added", True,
                             f"required request property {child!r} was added")
                else:
                    self.add(path, method, location, child, "property_added", False,
                             f"{side} property {child!r} was added")
            else:
                if request and prop in new_required and prop not in old_required:
                    self.add(path, method, location, child, "property_became_required", True,
                             f"request property {child!r} became required")
                self.compare_schema(
                    path, method, location, child,
                    old_properties[prop], new_properties[prop], request, visiting,
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, location, f"{field}[]",
                old["items"], new["items"], request, visiting,
            )

    def compare_enum(
        self, path: str, method: str, location: str, field: str,
        old: Mapping, new: Mapping, label: str,
    ) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        if old_enum is None:
            self.add(path, method, location, field, "enum_narrowed", True,
                     f"{label} is now restricted to {sorted(map(repr, new_enum))}")
            return
        if new_enum is None:
            self.add(path, method, location, field, "enum_widened", False,
                     f"{label} is no longer restricted to an enum")
            return
        removed = sorted(repr(value) for value in old_enum if value not in new_enum)
        added = sorted(repr(value) for value in new_enum if value not in old_enum)
        if removed:
            self.add(path, method, location, field, "enum_narrowed", True,
                     f"{label} enum values removed: {', '.join(removed)}")
        if added:
            self.add(path, method, location, field, "enum_widened", False,
                     f"{label} enum values added: {', '.join(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI 3.x document ``base`` with ``candidate``.

    Args:
        base: The currently published document.
        candidate: The proposed document.

    Returns:
        The sorted change records and ``has_breaking_changes``, which is
        ``True`` when any record is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    changes = tuple(sorted(comparator.changes))
    return DiffResult(changes, any(change.breaking for change in changes))
