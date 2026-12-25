"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` document (both mappings, as returned by :func:`json.loads`)
and reports one :class:`ChangeRecord` per difference in this subset of the
specification:

* endpoints, i.e. ``(path, HTTP method)`` pairs under ``paths``;
* operation parameters, identified by location (``in``) and ``name``, with
  path-level parameters overridden by the operation's own;
* request body schemas, per media type present in both documents;
* response status codes and their schemas, per media type present in both.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved;
a reference cycle stops the recursion instead of looping.

A change is *breaking* when an existing client may stop working:

``endpoint_removed``
    An operation of ``base`` is missing from ``candidate``.
``parameter_required``
    A parameter is required now and was not before (new or made required).
``request_field_required``
    A request schema property is required now and was not before.
``enum_narrowed``
    An enum lost values, or a schema without an enum gained one.
``type_changed``
    A schema's ``type`` differs.
``response_removed``
    A status code of an operation is no longer declared.
``response_field_removed``
    A response schema property is no longer declared.

Everything else that is detected (``endpoint_added``, ``parameter_added``,
``request_field_added``, ``request_field_removed``, ``enum_widened``,
``response_added``, ``response_field_added``) is non-breaking.

Records are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "DiffReport", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method.  ``location`` names the changed
    element inside the operation, for example ``parameter[query:limit]``,
    ``request[application/json].address.zip``, ``response[200]`` or
    ``response[200][application/json].items[].id``; it is empty for
    endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes from ``base`` to ``candidate``."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether any change may break existing clients."""
        return any(change.breaking for change in self.changes)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow a local ``$ref`` from ``node``; return the target and the pointer."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return _EMPTY, ref
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node), ref


def _format_values(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def operations(self, document: Mapping, path: str) -> dict[str, Mapping]:
        item = _mapping(_mapping(document.get("paths")).get(path))
        return {
            method: _mapping(item[method]) for method in HTTP_METHODS if method in item
        }

    def parameters(self, document: Mapping, path: str, method: str) -> dict[str, bool]:
        """Map ``in:name`` of each effective parameter to whether it is required."""
        item = _mapping(_mapping(document.get("paths")).get(path))
        declared = list(item.get("parameters") or [])
        declared += list(_mapping(item.get(method)).get("parameters") or [])
        result: dict[str, bool] = {}
        for entry in declared:
            parameter, _ = _resolve(document, entry)
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                required = location == "path" or parameter.get("required") is True
                result[f"{location}:{name}"] = required
        return result

    def compare(self) -> None:
        base_paths = set(_mapping(self.base.get("paths")))
        candidate_paths = set(_mapping(self.candidate.get("paths")))
        for path in sorted(base_paths | candidate_paths):
            old_operations = self.operations(self.base, path)
            new_operations = self.operations(self.candidate, path)
            for method in sorted(old_operations.keys() | new_operations.keys()):
                route = f"{method.upper()} {path}"
                if method not in new_operations:
                    self.add(path, method, "", "endpoint_removed", True, f"{route} was removed")
                elif method not in old_operations:
                    self.add(path, method, "", "endpoint_added", False, f"{route} was added")
                else:
                    self.compare_parameters(path, method)
                    self.compare_request(path, method, old_operations[method], new_operations[method])
                    self.compare_responses(path, method, old_operations[method], new_operations[method])

    def compare_parameters(self, path: str, method: str) -> None:
        old = self.parameters(self.base, path, method)
        new = self.parameters(self.candidate, path, method)
        for key, required in new.items():
            location = f"parameter[{key}]"
            if required and not old.get(key, False):
                self.add(path, method, location, "parameter_required", True,
                         f"parameter {key} is now required")
            elif key not in old:
                self.add(path, method, location, "parameter_added", False,
                         f"optional parameter {key} was added")

    def content(self, document: Mapping, node: object) -> Mapping:
        resolved, _ = _resolve(document, node)
        return _mapping(resolved.get("content"))

    def compare_request(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        old_content = self.content(self.base, old.get("requestBody"))
        new_content = self.content(self.candidate, new.get("requestBody"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                path, method, f"request[{media}]", "request",
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                frozenset(),
            )

    def compare_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        # Status codes may be parsed as integers; compare them as strings.
        old_responses = {str(status): value for status, value in _mapping(old.get("responses")).items()}
        new_responses = {str(status): value for status, value in _mapping(new.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"response[{status}]"
            old_response = old_responses.get(status)
            new_response = new_responses.get(status)
            if new_response is None:
                self.add(path, method, location, "response_removed", True,
                         f"response {status} is no longer declared")
            elif old_response is None:
                self.add(path, method, location, "response_added", False,
                         f"response {status} was added")
            else:
                old_content = self.content(self.base, old_response)
                new_content = self.content(self.candidate, new_response)
                for media in sorted(old_content.keys() & new_content.keys()):
                    self.compare_schema(
                        path, method, f"{location}[{media}]", "response",
                        _mapping(old_content[media]).get("schema"),
                        _mapping(new_content[media]).get("schema"),
                        frozenset(),
                    )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_node: object,
        new_node: object,
        seen: frozenset,
    ) -> None:
        old, old_ref = _resolve(self.base, old_node)
        new, new_ref = _resolve(self.candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}

        if old.get("type") != new.get("type"):
            self.add(path, method, location, "type_changed", True,
                     f"type changed from {old.get('type')!r} to {new.get('type')!r}")
            return

        self.compare_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{location}.{name}"
            if direction == "request":
                if name in new_required and name not in old_required:
                    self.add(path, method, field, "request_field_required", True,
                             f"request field {name!r} is now required")
                elif name not in old_properties:
                    self.add(path, method, field, "request_field_added", False,
                             f"optional request field {name!r} was added")
                elif name not in new_properties:
                    self.add(path, method, field, "request_field_removed", False,
                             f"request field {name!r} was removed")
            elif name not in new_properties:
                self.add(path, method, field, "response_field_removed", True,
                         f"response field {name!r} was removed")
            elif name not in old_properties:
                self.add(path, method, field, "response_field_added", False,
                         f"response field {name!r} was added")
            if name in old_properties and name in new_properties:
                self.compare_schema(path, method, field, direction,
                                    old_properties[name], new_properties[name], seen)

        if "items" in old and "items" in new:
            self.compare_schema(path, method, f"{location}[]", direction,
                                old["items"], new["items"], seen)

    def compare_enum(
        self, path: str, method: str, location: str, old: object, new: object
    ) -> None:
        if not isinstance(new, list):
            if isinstance(old, list):
                self.add(path, method, location, "enum_widened", False, "enum restriction was removed")
            return
        if not isinstance(old, list):
            self.add(path, method, location, "enum_narrowed", True,
                     f"values are now restricted to {_format_values(new)}")
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(path, method, location, "enum_narrowed", True,
                     f"enum values removed: {_format_values(removed)}")
        if added:
            self.add(path, method, location, "enum_widened", False,
                     f"enum values added: {_format_values(added)}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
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
    return DiffReport(tuple(sorted(comparer.changes)))
