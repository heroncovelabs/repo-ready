"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec:

* ``paths`` and their HTTP methods: a removed endpoint or method is breaking,
  an added one is not.
* Operation ``parameters`` (path-level merged with operation-level, keyed by
  ``in`` and ``name``): a new required parameter, or an optional one that
  became required, is breaking; a new optional or removed parameter is not.
* ``requestBody`` schemas per media type: a new required field, or an
  existing field that became required, is breaking; a new optional field or
  a removed field is not.
* ``responses`` status codes and their schemas per media type: a removed
  status code or response property is breaking; added ones are not.

Schemas are compared recursively through ``properties`` and array ``items``.
Anywhere in a parameter or schema, a narrowed ``enum`` (values removed) or a
changed ``type`` is breaking, and a widened ``enum`` is not.  Local ``$ref``
pointers are resolved; a reference cycle stops the descent.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, for
    example ``"request application/json user.email"`` or ``"response 200"``,
    and is ``""`` for endpoint and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """All changes from a base document to a candidate, sorted."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _resolve(document: Mapping, node: object, seen: frozenset[str]) -> tuple[object, frozenset[str]]:
    """Follow local ``$ref`` pointers; return the target and the refs followed.

    The target is ``None`` when a pointer in ``seen`` is reached again.
    """
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            return None, seen
        seen = seen | {ref}
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, seen


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, breaking, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add("", "endpoint_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add("", "endpoint_added", False, f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method in old_item and method not in new_item:
                self.add("", "method_removed", True, f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add("", "method_added", False, f"operation {route} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.diff_parameters(
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request(old_op, new_op)
                self.diff_responses(old_op, new_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry, frozenset())[0])
                name, where = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(where, str):
                    result[(where, name)] = parameter
        return result

    def diff_parameters(self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]) -> None:
        def required(parameter: Mapping) -> bool:
            return parameter.get("in") == "path" or parameter.get("required") is True

        for key in sorted(set(old) | set(new)):
            where, name = key
            location = f"parameter {where} {name}"
            if key not in new:
                self.add(location, "parameter_removed", False, f"{where} parameter {name!r} was removed")
            elif key not in old:
                if required(new[key]):
                    self.add(location, "required_parameter_added", True,
                             f"new required {where} parameter {name!r}")
                else:
                    self.add(location, "optional_parameter_added", False,
                             f"new optional {where} parameter {name!r}")
            else:
                if required(new[key]) and not required(old[key]):
                    self.add(location, "parameter_became_required", True,
                             f"{where} parameter {name!r} became required")
                self.diff_schema(old[key].get("schema"), new[key].get("schema"),
                                 location, "request", frozenset(), frozenset())

    def diff_request(self, old_op: Mapping, new_op: Mapping) -> None:
        old_content = _mapping(_mapping(old_op.get("requestBody")).get("content"))
        new_content = _mapping(_mapping(new_op.get("requestBody")).get("content"))
        for media in sorted(set(old_content) & set(new_content)):
            self.diff_schema(_mapping(old_content[media]).get("schema"),
                             _mapping(new_content[media]).get("schema"),
                             f"request {media}", "request", frozenset(), frozenset())

    def diff_responses(self, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        for status in sorted(set(old_responses) | set(new_responses), key=str):
            location = f"response {status}"
            if status not in new_responses:
                self.add(location, "response_status_removed", True, f"response {status} was removed")
            elif status not in old_responses:
                self.add(location, "response_status_added", False, f"response {status} was added")
            else:
                old_content = _mapping(_mapping(old_responses[status]).get("content"))
                new_content = _mapping(_mapping(new_responses[status]).get("content"))
                for media in sorted(set(old_content) & set(new_content)):
                    self.diff_schema(_mapping(old_content[media]).get("schema"),
                                     _mapping(new_content[media]).get("schema"),
                                     f"{location} {media}", "response", frozenset(), frozenset())

    def diff_schema(self, old: object, new: object, location: str, direction: str,
                    old_seen: frozenset[str], new_seen: frozenset[str], field: str = "") -> None:
        """Compare two schemas; ``field`` is the dotted property path below ``location``."""
        old, old_seen = _resolve(self.base, old, old_seen)
        new, new_seen = _resolve(self.candidate, new, new_seen)
        if old is None or new is None:
            return
        old, new = _mapping(old), _mapping(new)
        here = f"{location} {field}" if field else location

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(here, "type_changed", True,
                     f"{here} type changed from {old['type']!r} to {new['type']!r}")
            return

        if "enum" in new:
            old_enum, new_enum = list(old.get("enum") or ()), list(new["enum"])
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if "enum" not in old:
                self.add(here, "enum_narrowed", True, f"{here} is now restricted to {new_enum}")
            elif removed:
                self.add(here, "enum_narrowed", True, f"{here} enum no longer allows {removed}")
            elif added:
                self.add(here, "enum_widened", False, f"{here} enum now allows {added}")
        elif "enum" in old:
            self.add(here, "enum_widened", False, f"{here} is no longer restricted to an enum")

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{field}.{name}" if field else name
            label = f"{location} {child}"
            if name not in new_props:
                if direction == "response":
                    self.add(label, "response_property_removed", True, f"{label} was removed")
                else:
                    self.add(label, "request_field_removed", False, f"{label} was removed")
            elif name not in old_props:
                if direction == "response":
                    self.add(label, "response_property_added", False, f"{label} was added")
                elif name in new_required:
                    self.add(label, "required_request_field_added", True, f"new required field {label}")
                else:
                    self.add(label, "optional_request_field_added", False, f"new optional field {label}")
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    self.add(label, "request_field_became_required", True, f"{label} became required")
                self.diff_schema(old_props[name], new_props[name], location, direction,
                                 old_seen, new_seen, child)

        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], location, direction,
                             old_seen, new_seen, f"{field}[]")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
