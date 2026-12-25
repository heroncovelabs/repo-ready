"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request bodies and response status
codes with their schemas -- and returns a :class:`DiffResult` holding sorted
:class:`Change` records plus a ``has_breaking_changes`` gate verdict.

Breaking changes:

* a path or an operation was removed;
* a parameter became required (new required, or optional made required);
* a request body became required, or a request field became required;
* a schema ``type`` changed, or an ``enum`` lost values;
* a response status code or a response property was removed;
* a response ``enum`` gained values (clients may not handle them).

Non-breaking changes: added paths, operations, optional parameters, optional
request fields, response status codes and response properties, removed
parameters and request fields, and request enums that gained values.

Schemas are compared recursively through ``properties`` and ``items``, for
media types declared by both documents.  Local ``$ref`` pointers are
resolved; a recursive schema is compared only once per pair of references.
Field locations use a JSONPath-like form such as ``$.address.zip`` or
``$.tags[]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` names the
    affected element inside the operation (``""`` for path and operation
    changes), for example ``parameter query:limit``,
    ``request application/json $.name`` or ``response 200``.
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
class DiffResult:
    """The sorted changes and whether any of them is breaking."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Return the object ``node`` points to and the last ``$ref`` followed."""
    ref = None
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
    return node, ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, kind: str, path: str, method: str | None, location: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(kind, path, method, location, breaking, message))

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add("path_removed", path, None, "", True, f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add("path_added", path, None, "", False, f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            old_item = _mapping(old_paths[path], f"base path {path}")
            new_item = _mapping(new_paths[path], f"candidate path {path}")
            self.diff_path(path, old_item, new_item)

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            in_old, in_new = method in old_item, method in new_item
            if in_old and not in_new:
                self.add("operation_removed", path, method, "", True, f"{route} was removed")
            elif in_new and not in_old:
                self.add("operation_added", path, method, "", False, f"{route} was added")
            elif in_old:
                old_op = _mapping(old_item[method], f"base {route}")
                new_op = _mapping(new_item[method], f"candidate {route}")
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request(path, method, old_op.get("requestBody"), new_op.get("requestBody"))
                self.diff_responses(path, method, old_op.get("responses"), new_op.get("responses"))

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
        """Map ``in:name`` of each effective parameter to whether it is required."""
        result: dict[str, bool] = {}
        for entry in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            parameter = _mapping(_resolve(document, entry)[0], "parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            result[f"{location}:{name}"] = location == "path" or parameter.get("required") is True
        return result

    def diff_parameters(
        self, path: str, method: str, old: dict[str, bool], new: dict[str, bool]
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter {key}"
            if key not in new:
                self.add("parameter_removed", path, method, location, False,
                         f"{route} no longer accepts parameter {key}")
            elif key not in old:
                kind = "required_parameter_added" if new[key] else "optional_parameter_added"
                self.add(kind, path, method, location, new[key],
                         f"{route} added {'required' if new[key] else 'optional'} parameter {key}")
            elif new[key] and not old[key]:
                self.add("parameter_became_required", path, method, location, True,
                         f"{route} now requires parameter {key}")

    def diff_request(self, path: str, method: str, old_body: object, new_body: object) -> None:
        route = f"{method.upper()} {path}"
        old = _mapping(_resolve(self.base, old_body)[0], "base requestBody")
        new = _mapping(_resolve(self.candidate, new_body)[0], "candidate requestBody")
        if new.get("required") is True and old.get("required") is not True:
            self.add("request_body_became_required", path, method, "request", True,
                     f"{route} now requires a request body")
        self.diff_content(path, method, "request", old.get("content"), new.get("content"))

    def diff_responses(self, path: str, method: str, old_responses: object,
                       new_responses: object) -> None:
        route = f"{method.upper()} {path}"
        old = {str(code): value for code, value in _mapping(old_responses, "responses").items()}
        new = {str(code): value for code, value in _mapping(new_responses, "responses").items()}
        for code in sorted(old.keys() | new.keys()):
            location = f"response {code}"
            if code not in new:
                self.add("response_removed", path, method, location, True,
                         f"{route} no longer returns status {code}")
            elif code not in old:
                self.add("response_added", path, method, location, False,
                         f"{route} added status {code}")
            else:
                old_response = _mapping(_resolve(self.base, old[code])[0], location)
                new_response = _mapping(_resolve(self.candidate, new[code])[0], location)
                self.diff_content(path, method, location,
                                  old_response.get("content"), new_response.get("content"))

    def diff_content(self, path: str, method: str, prefix: str, old_content: object,
                     new_content: object) -> None:
        old = _mapping(old_content, f"{prefix} content")
        new = _mapping(new_content, f"{prefix} content")
        for media_type in sorted(old.keys() & new.keys()):
            self.diff_schema(
                path, method, f"{prefix} {media_type}", "$",
                _mapping(old[media_type], media_type).get("schema"),
                _mapping(new[media_type], media_type).get("schema"),
                frozenset(),
            )

    def diff_schema(self, path: str, method: str, prefix: str, pointer: str, old_node: object,
                    new_node: object, visited: frozenset) -> None:
        old, old_ref = _resolve(self.base, old_node)
        new, new_ref = _resolve(self.candidate, new_node)
        if old_ref or new_ref:
            if (old_ref, new_ref) in visited:
                return
            visited = visited | {(old_ref, new_ref)}
        old = _mapping(old, f"base schema at {pointer}")
        new = _mapping(new, f"candidate schema at {pointer}")
        is_request = prefix.startswith("request ")
        location = f"{prefix} {pointer}"
        route = f"{method.upper()} {path}"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add("type_changed", path, method, location, True,
                     f"{route} {location} changed type {old['type']!r} -> {new['type']!r}")
            return

        if "enum" in old and "enum" in new:
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.add("enum_narrowed", path, method, location, True,
                         f"{route} {location} enum dropped {removed!r}")
            if added:
                self.add("enum_widened", path, method, location, not is_request,
                         f"{route} {location} enum added {added!r}")

        old_props = _mapping(old.get("properties"), f"properties at {pointer}")
        new_props = _mapping(new.get("properties"), f"properties at {pointer}")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{pointer}.{name}"
            field = f"{prefix} {child}"
            if name not in new_props:
                kind = "request_field_removed" if is_request else "response_property_removed"
                self.add(kind, path, method, field, not is_request, f"{route} {field} was removed")
            elif name not in old_props:
                if not is_request:
                    self.add("response_property_added", path, method, field, False,
                             f"{route} {field} was added")
                elif name in new_required:
                    self.add("required_request_field_added", path, method, field, True,
                             f"{route} {field} was added as required")
                else:
                    self.add("optional_request_field_added", path, method, field, False,
                             f"{route} {field} was added as optional")
            else:
                if is_request and name in new_required and name not in old_required:
                    self.add("request_field_became_required", path, method, field, True,
                             f"{route} {field} is now required")
                self.diff_schema(path, method, prefix, child,
                                 old_props[name], new_props[name], visited)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, prefix, f"{pointer}[]",
                             old["items"], new["items"], visited)


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with its proposed successor ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose changes are sorted by path, method (in
        :data:`HTTP_METHODS` order), location, kind and message, so the
        result depends only on the documents' contents.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section of a document is malformed or a ``$ref``
            is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return DiffResult(changes, any(change.breaking for change in changes))
