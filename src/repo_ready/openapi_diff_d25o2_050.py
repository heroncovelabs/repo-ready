"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` document across this subset of the specification:

* ``paths`` and the HTTP methods (operations) under each path;
* operation parameters, path-level ones overridden by the operation's own and
  identified by location (``in``) and name;
* the request body schema (``application/json``, else the first media type
  in sorted order), walked recursively through ``properties`` and ``items``;
* response status codes and each response's schema, walked the same way.

Each change is an :class:`ApiChange` whose ``kind`` is one of
:data:`CHANGE_SEVERITY`, which fixes its severity.  Removing endpoints,
newly requiring parameters or request fields, narrowing an ``enum``,
changing a ``type`` and removing response statuses or properties are
breaking; additions that clients may ignore are non-breaking.

Local ``$ref`` pointers are resolved; recursive schemas are walked once.
Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITY",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Severity of every kind of change this module reports.
CHANGE_SEVERITY = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "parameter_became_required": BREAKING,
    "required_request_field_added": BREAKING,
    "optional_request_field_added": NON_BREAKING,
    "request_field_became_required": BREAKING,
    "request_field_removed": NON_BREAKING,
    "response_removed": BREAKING,
    "response_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "type_changed": BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names what changed inside the operation, for example
    ``"parameter query:limit"``, ``"request user.email"`` or
    ``"response 200 items[].id"``; it is ``None`` for path and operation
    changes.
    """

    path: str
    method: str | None
    location: str | None
    kind: str
    message: str

    @property
    def severity(self) -> str:
        return CHANGE_SEVERITY[self.kind]

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "severity": self.severity}


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, sorted, and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; non-objects become ``{}``."""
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


def _parameters(document: Mapping, declared: object) -> dict[tuple[str, str], bool]:
    """Map each parameter's ``(location, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for entry in declared if isinstance(declared, list) else []:
        parameter = _resolve(document, entry)
        name, location = parameter.get("name"), parameter.get("in")
        if isinstance(name, str) and isinstance(location, str):
            result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _body_schema(document: Mapping, holder: object) -> Mapping:
    """Return the schema of a request body or response object."""
    content = _resolve(document, holder).get("content")
    if not isinstance(content, Mapping) or not content:
        return {}
    media_type = "application/json" if "application/json" in content else min(content)
    return _resolve(document, _resolve(document, content[media_type]).get("schema"))


class _Differ:
    """Collects the changes of one diff; ``base`` and ``candidate`` are documents."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str | None, location: str | None, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, message))

    def paths(self) -> None:
        old_paths = self.base.get("paths") or {}
        new_paths = self.candidate.get("paths") or {}
        for path in sorted(set(old_paths) | set(new_paths)):
            if path not in new_paths:
                self.add(path, None, None, "path_removed", f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, None, None, "path_added", f"path {path} was added")
            else:
                self.operations(path, _resolve(self.base, old_paths[path]),
                                _resolve(self.candidate, new_paths[path]))

    def operations(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, None, "operation_removed", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, None, "operation_added", f"operation {route} was added")
            elif method in old_item:
                old_op = _resolve(self.base, old_item[method])
                new_op = _resolve(self.candidate, new_item[method])
                self.parameters(path, method, old_item, old_op, new_item, new_op)
                self.schema(path, method, "request", "",
                            _body_schema(self.base, old_op.get("requestBody")),
                            _body_schema(self.candidate, new_op.get("requestBody")), frozenset())
                self.responses(path, method, old_op, new_op)

    def parameters(self, path: str, method: str, old_item: Mapping, old_op: Mapping,
                   new_item: Mapping, new_op: Mapping) -> None:
        old = {**_parameters(self.base, old_item.get("parameters")),
               **_parameters(self.base, old_op.get("parameters"))}
        new = {**_parameters(self.candidate, new_item.get("parameters")),
               **_parameters(self.candidate, new_op.get("parameters"))}
        for (location, name), required in sorted(new.items()):
            where = f"parameter {location}:{name}"
            if (location, name) not in old:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                self.add(path, method, where, kind, f"{where} was added")
            elif required and not old[(location, name)]:
                self.add(path, method, where, "parameter_became_required", f"{where} is now required")

    def responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old = {str(status): response for status, response in (old_op.get("responses") or {}).items()}
        new = {str(status): response for status, response in (new_op.get("responses") or {}).items()}
        for status in sorted(set(old) | set(new)):
            where = f"response {status}"
            if status not in new:
                self.add(path, method, where, "response_removed", f"{where} was removed")
            elif status not in old:
                self.add(path, method, where, "response_added", f"{where} was added")
            else:
                self.schema(path, method, where, "",
                            _body_schema(self.base, old[status]),
                            _body_schema(self.candidate, new[status]), frozenset())

    def schema(self, path: str, method: str, scope: str, field: str,
               old: Mapping, new: Mapping, visiting: frozenset) -> None:
        """Diff two resolved schemas; ``scope`` is ``"request"`` or a response."""
        pair = (id(old), id(new))
        if pair in visiting:
            return
        visiting = visiting | {pair}
        where = f"{scope} {field}" if field else scope
        is_request = scope == "request"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, where, "type_changed",
                     f"{where} type changed from {old_type!r} to {new_type!r}")
            return

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if isinstance(old_enum, list) and isinstance(new_enum, list):
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self.add(path, method, where, "enum_narrowed", f"{where} enum no longer allows {removed!r}")
            if added:
                self.add(path, method, where, "enum_widened", f"{where} enum now allows {added!r}")
        elif isinstance(new_enum, list):
            self.add(path, method, where, "enum_narrowed", f"{where} is now restricted to {new_enum!r}")

        old_props = old.get("properties") or {}
        new_props = new.get("properties") or {}
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{field}.{name}" if field else name
            child_where = f"{scope} {child}"
            if name not in new_props:
                kind = "request_field_removed" if is_request else "response_property_removed"
                self.add(path, method, child_where, kind, f"{child_where} was removed")
            elif name not in old_props:
                if not is_request:
                    kind = "response_property_added"
                elif name in new_required:
                    kind = "required_request_field_added"
                else:
                    kind = "optional_request_field_added"
                self.add(path, method, child_where, kind, f"{child_where} was added")
            else:
                if is_request and name in new_required and name not in old_required:
                    self.add(path, method, child_where, "request_field_became_required",
                             f"{child_where} is now required")
                self.schema(path, method, scope, child,
                            _resolve(self.base, old_props[name]),
                            _resolve(self.candidate, new_props[name]), visiting)

        if "items" in old and "items" in new:
            self.schema(path, method, scope, f"{field}[]",
                        _resolve(self.base, old["items"]),
                        _resolve(self.candidate, new["items"]), visiting)


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
