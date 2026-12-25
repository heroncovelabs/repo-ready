"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of OpenAPI
3.x -- ``paths``, their HTTP operations, operation ``parameters``,
``requestBody`` schemas and ``responses`` -- and returns a
:class:`DiffReport` of :class:`Change` records plus the
``has_breaking_changes`` gate verdict.

A change is breaking when a client written against ``base`` can fail
against ``candidate``:

* a path, operation, parameter or response status code is removed;
* a parameter or request field becomes required;
* a request field or a response field is removed;
* a request enum loses values, or a response enum gains values;
* a schema ``type`` changes.

Additions -- paths, operations, optional parameters, optional request
fields, response fields and status codes -- are non-breaking, as are
widened request enums and narrowed response enums.  :data:`CHANGE_KINDS`
maps every kind to its severity.

Schemas are compared recursively through ``properties`` and array
``items``.  Local ``$ref`` pointers are resolved; a recursive schema is
compared once per pair of references.  Bodies are compared per media type
declared in both documents.  Changes are sorted by path, method in
:data:`HTTP_METHODS` order, location and kind, so the result depends only
on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Severity of every change kind.
CHANGE_KINDS: dict[str, str] = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "parameter_removed": BREAKING,
    "parameter_required": BREAKING,
    "parameter_added": NON_BREAKING,
    "request_field_removed": BREAKING,
    "request_field_required": BREAKING,
    "request_field_added": NON_BREAKING,
    "request_enum_narrowed": BREAKING,
    "request_enum_widened": NON_BREAKING,
    "request_type_changed": BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_field_removed": BREAKING,
    "response_field_added": NON_BREAKING,
    "response_enum_narrowed": NON_BREAKING,
    "response_enum_widened": BREAKING,
    "response_type_changed": BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` points inside the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for path
    and operation changes.
    """

    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def severity(self) -> str:
        return CHANGE_KINDS[self.kind]

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple:
        method = -1 if self.method is None else _METHOD_ORDER[self.method]
        return (self.path, method, self.location, self.kind)

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "severity": self.severity}


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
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
    return node


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _format_values(values: list) -> str:
    return ", ".join(repr(value) for value in values)


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(Change(kind, path, method, location, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add("path_removed", path, None, "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", path, None, "", f"path {path} was added")
            else:
                self._compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def _parameters(self, document: Mapping, declared: object) -> dict[tuple[str, str], Mapping]:
        """Map each parameter's ``(location, name)`` to its resolved object."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in declared if isinstance(declared, list) else ():
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = parameter
        return result

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        old_shared = self._parameters(self.base, old_item.get("parameters"))
        new_shared = self._parameters(self.candidate, new_item.get("parameters"))
        for method in HTTP_METHODS:
            old_operation, new_operation = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_operation is None and new_operation is None:
                continue
            if new_operation is None:
                self.add("operation_removed", path, method, "", f"operation {route} was removed")
            elif old_operation is None:
                self.add("operation_added", path, method, "", f"operation {route} was added")
            else:
                old_operation, new_operation = _mapping(old_operation), _mapping(new_operation)
                old_parameters = {
                    **old_shared,
                    **self._parameters(self.base, old_operation.get("parameters")),
                }
                new_parameters = {
                    **new_shared,
                    **self._parameters(self.candidate, new_operation.get("parameters")),
                }
                self._compare_parameters(path, method, old_parameters, new_parameters)
                self._compare_request(path, method, old_operation, new_operation)
                self._compare_responses(path, method, old_operation, new_operation)

    def _compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new:
                self.add("parameter_removed", path, method, where, f"{route}: {label} was removed")
            elif key not in old:
                if _is_required(new[key]):
                    message = f"{route}: required {label} was added"
                    self.add("parameter_required", path, method, where, message)
                else:
                    message = f"{route}: optional {label} was added"
                    self.add("parameter_added", path, method, where, message)
            else:
                if _is_required(new[key]) and not _is_required(old[key]):
                    message = f"{route}: {label} became required"
                    self.add("parameter_required", path, method, where, message)
                self._compare_schema(
                    "request", path, method, where, old[key].get("schema"), new[key].get("schema")
                )

    def _content(self, document: Mapping, node: object) -> Mapping:
        """Map each media type of a request body or response to its schema."""
        content = _mapping(_mapping(_resolve(document, node)).get("content"))
        return {media: _mapping(entry).get("schema") for media, entry in content.items()}

    def _compare_bodies(
        self, side: str, path: str, method: str, where: str, old: object, new: object
    ) -> None:
        old_content = self._content(self.base, old)
        new_content = self._content(self.candidate, new)
        for media in sorted(old_content.keys() & new_content.keys()):
            self._compare_schema(
                side, path, method, f"{where}.{media}", old_content[media], new_content[media]
            )

    def _compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        self._compare_bodies(
            "request", path, method, "requestBody",
            old_operation.get("requestBody"), new_operation.get("requestBody"),
        )

    def _compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old = _mapping(_resolve(self.base, old_operation.get("responses")))
        new = _mapping(_resolve(self.candidate, new_operation.get("responses")))
        old_by_status = {str(status): response for status, response in old.items()}
        new_by_status = {str(status): response for status, response in new.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            where = f"responses.{status}"
            if status not in new_by_status:
                message = f"{route}: response {status} was removed"
                self.add("response_status_removed", path, method, where, message)
            elif status not in old_by_status:
                message = f"{route}: response {status} was added"
                self.add("response_status_added", path, method, where, message)
            else:
                self._compare_bodies(
                    "response", path, method, where,
                    old_by_status[status], new_by_status[status],
                )

    def _compare_schema(
        self,
        side: str,
        path: str,
        method: str,
        where: str,
        old: object,
        new: object,
        seen: frozenset[tuple[str | None, str | None]] = frozenset(),
    ) -> None:
        """Compare two schemas; ``side`` is ``"request"`` or ``"response"``."""
        refs = (_ref(old), _ref(new))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))
        route = f"{method.upper()} {path}"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            message = f"{route}: {where} type changed from {old_type!r} to {new_type!r}"
            self.add(f"{side}_type_changed", path, method, where, message)
            return

        self._compare_enum(side, path, method, where, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            newly_required = name in new_required and name not in old_required
            if name not in new_properties:
                message = f"{route}: {side} field {field} was removed"
                self.add(f"{side}_field_removed", path, method, field, message)
            elif side == "request" and newly_required:
                message = f"{route}: request field {field} is now required"
                self.add("request_field_required", path, method, field, message)
            elif name not in old_properties:
                message = f"{route}: {side} field {field} was added"
                self.add(f"{side}_field_added", path, method, field, message)
            if name in old_properties and name in new_properties:
                self._compare_schema(
                    side, path, method, field, old_properties[name], new_properties[name], seen
                )

        if "items" in old and "items" in new:
            self._compare_schema(
                side, path, method, f"{where}[]", old["items"], new["items"], seen
            )

    def _compare_enum(
        self, side: str, path: str, method: str, where: str, old: object, new: object
    ) -> None:
        if not isinstance(new, list):
            new = None
        if not isinstance(old, list):
            old = None
        route = f"{method.upper()} {path}"
        if old is None and new is None:
            return
        if old is None:
            message = f"{route}: {where} was restricted to enum [{_format_values(new)}]"
            self.add(f"{side}_enum_narrowed", path, method, where, message)
            return
        if new is None:
            message = f"{route}: {where} enum restriction was removed"
            self.add(f"{side}_enum_widened", path, method, where, message)
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            message = f"{route}: {where} enum dropped {_format_values(removed)}"
            self.add(f"{side}_enum_narrowed", path, method, where, message)
        if added:
            message = f"{route}: {where} enum gained {_format_values(added)}"
            self.add(f"{side}_enum_widened", path, method, where, message)


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document, in the same form.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return DiffReport(tuple(sorted(comparator.changes, key=Change.sort_key)))
