"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request body schemas and response
status codes with their schemas -- and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference.

Breaking changes (``severity == "breaking"``):

``path_removed`` / ``operation_removed``
    An endpoint or one of its HTTP methods no longer exists.
``required_parameter_added`` / ``parameter_became_required``
    An operation requires a parameter it did not require before.
``request_body_became_required``
    An operation requires a request body it did not require before.
``required_field_added`` / ``field_became_required``
    A request schema requires a property it did not require before.
``field_removed`` (response)
    A response schema no longer declares a property clients may read.
``enum_narrowed``
    An ``enum`` lost one or more of its values.
``type_changed``
    A schema's ``type`` changed.
``response_status_removed``
    An operation no longer declares a response status code.

Non-breaking changes (``severity == "non_breaking"``): ``path_added``,
``operation_added``, ``optional_parameter_added``, ``optional_field_added``
(request), ``field_added`` (response), ``field_removed`` (request; clients
may keep sending it), ``enum_widened`` and ``response_status_added``.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved.  Changes are sorted by
path, method in :data:`HTTP_METHODS` order, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``parameters.query.limit``, ``request.address.zip`` or
    ``responses.200.items[].name``; it is ``""`` for endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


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


def _body_schema(holder: Mapping) -> object:
    """Return the schema of a request body or response, preferring JSON content."""
    content = _mapping(holder.get("content"))
    if not content:
        return None
    media_type = "application/json" if "application/json" in content else min(content)
    return _mapping(content[media_type]).get("schema")


def _sort_key(change: ApiChange) -> tuple:
    method_order = _METHOD_ORDER.get(change.method, -1)
    return (change.path, method_order, change.location, change.kind)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            in_old, in_new = method in old_item, method in new_item
            if in_old and not in_new:
                self.add(path, method, "", "operation_removed", BREAKING,
                         f"operation {route} was removed")
            elif in_new and not in_old:
                self.add(path, method, "", "operation_added", NON_BREAKING,
                         f"operation {route} was added")
            elif in_old:
                self.diff_parameters(path, method, old_item, new_item)
                self.diff_request_body(path, method, old_item[method], new_item[method])
                self.diff_responses(path, method, old_item[method], new_item[method])

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict:
        """Map each ``(location, name)`` of an operation to whether it is required."""
        declared = [
            *(item.get("parameters") or []),
            *(_mapping(item[method]).get("parameters") or []),
        ]
        result: dict[tuple[str, str], bool] = {}
        for entry in declared:
            parameter = _mapping(_resolve(document, entry))
            location, name = parameter.get("in"), parameter.get("name")
            result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def diff_parameters(self, path: str, method: str, old_item: Mapping, new_item: Mapping) -> None:
        old = self.parameters(self.base, old_item, method)
        new = self.parameters(self.candidate, new_item, method)
        for (location, name), required in sorted(new.items()):
            where = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if (location, name) not in old:
                if required:
                    self.add(path, method, where, "required_parameter_added", BREAKING,
                             f"new required {label}")
                else:
                    self.add(path, method, where, "optional_parameter_added", NON_BREAKING,
                             f"new optional {label}")
            elif required and not old[(location, name)]:
                self.add(path, method, where, "parameter_became_required", BREAKING,
                         f"{label} became required")

    def diff_request_body(self, path: str, method: str, old_op: object, new_op: object) -> None:
        old_body = _mapping(_resolve(self.base, _mapping(old_op).get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, _mapping(new_op).get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(path, method, _REQUEST, "request_body_became_required", BREAKING,
                     "request body became required")
        self.diff_schema(
            path, method, _REQUEST, _REQUEST,
            _body_schema(old_body), _body_schema(new_body), frozenset(),
        )

    def diff_responses(self, path: str, method: str, old_op: object, new_op: object) -> None:
        # Status codes are compared as strings: YAML loaders may yield int keys.
        old = {str(code): value for code, value in _mapping(_mapping(old_op).get("responses")).items()}
        new = {str(code): value for code, value in _mapping(_mapping(new_op).get("responses")).items()}
        for status in sorted(old.keys() | new.keys()):
            old_response, new_response = old.get(status), new.get(status)
            where = f"responses.{status}"
            if new_response is None:
                self.add(path, method, where, "response_status_removed", BREAKING,
                         f"response status {status} was removed")
            elif old_response is None:
                self.add(path, method, where, "response_status_added", NON_BREAKING,
                         f"response status {status} was added")
            else:
                self.diff_schema(
                    path, method, where, _RESPONSE,
                    _body_schema(_mapping(_resolve(self.base, old_response))),
                    _body_schema(_mapping(_resolve(self.candidate, new_response))),
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_schema: object,
        new_schema: object,
        seen: frozenset,
    ) -> None:
        old = _resolve(self.base, old_schema)
        new = _resolve(self.candidate, new_schema)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, where, "type_changed", BREAKING,
                     f"{where} type changed from {old_type!r} to {new_type!r}")
            return

        if isinstance(old.get("enum"), list) and isinstance(new.get("enum"), list):
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.add(path, method, where, "enum_narrowed", BREAKING,
                         f"{where} enum no longer allows {removed!r}")
            if added:
                self.add(path, method, where, "enum_widened", NON_BREAKING,
                         f"{where} enum now also allows {added!r}")

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(path, method, field, "field_removed", severity,
                         f"{direction} field {field} was removed")
            elif name not in old_props:
                if direction == _RESPONSE:
                    self.add(path, method, field, "field_added", NON_BREAKING,
                             f"response field {field} was added")
                elif name in new_required:
                    self.add(path, method, field, "required_field_added", BREAKING,
                             f"new required request field {field}")
                else:
                    self.add(path, method, field, "optional_field_added", NON_BREAKING,
                             f"new optional request field {field}")
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(path, method, field, "field_became_required", BREAKING,
                             f"request field {field} became required")
                self.diff_schema(path, method, field, direction,
                                 old_props[name], new_props[name], seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{where}[]", direction,
                             old["items"], new["items"], seen)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
