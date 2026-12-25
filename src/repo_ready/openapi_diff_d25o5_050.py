"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks a subset of an OpenAPI
3.x document -- paths, HTTP methods, parameters, JSON request bodies and
response status codes with their schemas -- and returns an
:class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` verdict suitable for a CI gate.

Breaking changes (``breaking=True``):

``path_removed`` / ``operation_removed``
    An endpoint the base declares and the candidate does not.  The
    operations of a removed path are not reported separately.
``required_parameter_added`` / ``parameter_made_required``
    A parameter the candidate requires that the base did not.
``request_field_required_added`` / ``request_field_made_required``
    A request schema property the candidate requires that the base did not.
``response_field_removed``
    A response schema property the base declares and the candidate does not.
``response_status_removed``
    A response status code the base declares and the candidate does not.
``enum_narrowed``
    An enum that lost values, or a schema that gained an enum.
``type_changed``
    A schema whose ``type`` differs.

Non-breaking changes (``breaking=False``): ``path_added``,
``operation_added``, ``optional_parameter_added``, ``parameter_removed``,
``request_field_added`` (optional), ``request_field_removed``,
``response_field_added``, ``response_status_added`` and ``enum_widened``.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers are resolved and recursive schemas are
visited once.  Request and response schemas are compared per media type
present in both documents.  Changes are sorted by path, method, pointer and
kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "parameter_made_required",
        "request_field_required_added",
        "request_field_made_required",
        "response_field_removed",
        "response_status_removed",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``pointer`` locates the change inside the operation, for example
    ``parameter:query:limit`` or ``response:200:application/json.items[].id``;
    it is empty for endpoint-level changes.
    """

    kind: str
    path: str
    method: str
    pointer: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes and whether any of them is breaking."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


Emit = Callable[[str, str, str], None]


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> tuple[object, tuple[str, ...]]:
    """Follow local ``$ref`` pointers; return the target and the refs followed."""
    refs: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in refs:
            raise ValueError(f"circular $ref {ref!r}")
        refs.append(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, tuple(refs)


def _content(document: Mapping, node: object) -> Mapping:
    """Return the ``content`` map of a request body or response ``node``."""
    return _mapping(_mapping(_resolve(document, node)[0]).get("content"))


def _responses(operation: Mapping) -> dict[str, object]:
    """Map each status code of ``operation``, as a string, to its response."""
    return {str(code): value for code, value in _mapping(operation.get("responses")).items()}


def _format_values(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(self, path: str, method: str, pointer: str, kind: str, message: str) -> None:
        self.changes.append(
            ApiChange(kind, path, method, pointer, kind in BREAKING_KINDS, message)
        )

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.emit(path, "", "", "path_removed", f"path {path} was removed")
            elif path not in old_paths:
                self.emit(path, "", "", "path_added", f"path {path} was added")
            else:
                self._compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.emit(path, method, "", "operation_removed", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.emit(path, method, "", "operation_added", f"operation {route} was added")
            elif method in old_item:
                def emit(pointer: str, kind: str, message: str) -> None:
                    self.emit(path, method, pointer, kind, f"{route}: {message}")

                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self._compare_parameters(
                    self._parameters(self.base, old_item, old_op),
                    self._parameters(self.candidate, new_item, new_op),
                    emit,
                )
                self._compare_request(old_op, new_op, emit)
                self._compare_responses(old_op, new_op, emit)

    @staticmethod
    def _parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or []:
                parameter = _mapping(_resolve(document, entry)[0])
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    required = location == "path" or parameter.get("required") is True
                    result[(location, name)] = required
        return result

    @staticmethod
    def _compare_parameters(
        old: dict[tuple[str, str], bool], new: dict[tuple[str, str], bool], emit: Emit
    ) -> None:
        for location, name in sorted(old.keys() | new.keys()):
            key = (location, name)
            pointer = f"parameter:{location}:{name}"
            label = f"{location} parameter {name!r}"
            if key not in new:
                emit(pointer, "parameter_removed", f"{label} was removed")
            elif key not in old:
                if new[key]:
                    emit(pointer, "required_parameter_added", f"required {label} was added")
                else:
                    emit(pointer, "optional_parameter_added", f"optional {label} was added")
            elif new[key] and not old[key]:
                emit(pointer, "parameter_made_required", f"{label} is now required")

    def _compare_request(self, old_op: Mapping, new_op: Mapping, emit: Emit) -> None:
        old_content = _content(self.base, old_op.get("requestBody"))
        new_content = _content(self.candidate, new_op.get("requestBody"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self._compare_schema(
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                f"request:{media}",
                "request",
                emit,
                frozenset(),
            )

    def _compare_responses(self, old_op: Mapping, new_op: Mapping, emit: Emit) -> None:
        old_responses = _responses(old_op)
        new_responses = _responses(new_op)
        for status in sorted(old_responses.keys() | new_responses.keys()):
            pointer = f"response:{status}"
            if status not in new_responses:
                emit(pointer, "response_status_removed", f"response {status} was removed")
                continue
            if status not in old_responses:
                emit(pointer, "response_status_added", f"response {status} was added")
                continue
            old_content = _content(self.base, old_responses[status])
            new_content = _content(self.candidate, new_responses[status])
            for media in sorted(old_content.keys() & new_content.keys()):
                self._compare_schema(
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    f"{pointer}:{media}",
                    "response",
                    emit,
                    frozenset(),
                )

    def _compare_schema(
        self,
        old_node: object,
        new_node: object,
        pointer: str,
        direction: str,
        emit: Emit,
        seen: frozenset,
    ) -> None:
        old_schema, old_refs = _resolve(self.base, old_node)
        new_schema, new_refs = _resolve(self.candidate, new_node)
        visit = (old_refs, new_refs)
        if old_refs or new_refs:
            if visit in seen:
                return
            seen = seen | {visit}
        if not isinstance(old_schema, Mapping) or not isinstance(new_schema, Mapping):
            return

        old_type, new_type = old_schema.get("type"), new_schema.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            emit(
                pointer,
                "type_changed",
                f"{direction} schema {pointer} type changed from {old_type} to {new_type}",
            )
            return

        self._compare_enum(old_schema.get("enum"), new_schema.get("enum"), pointer, direction, emit)

        old_props = _mapping(old_schema.get("properties"))
        new_props = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or [])
        new_required = set(new_schema.get("required") or [])
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{pointer}.{name}"
            field = f"{direction} field {child}"
            if name not in new_props:
                emit(child, f"{direction}_field_removed", f"{field} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    emit(child, "request_field_required_added", f"required {field} was added")
                else:
                    emit(child, f"{direction}_field_added", f"{field} was added")
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    emit(child, "request_field_made_required", f"{field} is now required")
                self._compare_schema(old_props[name], new_props[name], child, direction, emit, seen)

        if "items" in old_schema and "items" in new_schema:
            self._compare_schema(
                old_schema["items"], new_schema["items"], f"{pointer}[]", direction, emit, seen
            )

    @staticmethod
    def _compare_enum(
        old_enum: object, new_enum: object, pointer: str, direction: str, emit: Emit
    ) -> None:
        label = f"{direction} schema {pointer}"
        if not isinstance(new_enum, list):
            if isinstance(old_enum, list):
                emit(pointer, "enum_widened", f"{label} no longer restricts values to an enum")
            return
        if not isinstance(old_enum, list):
            allowed = _format_values(new_enum)
            emit(pointer, "enum_narrowed", f"{label} now restricts values to {allowed}")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            dropped = _format_values(removed)
            emit(pointer, "enum_narrowed", f"{label} enum no longer allows {dropped}")
        if added:
            emit(pointer, "enum_widened", f"{label} enum now allows {_format_values(added)}")


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.pointer, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The changes sorted by path, method, pointer and kind, and whether
        any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
