"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a base document with a
candidate across the subset of OpenAPI that decides client compatibility:

``paths`` and HTTP methods
    Removing a path or a method is breaking; adding one is not.  The
    operations of a removed or added path are not reported separately.
Parameters
    Identified by ``in`` and ``name``; path-level parameters are merged into
    each operation and path parameters are always required.  A new required
    parameter, or an optional one becoming required, is breaking; a new
    optional parameter is not; removing a parameter is breaking.
``requestBody``
    The body becoming required is breaking.  Each media type's schema is
    compared as a request schema (see below).
``responses``
    Removing a status code is breaking; adding one is not.  Each media type's
    schema is compared as a response schema.

Schemas are compared recursively through ``properties`` and array ``items``:

* changing ``type`` or removing a property is breaking;
* in a request, a new required property or an optional property becoming
  required is breaking, while a new optional property is not;
* in a response, a new property is not breaking;
* removing ``enum`` values (narrowing) is breaking in a request and adding
  them (widening) is breaking in a response, since clients may not handle
  the new values; the opposite direction is not breaking.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
including recursive schemas.  Changes are sorted by path, method, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial

__all__ = ["HTTP_METHODS", "Change", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path change.
    ``location`` points inside the operation, such as
    ``parameters.query.limit`` or ``responses.200.application/json.items[].id``,
    and is ``""`` for a path or method change.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Whether the candidate should fail a compatibility gate."""
        return any(change.breaking for change in self.changes)


_Emit = Callable[[str, str, bool, str], None]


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


def _enum_change(old: object, new: object) -> tuple[bool, bool]:
    """Return whether the allowed values were narrowed and whether widened."""
    narrowed = isinstance(new, list) and (
        not isinstance(old, list) or any(value not in new for value in old)
    )
    widened = isinstance(old, list) and (
        not isinstance(new, list) or any(value not in old for value in new)
    )
    return narrowed, widened


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def _add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, breaking, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self._add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self._add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self._compare_path(
                    path,
                    _resolve(self.base, old_paths[path]),
                    _resolve(self.candidate, new_paths[path]),
                )

    def _compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self._add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self._add(path, method, "", "operation_added", False, f"{route} was added")
            elif method in old_item:
                emit = partial(self._add, path, method)
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self._compare_parameters(
                    emit,
                    self._parameters(self.base, old_item, old_operation),
                    self._parameters(self.candidate, new_item, new_operation),
                )
                self._compare_request_body(
                    emit,
                    _resolve(self.base, old_operation.get("requestBody")),
                    _resolve(self.candidate, new_operation.get("requestBody")),
                )
                self._compare_responses(
                    emit,
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    @staticmethod
    def _parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        declared = [*(item.get("parameters") or []), *(operation.get("parameters") or [])]
        parameters: dict[tuple[str, str], Mapping] = {}
        for entry in declared:
            parameter = _resolve(document, entry)
            parameters[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return parameters

    def _compare_parameters(
        self,
        emit: _Emit,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        def required(key: tuple[str, str], parameters: dict[tuple[str, str], Mapping]) -> bool:
            return key in parameters and (
                key[0] == "path" or parameters[key].get("required") is True
            )

        for key in sorted(old_parameters.keys() | new_parameters.keys()):
            location, name = key
            where = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new_parameters:
                emit(where, "parameter_removed", True, f"{label} was removed")
            elif key not in old_parameters:
                if required(key, new_parameters):
                    emit(where, "required_parameter_added", True, f"required {label} was added")
                else:
                    emit(where, "optional_parameter_added", False, f"optional {label} was added")
            else:
                if required(key, new_parameters) and not required(key, old_parameters):
                    emit(where, "parameter_became_required", True, f"{label} became required")
                self._compare_schemas(
                    emit,
                    where,
                    old_parameters[key].get("schema"),
                    new_parameters[key].get("schema"),
                    request=True,
                    active=frozenset(),
                )

    def _compare_request_body(self, emit: _Emit, old_body: Mapping, new_body: Mapping) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            emit("requestBody", "request_body_became_required", True, "request body became required")
        self._compare_content(emit, "requestBody", old_body, new_body, request=True)

    def _compare_responses(self, emit: _Emit, old_responses: Mapping, new_responses: Mapping) -> None:
        old_by_status = {str(status): response for status, response in old_responses.items()}
        new_by_status = {str(status): response for status, response in new_responses.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            where = f"responses.{status}"
            if status not in new_by_status:
                emit(where, "response_removed", True, f"response {status} was removed")
            elif status not in old_by_status:
                emit(where, "response_added", False, f"response {status} was added")
            else:
                self._compare_content(
                    emit,
                    where,
                    _resolve(self.base, old_by_status[status]),
                    _resolve(self.candidate, new_by_status[status]),
                    request=False,
                )

    def _compare_content(
        self, emit: _Emit, location: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() | new_content.keys()):
            where = f"{location}.{media_type}"
            if media_type not in new_content:
                emit(where, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in old_content:
                emit(where, "media_type_added", False, f"media type {media_type} was added")
            else:
                self._compare_schemas(
                    emit,
                    where,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    request=request,
                    active=frozenset(),
                )

    def _compare_schemas(
        self,
        emit: _Emit,
        location: str,
        old_node: object,
        new_node: object,
        *,
        request: bool,
        active: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        # A pair already being compared higher up is a recursive schema.
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}

        if old.get("type") != new.get("type"):
            emit(
                location, "type_changed", True,
                f"type changed from {old.get('type')!r} to {new.get('type')!r}",
            )
            return

        narrowed, widened = _enum_change(old.get("enum"), new.get("enum"))
        if narrowed:
            emit(location, "enum_narrowed", request, "enum allowed values were narrowed")
        if widened:
            emit(location, "enum_widened", not request, "enum allowed values were widened")

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(old_properties.keys() | new_properties.keys()):
            where = f"{location}.{name}"
            if name not in new_properties:
                emit(where, "property_removed", True, f"property {name!r} was removed")
            elif name not in old_properties:
                if request and name in new_required:
                    emit(
                        where, "required_property_added", True,
                        f"required property {name!r} was added",
                    )
                else:
                    emit(where, "property_added", False, f"property {name!r} was added")
            else:
                if request and name in new_required and name not in old_required:
                    emit(
                        where, "property_became_required", True,
                        f"property {name!r} became required",
                    )
                self._compare_schemas(
                    emit, where, old_properties[name], new_properties[name],
                    request=request, active=active,
                )

        if "items" in old or "items" in new:
            self._compare_schemas(
                emit, f"{location}[]", old.get("items"), new.get("items"),
                request=request, active=active,
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as parsed JSON or YAML.
        candidate: The proposed document.

    Returns:
        Every change, sorted by path, method, location and kind, with
        :attr:`OpenApiDiff.has_breaking_changes` as the gate verdict.

    Raises:
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return OpenApiDiff(tuple(sorted(comparator.changes)))
