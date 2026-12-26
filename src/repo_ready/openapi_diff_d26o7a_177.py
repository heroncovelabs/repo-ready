"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the
specification -- paths, HTTP methods, parameters, request bodies and
responses -- and returns an :class:`OpenApiDiff` holding one
:class:`ChangeRecord` per difference plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

Breaking changes (``breaking=True``):

``endpoint_removed`` / ``operation_removed``
    A path, or an HTTP method of a kept path, no longer exists.
``required_parameter_added``
    A parameter is required now and was not before (new or made required).
``request_body_made_required``
    The request body is required now and was not before (new or made required).
``required_request_field_added``
    A request schema property is required now and was not before.
``enum_narrowed``
    An ``enum`` lost values, or a previously unconstrained schema gained one.
``type_changed``
    A schema's ``type`` differs.
``media_type_removed``
    A request or response media type of a kept operation was removed.
``response_status_removed``
    A response status code of a kept operation was removed.
``response_property_removed``
    A response schema property was removed.

Non-breaking changes (``breaking=False``): ``endpoint_added``,
``operation_added``, ``optional_parameter_added``, ``parameter_made_optional``,
``parameter_removed``, ``request_body_added``, ``request_body_removed``,
``optional_request_field_added``, ``request_property_removed``,
``enum_widened``, ``media_type_added``, ``response_status_added`` and
``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved and
recursive schemas are visited once.  Parameters are the path-level
``parameters`` overridden by the operation's own, keyed by ``in`` and
``name``; path parameters are always required.

Each record's ``location`` is a dotted pointer inside the operation, e.g.
``parameters.query.limit``, ``requestBody.application/json.address.zip`` or
``responses.200.application/json[].id``.  Records are sorted by path,
method, location and kind, so the result depends only on the documents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` is empty for path- and operation-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes between two documents, sorted, and the gate verdict."""

    changes: tuple[ChangeRecord, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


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


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def record(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.record(path, "", "", "endpoint_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.record(path, "", "", "endpoint_added", False, f"path {path} was added")
            else:
                self.diff_path_item(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.record(path, method, "", "operation_removed", True, f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.record(path, method, "", "operation_added", False, f"{route} was added")
            elif old_op is not None:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
        """Map ``(in, name)`` to the effective parameter of ``operation``."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(self, path: str, method: str, old: dict, new: dict) -> None:
        for key in sorted(old.keys() | new.keys()):
            location_in, name = key
            location = f"parameters.{location_in}.{name}"
            label = f"{location_in} parameter {name!r} of {method.upper()} {path}"
            old_param, new_param = old.get(key), new.get(key)
            if new_param is None:
                self.record(path, method, location, "parameter_removed", False, f"{label} was removed")
                continue
            old_required = old_param is not None and _is_required(old_param)
            new_required = _is_required(new_param)
            if new_required and not old_required:
                detail = "was added as required" if old_param is None else "became required"
                self.record(path, method, location, "required_parameter_added", True, f"{label} {detail}")
            elif old_param is None:
                self.record(
                    path, method, location, "optional_parameter_added", False, f"{label} was added"
                )
            elif old_required and not new_required:
                self.record(
                    path, method, location, "parameter_made_optional", False, f"{label} became optional"
                )
            if old_param is not None:
                self.diff_schema(
                    path, method, location, old_param.get("schema"), new_param.get("schema"),
                    request=True,
                )

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = old_op.get("requestBody")
        new_body = new_op.get("requestBody")
        route = f"{method.upper()} {path}"
        if old_body is None and new_body is None:
            return
        if new_body is None:
            self.record(
                path, method, "requestBody", "request_body_removed", False,
                f"request body of {route} was removed",
            )
            return
        new_body = _mapping(_resolve(self.candidate, new_body))
        new_required = new_body.get("required") is True
        if old_body is None:
            if new_required:
                self.record(
                    path, method, "requestBody", "request_body_made_required", True,
                    f"{route} now requires a request body",
                )
            else:
                self.record(
                    path, method, "requestBody", "request_body_added", False,
                    f"{route} accepts an optional request body",
                )
            return
        old_body = _mapping(_resolve(self.base, old_body))
        if new_required and old_body.get("required") is not True:
            self.record(
                path, method, "requestBody", "request_body_made_required", True,
                f"request body of {route} became required",
            )
        self.diff_content(
            path, method, "requestBody", old_body.get("content"), new_body.get("content"),
            request=True,
        )

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(code): value for code, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_op.get("responses")).items()}
        route = f"{method.upper()} {path}"
        for code in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses.{code}"
            if code not in new_responses:
                self.record(
                    path, method, location, "response_status_removed", True,
                    f"response {code} of {route} was removed",
                )
            elif code not in old_responses:
                self.record(
                    path, method, location, "response_status_added", False,
                    f"response {code} of {route} was added",
                )
            else:
                old_response = _mapping(_resolve(self.base, old_responses[code]))
                new_response = _mapping(_resolve(self.candidate, new_responses[code]))
                self.diff_content(
                    path, method, location, old_response.get("content"),
                    new_response.get("content"), request=False,
                )

    def diff_content(
        self, path: str, method: str, prefix: str, old: object, new: object, *, request: bool
    ) -> None:
        old_content, new_content = _mapping(old), _mapping(new)
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = f"{prefix}.{media_type}"
            if media_type not in new_content:
                self.record(
                    path, method, location, "media_type_removed", True,
                    f"media type {media_type} of {prefix} was removed",
                )
            elif media_type not in old_content:
                self.record(
                    path, method, location, "media_type_added", False,
                    f"media type {media_type} of {prefix} was added",
                )
            else:
                self.diff_schema(
                    path, method, location,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    request=request,
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        *,
        request: bool,
        seen: frozenset = frozenset(),
    ) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        if old.get("type") != new.get("type"):
            self.record(
                path, method, location, "type_changed", True,
                f"type of {location} changed from {old.get('type')!r} to {new.get('type')!r}",
            )
            return
        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{location}.{name}"
            if name not in new_props:
                kind = "request_property_removed" if request else "response_property_removed"
                self.record(path, method, child, kind, not request, f"property {child} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.record(
                        path, method, child, "required_request_field_added", True,
                        f"required request field {child} was added",
                    )
                else:
                    kind = "optional_request_field_added" if request else "response_property_added"
                    self.record(path, method, child, kind, False, f"property {child} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.record(
                        path, method, child, "required_request_field_added", True,
                        f"request field {child} became required",
                    )
                self.diff_schema(
                    path, method, child, old_props[name], new_props[name],
                    request=request, seen=seen,
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{location}[]", old["items"], new["items"],
                request=request, seen=seen,
            )

    def diff_enum(self, path: str, method: str, location: str, old: object, new: object) -> None:
        if not isinstance(new, list):
            return
        if not isinstance(old, list):
            self.record(
                path, method, location, "enum_narrowed", True,
                f"{location} is now restricted to {new!r}",
            )
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.record(
                path, method, location, "enum_narrowed", True,
                f"enum of {location} lost {removed!r}",
            )
        if added:
            self.record(
                path, method, location, "enum_widened", False,
                f"enum of {location} gained {added!r}",
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return {name for name in required if isinstance(name, str)} if isinstance(required, list) else set()


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with its proposed successor ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The sorted change records and whether any of them is breaking.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    changes = tuple(sorted(differ.changes))
    return OpenApiDiff(changes, any(change.breaking for change in changes))
