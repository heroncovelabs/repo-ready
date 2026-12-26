"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the documents:
paths, HTTP methods, parameters, request body schemas and responses.  Every
difference it finds becomes one :class:`ApiChange` whose ``severity`` is
:data:`BREAKING` or :data:`NON_BREAKING`.

Breaking changes:

* a path or an operation (HTTP method) was removed;
* a parameter became required (new required parameter or optional one that
  is now required; path parameters are always required);
* a request schema gained a required field or an existing field became
  required;
* an enum lost values, or a schema without an enum gained one;
* a schema's ``type`` changed;
* a response status code, a media type, or a response property was removed.

Non-breaking changes are the additive counterparts: added paths, operations,
optional parameters, optional request fields, response properties, status
codes, media types and enum values, plus removed request fields and
parameters, which servers simply stop reading.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; a pair of
schemas already being compared higher up the tree is not compared again, so
recursive schemas terminate.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names the parameter, body or response field the
    change applies to, for example ``"request application/json address.zip"``,
    and is empty for path and operation changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _sort_key(change: ApiChange) -> tuple:
    method_order = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_order, change.location, change.kind, change.message)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._base = base
        self._candidate = candidate
        self._path = ""
        self._method: str | None = None
        self.changes: list[ApiChange] = []

    def _add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(
            ApiChange(severity, kind, self._path, self._method, location, message)
        )

    @staticmethod
    def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
        """Follow local ``$ref`` pointers; return the target and the last ref."""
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
        return _mapping(node, ref or "schema"), ref

    def diff(self) -> None:
        old_paths = _mapping(self._base.get("paths"), "base paths")
        new_paths = _mapping(self._candidate.get("paths"), "candidate paths")
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self._path, self._method = path, None
            if path not in new_paths:
                self._add(BREAKING, "path_removed", "", f"path {path} was removed")
            elif path not in old_paths:
                self._add(NON_BREAKING, "path_added", "", f"path {path} was added")
            else:
                self._path_item(
                    _mapping(old_paths[path], path), _mapping(new_paths[path], path)
                )

    def _path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in old_item and method not in new_item:
                continue
            self._method = method
            route = f"{method.upper()} {self._path}"
            if method not in new_item:
                self._add(BREAKING, "operation_removed", "", f"operation {route} was removed")
            elif method not in old_item:
                self._add(NON_BREAKING, "operation_added", "", f"operation {route} was added")
            else:
                old_op = _mapping(old_item[method], route)
                new_op = _mapping(new_item[method], route)
                self._parameters(
                    self._operation_parameters(self._base, old_item, old_op),
                    self._operation_parameters(self._candidate, new_item, new_op),
                )
                self._request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                self._responses(
                    _mapping(old_op.get("responses"), f"{route} responses"),
                    _mapping(new_op.get("responses"), f"{route} responses"),
                )

    def _operation_parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, by ``(in, name)``."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter, _ = self._resolve(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def _parameters(
        self,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"{key[0]} parameter {key[1]}"
            if key not in new_params:
                self._add(NON_BREAKING, "parameter_removed", location, f"{location} was removed")
                continue
            new_required = key[0] == "path" or new_params[key].get("required") is True
            if key not in old_params:
                if new_required:
                    self._add(
                        BREAKING, "required_parameter_added", location,
                        f"required {location} was added",
                    )
                else:
                    self._add(
                        NON_BREAKING, "optional_parameter_added", location,
                        f"optional {location} was added",
                    )
                continue
            old_required = key[0] == "path" or old_params[key].get("required") is True
            if new_required and not old_required:
                self._add(
                    BREAKING, "required_parameter_added", location,
                    f"{location} became required",
                )
            self._schema(
                old_params[key].get("schema"), new_params[key].get("schema"),
                location, "", "request", frozenset(),
            )

    def _request_body(self, old_body: object, new_body: object) -> None:
        old_body, _ = self._resolve(self._base, old_body)
        new_body, _ = self._resolve(self._candidate, new_body)
        self._content(
            _mapping(old_body.get("content"), "request content"),
            _mapping(new_body.get("content"), "request content"),
            "request", "request",
        )

    def _responses(self, old_responses: Mapping, new_responses: Mapping) -> None:
        old_by_code = {str(code): value for code, value in old_responses.items()}
        new_by_code = {str(code): value for code, value in new_responses.items()}
        for code in sorted(old_by_code.keys() | new_by_code.keys()):
            where = f"response {code}"
            if code not in new_by_code:
                self._add(BREAKING, "response_removed", where, f"{where} was removed")
            elif code not in old_by_code:
                self._add(NON_BREAKING, "response_added", where, f"{where} was added")
            else:
                old_response, _ = self._resolve(self._base, old_by_code[code])
                new_response, _ = self._resolve(self._candidate, new_by_code[code])
                self._content(
                    _mapping(old_response.get("content"), f"{where} content"),
                    _mapping(new_response.get("content"), f"{where} content"),
                    where, "response",
                )

    def _content(
        self, old_content: Mapping, new_content: Mapping, where: str, direction: str
    ) -> None:
        for media in sorted(old_content.keys() | new_content.keys()):
            location = f"{where} {media}"
            if media not in new_content:
                self._add(BREAKING, "media_type_removed", location, f"{location} was removed")
            elif media not in old_content:
                self._add(NON_BREAKING, "media_type_added", location, f"{location} was added")
            else:
                self._schema(
                    _mapping(old_content[media], location).get("schema"),
                    _mapping(new_content[media], location).get("schema"),
                    location, "", direction, frozenset(),
                )

    def _schema(
        self,
        old: object,
        new: object,
        where: str,
        field: str,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = self._resolve(self._base, old)
        new, new_ref = self._resolve(self._candidate, new)
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        location = f"{where} {field}" if field else where

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._add(
                BREAKING, "type_changed", location,
                f"{location} type changed from {old_type!r} to {new_type!r}",
            )
            return

        self._enum(old.get("enum"), new.get("enum"), location)

        old_props = _mapping(old.get("properties"), f"{location} properties")
        new_props = _mapping(new.get("properties"), f"{location} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            child = f"{field}.{name}" if field else name
            child_location = f"{where} {child}"
            if name not in new_props:
                if direction == "response":
                    self._add(
                        BREAKING, "response_property_removed", child_location,
                        f"{child_location} was removed",
                    )
                else:
                    self._add(
                        NON_BREAKING, "request_field_removed", child_location,
                        f"{child_location} was removed",
                    )
            elif name not in old_props:
                if direction == "response":
                    self._add(
                        NON_BREAKING, "response_property_added", child_location,
                        f"{child_location} was added",
                    )
                elif name in new_required:
                    self._add(
                        BREAKING, "required_request_field_added", child_location,
                        f"required {child_location} was added",
                    )
                else:
                    self._add(
                        NON_BREAKING, "optional_request_field_added", child_location,
                        f"optional {child_location} was added",
                    )
            else:
                if direction == "request" and name in new_required - old_required:
                    self._add(
                        BREAKING, "required_request_field_added", child_location,
                        f"{child_location} became required",
                    )
                self._schema(old_props[name], new_props[name], where, child, direction, seen)

        if "items" in old and "items" in new:
            self._schema(old["items"], new["items"], where, f"{field}[]", direction, seen)

    def _enum(self, old_enum: object, new_enum: object, location: str) -> None:
        if new_enum is None:
            return
        if old_enum is None:
            self._add(
                BREAKING, "enum_narrowed", location,
                f"{location} is now restricted to {list(new_enum)!r}",
            )
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self._add(
                BREAKING, "enum_narrowed", location,
                f"{location} no longer allows {removed!r}",
            )
        if added:
            self._add(
                NON_BREAKING, "enum_widened", location, f"{location} now allows {added!r}"
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path,
        method, location, kind and message, and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document or one of the compared sections is not
            an object.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    differ = _Differ(_mapping(base, "base"), _mapping(candidate, "candidate"))
    differ.diff()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
