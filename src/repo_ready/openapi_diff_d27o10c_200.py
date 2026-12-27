"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the ``base`` and
``candidate`` documents (mappings, as returned by :func:`json.loads`) and
returns an :class:`OpenApiComparison`.  It covers a subset of OpenAPI 3:

* paths, HTTP methods and response status codes;
* parameters (path-level ``parameters`` overridden by operation-level ones,
  matched by ``(in, name)``) and request bodies;
* media types and the schemas under them, including nested ``properties``
  and ``items``.  Local ``$ref`` pointers are resolved; other schema
  keywords such as ``allOf`` are not compared.

Breaking changes (``breaking=True``), from a client's point of view:

``path_removed``, ``operation_removed``, ``status_code_removed``,
``response_media_type_removed``, ``response_property_removed``,
``response_property_became_optional``, ``parameter_became_required``,
``required_parameter_added``, ``request_body_added_required``,
``request_body_became_required``, ``field_became_required``,
``required_field_added``, ``type_changed``, ``enum_added``,
``enum_narrowed``.

Non-breaking changes (``breaking=False``): ``path_added``,
``operation_added``, ``status_code_added``, ``response_media_type_added``,
``request_media_type_added``, ``request_media_type_removed``,
``response_property_added``, ``response_property_became_required``,
``parameter_added``, ``parameter_removed``, ``parameter_became_optional``,
``request_body_added``, ``request_body_removed``,
``request_body_became_optional``, ``field_added``, ``field_removed``,
``field_became_optional``, ``enum_widened``, ``enum_removed``.

A request field or parameter that becomes optional, or a request enum that
gains a value or loses its enum altogether, only widens what a client may
send, so it is not breaking.  An enum narrowed on a response is breaking,
as is an enum added to a field that had none.

:attr:`OpenApiComparison.has_breaking_changes` is the gate verdict.  The
changes are sorted by path, method, location, field, kind and message, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiComparison",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_RANK = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the element changed, such as ``parameter:query:limit``,
    ``requestBody:application/json`` or ``response:200:application/json``;
    it is empty for paths and operations.  ``field`` is the dotted schema
    path inside that element (``items[]`` marks array items), or empty.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiComparison:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass(frozen=True)
class _Scope:
    path: str
    method: str | None
    location: str


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if required is None:
        return set()
    if not isinstance(required, list):
        raise ValueError("schema 'required' must be an array")
    return {name for name in required if isinstance(name, str)}


def _resolve(document: Mapping, node: object, label: str) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` and return the object."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    if not isinstance(node, Mapping):
        raise ValueError(f"{label}: expected an object, got {type(node).__name__}")
    return node


def _ref_name(node: object) -> str | None:
    if isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        return node["$ref"]
    return None


class _Comparison:
    def __init__(self, old: Mapping, new: Mapping) -> None:
        self.old = old
        self.new = new
        self.changes: list[OpenApiChange] = []

    # -- recording -----------------------------------------------------------

    def _add(self, scope: _Scope, kind: str, breaking: bool, field: str, message: str) -> None:
        self.changes.append(
            OpenApiChange(kind, breaking, scope.path, scope.method, scope.location, field, message)
        )

    @staticmethod
    def _where(scope: _Scope, field: str) -> str:
        route = scope.path if scope.method is None else f"{scope.method.upper()} {scope.path}"
        parts = [route]
        if scope.location:
            parts.append(scope.location)
        if field:
            parts.append(field)
        return " ".join(parts)

    def _note(self, scope: _Scope, kind: str, breaking: bool, field: str, text: str) -> None:
        self._add(scope, kind, breaking, field, f"{self._where(scope, field)}: {text}")

    # -- documents -----------------------------------------------------------

    def run(self) -> None:
        old_paths = _mapping(self.old.get("paths"), "base 'paths'")
        new_paths = _mapping(self.new.get("paths"), "candidate 'paths'")
        for path in sorted(old_paths):
            if path not in new_paths:
                self._note(_Scope(path, None, ""), "path_removed", True, "", "path was removed")
        for path in sorted(new_paths):
            if path not in old_paths:
                self._note(_Scope(path, None, ""), "path_added", False, "", "path was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self._compare_item(path, old_paths[path], new_paths[path])

    def _compare_item(self, path: str, old_item: object, new_item: object) -> None:
        old_item = _mapping(old_item, f"base path {path!r}")
        new_item = _mapping(new_item, f"candidate path {path!r}")
        old_ops = {m: _mapping(old_item[m], f"base {m} {path}") for m in HTTP_METHODS if m in old_item}
        new_ops = {m: _mapping(new_item[m], f"candidate {m} {path}") for m in HTTP_METHODS if m in new_item}
        for method in sorted(old_ops, key=_METHOD_RANK.get):
            if method not in new_ops:
                self._note(_Scope(path, method, ""), "operation_removed", True, "", "operation was removed")
        for method in sorted(new_ops, key=_METHOD_RANK.get):
            if method not in old_ops:
                self._note(_Scope(path, method, ""), "operation_added", False, "", "operation was added")
        for method in sorted(set(old_ops) & set(new_ops), key=_METHOD_RANK.get):
            self._compare_operation(
                path, method, old_item, old_ops[method], new_item, new_ops[method]
            )

    def _compare_operation(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        scope = _Scope(path, method, "")
        self._compare_parameters(
            scope,
            self._parameters(self.old, old_item, old_op, f"base {method} {path}"),
            self._parameters(self.new, new_item, new_op, f"candidate {method} {path}"),
        )
        self._compare_request_body(scope, old_op, new_op)
        self._compare_responses(scope, old_op, new_op)

    # -- parameters ----------------------------------------------------------

    def _parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], tuple[Mapping, bool]]:
        """Map ``(in, name)`` to ``(parameter, required)`` after overriding."""
        result: dict[tuple[str, str], tuple[Mapping, bool]] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if source is None:
                continue
            if not isinstance(source, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in source:
                parameter = _resolve(document, entry, label)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (parameter, required)
        return result

    def _compare_parameters(
        self,
        scope: _Scope,
        old: dict[tuple[str, str], tuple[Mapping, bool]],
        new: dict[tuple[str, str], tuple[Mapping, bool]],
    ) -> None:
        for location, name in sorted(old):
            if (location, name) not in new:
                self._note(
                    _Scope(scope.path, scope.method, f"parameter:{location}:{name}"),
                    "parameter_removed", False, "", "parameter was removed",
                )
        for location, name in sorted(new):
            key = (location, name)
            if key in old:
                continue
            parameter_scope = _Scope(scope.path, scope.method, f"parameter:{location}:{name}")
            if new[key][1]:
                self._note(parameter_scope, "required_parameter_added", True, "",
                           "required parameter was added")
            else:
                self._note(parameter_scope, "parameter_added", False, "", "optional parameter was added")
        for location, name in sorted(set(old) & set(new)):
            parameter_scope = _Scope(scope.path, scope.method, f"parameter:{location}:{name}")
            was_required, now_required = old[(location, name)][1], new[(location, name)][1]
            if not was_required and now_required:
                self._note(parameter_scope, "parameter_became_required", True, "",
                           "parameter became required")
            elif was_required and not now_required:
                self._note(parameter_scope, "parameter_became_optional", False, "",
                           "parameter became optional")
            self._compare_schema(
                _mapping(old[(location, name)][0].get("schema"), "parameter schema"),
                _mapping(new[(location, name)][0].get("schema"), "parameter schema"),
                "request", parameter_scope, "", frozenset(),
            )

    # -- request bodies and content ------------------------------------------

    def _compare_request_body(self, scope: _Scope, old_op: Mapping, new_op: Mapping) -> None:
        old_body = self._body(self.old, old_op, f"base {scope.method} {scope.path}")
        new_body = self._body(self.new, new_op, f"candidate {scope.method} {scope.path}")
        body_scope = _Scope(scope.path, scope.method, "requestBody")
        if old_body is None and new_body is None:
            return
        if old_body is None:
            if new_body.get("required") is True:
                self._note(body_scope, "request_body_added_required", True, "",
                           "required request body was added")
            else:
                self._note(body_scope, "request_body_added", False, "", "request body was added")
            return
        if new_body is None:
            self._note(body_scope, "request_body_removed", False, "", "request body was removed")
            return
        was_required, now_required = old_body.get("required") is True, new_body.get("required") is True
        if not was_required and now_required:
            self._note(body_scope, "request_body_became_required", True, "",
                       "request body became required")
        elif was_required and not now_required:
            self._note(body_scope, "request_body_became_optional", False, "",
                       "request body became optional")
        self._compare_content(
            body_scope,
            _mapping(old_body.get("content"), "requestBody content"),
            _mapping(new_body.get("content"), "requestBody content"),
            "request",
        )

    def _body(self, document: Mapping, operation: Mapping, label: str) -> Mapping | None:
        if operation.get("requestBody") is None:
            return None
        return _resolve(document, operation["requestBody"], label)

    def _compare_content(
        self, scope: _Scope, old: Mapping, new: Mapping, side: str
    ) -> None:
        """Compare media types; ``side`` is ``request`` or ``response``."""
        for media in sorted(old):
            if media not in new:
                kind = f"{side}_media_type_removed"
                self._note(_Scope(scope.path, scope.method, f"{scope.location}:{media}"), kind,
                           side == "response", "", f"media type {media} was removed")
        for media in sorted(new):
            if media not in old:
                self._note(_Scope(scope.path, scope.method, f"{scope.location}:{media}"),
                           f"{side}_media_type_added", False, "", f"media type {media} was added")
        for media in sorted(set(old) & set(new)):
            media_scope = _Scope(scope.path, scope.method, f"{scope.location}:{media}")
            self._compare_schema(
                _mapping(_mapping(old[media], "media type").get("schema"), "schema"),
                _mapping(_mapping(new[media], "media type").get("schema"), "schema"),
                side, media_scope, "", frozenset(),
            )

    # -- responses -----------------------------------------------------------

    def _compare_responses(self, scope: _Scope, old_op: Mapping, new_op: Mapping) -> None:
        old = _mapping(old_op.get("responses"), "base responses")
        new = _mapping(new_op.get("responses"), "candidate responses")
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old):
            if status not in new:
                self._note(_Scope(scope.path, scope.method, f"response:{status}"), "status_code_removed",
                           True, "", f"status code {status} was removed")
        for status in sorted(new):
            if status not in old:
                self._note(_Scope(scope.path, scope.method, f"response:{status}"), "status_code_added",
                           False, "", f"status code {status} was added")
        for status in sorted(set(old) & set(new)):
            response_scope = _Scope(scope.path, scope.method, f"response:{status}")
            old_response = _resolve(self.old, old[status], f"base response {status}")
            new_response = _resolve(self.new, new[status], f"candidate response {status}")
            self._compare_content(
                response_scope,
                _mapping(old_response.get("content"), "response content"),
                _mapping(new_response.get("content"), "response content"),
                "response",
            )

    # -- schemas -------------------------------------------------------------

    def _compare_schema(
        self,
        old_node: object,
        new_node: object,
        side: str,
        scope: _Scope,
        field: str,
        seen: frozenset,
    ) -> None:
        """Compare two schemas; ``side`` is ``request`` or ``response``.

        ``seen`` holds the ``$ref`` pairs already being compared, so that a
        recursive schema ends the walk instead of looping.
        """
        pair = (_ref_name(old_node), _ref_name(new_node))
        if pair != (None, None):
            if pair in seen:
                return
            seen = seen | {pair}
        old = _resolve(self.old, old_node, "base schema")
        new = _resolve(self.new, new_node, "candidate schema")

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._note(scope, "type_changed", True, field,
                       f"type changed from {old_type} to {new_type}")
        self._compare_enum(old, new, scope, field)

        old_props = _mapping(old.get("properties"), "schema 'properties'")
        new_props = _mapping(new.get("properties"), "schema 'properties'")
        old_required, new_required = _required_names(old), _required_names(new)
        for name in sorted(old_props):
            if name not in new_props:
                child = _join(field, name)
                if side == "request":
                    self._note(scope, "field_removed", False, child, "field was removed")
                else:
                    self._note(scope, "response_property_removed", True, child,
                               "response property was removed")
        for name in sorted(new_props):
            if name in old_props:
                continue
            child = _join(field, name)
            if side == "request" and name in new_required:
                self._note(scope, "required_field_added", True, child, "required field was added")
            elif side == "request":
                self._note(scope, "field_added", False, child, "optional field was added")
            else:
                self._note(scope, "response_property_added", False, child, "response property was added")
        for name in sorted(set(old_props) & set(new_props)):
            child = _join(field, name)
            was_required, now_required = name in old_required, name in new_required
            if side == "request":
                if not was_required and now_required:
                    self._note(scope, "field_became_required", True, child, "field became required")
                elif was_required and not now_required:
                    self._note(scope, "field_became_optional", False, child, "field became optional")
            else:
                if not was_required and now_required:
                    self._note(scope, "response_property_became_required", False, child,
                               "response property became required")
                elif was_required and not now_required:
                    self._note(scope, "response_property_became_optional", True, child,
                               "response property became optional")
            self._compare_schema(old_props[name], new_props[name], side, scope, child, seen)

        old_items, new_items = old.get("items"), new.get("items")
        if old_items is not None and new_items is not None:
            self._compare_schema(old_items, new_items, side, scope, f"{field}[]", seen)

    def _compare_enum(self, old: Mapping, new: Mapping, scope: _Scope, field: str) -> None:
        old_values, new_values = old.get("enum"), new.get("enum")
        if old_values is None and new_values is None:
            return
        if old_values is None:
            self._note(scope, "enum_added", True, field, "enum was added to a field without one")
            return
        if not isinstance(old_values, list):
            raise ValueError("schema 'enum' must be an array")
        if new_values is None:
            self._note(scope, "enum_removed", False, field, "enum was removed")
            return
        if not isinstance(new_values, list):
            raise ValueError("schema 'enum' must be an array")
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self._note(scope, "enum_narrowed", True, field,
                       f"enum lost values {_render(removed)}")
        if added:
            self._note(scope, "enum_widened", False, field,
                       f"enum gained values {_render(added)}")


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


def _render(values: list) -> str:
    return ", ".join(repr(value) for value in values)


def _load(document: object, label: str) -> Mapping:
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return document


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_RANK[change.method],
        change.location,
        change.field,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiComparison:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping.
        candidate: The new document, as a mapping.

    Returns:
        An :class:`OpenApiComparison` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document is malformed, or a ``$ref`` is
            not local or cannot be resolved.
    """
    comparison = _Comparison(_load(base, "base"), _load(candidate, "candidate"))
    comparison.run()
    return OpenApiComparison(tuple(sorted(comparison.changes, key=_sort_key)))
