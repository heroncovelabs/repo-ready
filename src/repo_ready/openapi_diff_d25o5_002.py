"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of OpenAPI 3.x:
``paths``, their HTTP methods, operation ``parameters``, the JSON-ish
``requestBody`` schemas and the ``responses`` status codes and schemas.  Local
``$ref`` pointers (``#/components/...``) are resolved.  Schemas are compared
recursively through ``properties`` and array ``items``.

Breaking changes (a client written against ``base`` may fail against
``candidate``):

* an endpoint (path) or operation (method) is removed;
* a parameter becomes required, either newly added or previously optional;
* a request body becomes required or loses a media type;
* a request schema field becomes required, either newly added or previously
  optional;
* a response status code, media type or schema property is removed;
* a schema ``type`` changes;
* an enum is narrowed (values removed), or a response enum is widened.

Additive changes such as new endpoints, operations, optional parameters,
optional request fields, response properties and status codes are reported
as non-breaking.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``requestBody.application/json.address.city`` or
    ``responses.200.application/json.items[].id``; it is ``""`` for path
    and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def run(self) -> OpenApiDiff:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))
        self.changes.sort(key=lambda c: (c.path, c.method, c.location, c.kind, c.message))
        return OpenApiDiff(tuple(self.changes))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "operation_added", False, f"{route} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, old_item, old_op),
                    self.parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for entry in [*_list(item.get("parameters")), *_list(operation.get("parameters"))]:
            parameter = _mapping(_resolve(document, entry))
            location, name = str(parameter.get("in", "")), str(parameter.get("name", ""))
            result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self.add(path, method, location, "parameter_removed", False, f"{label} was removed")
            elif key not in old:
                if new[key]:
                    self.add(path, method, location, "required_parameter_added", True,
                             f"required {label} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", False,
                             f"optional {label} was added")
            elif new[key] and not old[key]:
                self.add(path, method, location, "parameter_became_required", True,
                         f"{label} became required")
            elif old[key] and not new[key]:
                self.add(path, method, location, "parameter_became_optional", False,
                         f"{label} became optional")

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(path, method, "requestBody", "request_body_became_required", True,
                     "request body became required")
        self.diff_content(path, method, "requestBody", old_body, new_body, request=True)

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        for status in sorted(map(str, old_responses.keys() | new_responses.keys())):
            location = f"responses.{status}"
            old_response = _lookup(old_responses, status)
            new_response = _lookup(new_responses, status)
            if new_response is None:
                self.add(path, method, location, "response_status_removed", True,
                         f"response status {status} was removed")
            elif old_response is None:
                self.add(path, method, location, "response_status_added", False,
                         f"response status {status} was added")
            else:
                self.diff_content(
                    path, method, location,
                    _mapping(_resolve(self.base, old_response)),
                    _mapping(_resolve(self.candidate, new_response)),
                    request=False,
                )

    def diff_content(
        self, path: str, method: str, prefix: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() | new_content.keys()):
            location = f"{prefix}.{media_type}"
            if media_type not in new_content:
                self.add(path, method, location, "media_type_removed", True,
                         f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(path, method, location, "media_type_added", False,
                         f"media type {media_type} was added")
            else:
                self.diff_schema(
                    path, method, location,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    request=request, seen=frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_node: object,
        new_node: object,
        *,
        request: bool,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        refs = (_ref(old_node), _ref(new_node))
        if refs != ("", "") and refs in seen:
            return  # recursive schema already being compared on this branch
        seen = seen | {refs}
        old = _mapping(_resolve(self.base, old_node))
        new = _mapping(_resolve(self.candidate, new_node))

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(path, method, location, "type_changed", True,
                     f"type changed from {old['type']!r} to {new['type']!r}")

        self.diff_enum(path, method, location, old, new, request=request)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(_list(old.get("required")))
        new_required = set(_list(new.get("required")))
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                if request:
                    self.add(path, method, field, "request_field_removed", False,
                             f"request field {name!r} was removed")
                else:
                    self.add(path, method, field, "response_property_removed", True,
                             f"response property {name!r} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.add(path, method, field, "required_request_field_added", True,
                             f"required request field {name!r} was added")
                elif request:
                    self.add(path, method, field, "optional_request_field_added", False,
                             f"optional request field {name!r} was added")
                else:
                    self.add(path, method, field, "response_property_added", False,
                             f"response property {name!r} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.add(path, method, field, "request_field_became_required", True,
                             f"request field {name!r} became required")
                self.diff_schema(path, method, field, old_props[name], new_props[name],
                                 request=request, seen=seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}[]", old["items"], new["items"],
                             request=request, seen=seen)

    def diff_enum(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        if "enum" not in old or "enum" not in new:
            return
        old_values, new_values = _list(old["enum"]), _list(new["enum"])
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self.add(path, method, location, "enum_narrowed", True,
                     f"enum values removed: {sorted(map(repr, removed))}")
        if added:
            self.add(path, method, location, "enum_widened", not request,
                     f"enum values added: {sorted(map(repr, added))}")


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _list(value: object) -> list:
    return value if isinstance(value, list) else []


def _lookup(responses: Mapping, status: str) -> object:
    """Find a response by status, whether keyed as ``"200"`` or ``200``."""
    for key, value in responses.items():
        if str(key) == status:
            return value
    return None


def _ref(node: object) -> str:
    ref = _mapping(node).get("$ref")
    return ref if isinstance(ref, str) else ""


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while ref := _ref(node):
        if not ref.startswith("#/"):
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


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
