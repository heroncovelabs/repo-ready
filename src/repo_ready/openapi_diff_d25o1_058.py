"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
``base`` and a ``candidate`` document and returns an :class:`OpenApiDiff`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.  The subset compared is:

* ``paths`` and their HTTP methods: removing either is breaking, adding is not.
* Operation parameters (path-level merged with operation-level, keyed by
  ``in`` and ``name``; path parameters are always required): a new required
  parameter, or an optional one becoming required, is breaking; a new
  optional parameter is not.
* Request body schemas (per media type present in both documents): a new
  required property, or an existing one becoming required, is breaking; a
  new optional property is not.
* Responses: removing a status code is breaking, adding one is not.  In a
  response schema a removed property is breaking and an added one is not.

In every compared schema, including parameter schemas, a changed ``type`` and
a narrowed ``enum`` (values removed, or an enum introduced where there was
none) are breaking, while a widened ``enum`` is not.  Schemas are compared
recursively through ``properties`` and array ``items``, and local ``$ref``
pointers are resolved.

Changes are sorted by path, method, location, kind, severity and message, so the result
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
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` is a dotted pointer inside the operation, such as
    ``requestBody.application/json.properties.name``, or ``""``.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    seen: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.append(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, (seen[-1] if seen else None)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def diff(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            old_item = _mapping(old_paths[path], f"base path {path}")
            new_item = _mapping(new_paths[path], f"candidate path {path}")
            self.diff_path(path, old_item, new_item)

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            elif method in old_item:
                old_params = self.parameters(self.base, old_item, method)
                new_params = self.parameters(self.candidate, new_item, method)
                self.diff_parameters(path, method, old_params, new_params)
                old_op = _mapping(old_item[method], f"base {route}")
                new_op = _mapping(new_item[method], f"candidate {route}")
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, method: str) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        operation = _mapping(item[method], method)
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry)[0], "parameter")
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(new_params):
            where, name = key
            location = f"parameters.{where}.{name}"
            new_param = new_params[key]
            required = where == "path" or new_param.get("required") is True
            if key not in old_params:
                if required:
                    self.add(BREAKING, "required_parameter_added", path, method, location,
                             f"new required {where} parameter {name!r}")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", path, method, location,
                             f"new optional {where} parameter {name!r}")
                continue
            old_param = old_params[key]
            if required and not (where == "path" or old_param.get("required") is True):
                self.add(BREAKING, "parameter_became_required", path, method, location,
                         f"{where} parameter {name!r} is now required")
            self.diff_schema(path, method, f"{location}.schema", "request",
                             old_param.get("schema"), new_param.get("schema"), frozenset())

    def diff_request_body(
        self, path: str, method: str, old_op: Mapping, new_op: Mapping
    ) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody"))[0], "requestBody")
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody"))[0], "requestBody")
        self.diff_content(path, method, "requestBody", "request", old_body, new_body)

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"), "responses")
        new_responses = _mapping(new_op.get("responses"), "responses")
        for status in sorted(old_responses.keys() | new_responses.keys(), key=str):
            location = f"responses.{status}"
            if status not in new_responses:
                self.add(BREAKING, "response_removed", path, method, location,
                         f"response {status} was removed")
            elif status not in old_responses:
                self.add(NON_BREAKING, "response_added", path, method, location,
                         f"response {status} was added")
            else:
                old_response = _mapping(_resolve(self.base, old_responses[status])[0], location)
                new_response = _mapping(
                    _resolve(self.candidate, new_responses[status])[0], location
                )
                self.diff_content(path, method, location, "response", old_response, new_response)

    def diff_content(
        self, path: str, method: str, location: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"), f"{location} content")
        new_content = _mapping(new.get("content"), f"{location} content")
        for media_type in sorted(old_content.keys() & new_content.keys()):
            old_media = _mapping(old_content[media_type], media_type)
            new_media = _mapping(new_content[media_type], media_type)
            self.diff_schema(path, method, f"{location}.{media_type}", direction,
                             old_media.get("schema"), new_media.get("schema"), frozenset())

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        old_node: object,
        new_node: object,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        """Compare two schemas; ``seen`` holds ref pairs already being compared."""
        old_node, old_ref = _resolve(self.base, old_node)
        new_node, new_ref = _resolve(self.candidate, new_node)
        if old_ref or new_ref:
            if (old_ref, new_ref) in seen:
                return
            seen = seen | {(old_ref, new_ref)}
        old = _mapping(old_node, f"{location} schema")
        new = _mapping(new_node, f"{location} schema")

        if old.get("type") != new.get("type"):
            self.add(BREAKING, "type_changed", path, method, location,
                     f"type changed from {old.get('type')!r} to {new.get('type')!r}")
            return

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if new_enum is not None:
            if old_enum is None:
                self.add(BREAKING, "enum_narrowed", path, method, location,
                         f"values are now restricted to {new_enum!r}")
            else:
                removed = [value for value in old_enum if value not in new_enum]
                added = [value for value in new_enum if value not in old_enum]
                if removed:
                    self.add(BREAKING, "enum_narrowed", path, method, location,
                             f"enum values removed: {removed!r}")
                if added:
                    self.add(NON_BREAKING, "enum_widened", path, method, location,
                             f"enum values added: {added!r}")
        elif old_enum is not None:
            self.add(NON_BREAKING, "enum_widened", path, method, location,
                     "enum restriction was removed")

        old_props = _mapping(old.get("properties"), f"{location} properties")
        new_props = _mapping(new.get("properties"), f"{location} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            prop = f"{location}.properties.{name}"
            newly_required = name in new_required and name not in old_required
            if name not in new_props:
                severity = BREAKING if direction == "response" else NON_BREAKING
                self.add(severity, "property_removed", path, method, prop,
                         f"{direction} property {name!r} was removed")
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    self.add(BREAKING, "required_property_added", path, method, prop,
                             f"new required request property {name!r}")
                else:
                    self.add(NON_BREAKING, "property_added", path, method, prop,
                             f"new {direction} property {name!r}")
            else:
                if direction == "request" and newly_required:
                    self.add(BREAKING, "property_became_required", path, method, prop,
                             f"request property {name!r} is now required")
                self.diff_schema(path, method, prop, direction,
                                 old_props[name], new_props[name], seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}.items", direction,
                             old["items"], new["items"], seen)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a compared node is not an object, or a ``$ref`` is
            not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiff(tuple(sorted(differ.changes)))
