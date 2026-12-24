"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON-style request body schemas and response
status codes with their schemas -- and returns an :class:`OpenApiDiff` holding
one :class:`ChangeRecord` per difference plus a ``has_breaking_changes`` gate.

Breaking changes (a client written against ``base`` may fail on ``candidate``):

* a path, an HTTP method, a response status code or a media type is removed;
* a parameter or request property is newly required (added as required, or
  an optional one became required), or the request body became required;
* an enum loses values, or a schema gains an enum where it had none;
* a schema ``type`` changes;
* a response property is removed, or a required one became optional.

Non-breaking changes: added paths, methods, status codes and media types,
added optional parameters and request properties, added response properties,
widened or dropped enums, relaxed requirements and removed request properties.

Schemas are compared recursively through ``properties`` and ``items``.  Local
``$ref`` pointers (``#/components/...``) are resolved; recursive schemas are
visited once per pair of nodes.  Records are sorted by path, method (in
:data:`HTTP_METHODS` order), location and kind, so the result depends only on
the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is a dotted pointer inside the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json.user.name`` or
    ``responses.200.application/json.items[].id``; empty for path and method
    changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records between two documents."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


#: Shared stand-in for absent nodes, so its identity is stable for cycle checks.
_EMPTY: Mapping = MappingProxyType({})


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else _EMPTY


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(self.path, self.method, location, kind, severity, message)
        )

    @staticmethod
    def resolve(document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node``.

        Non-local, circular or unresolvable refs yield an empty mapping.
        """
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return _EMPTY
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                node = _mapping(node).get(token)
        return _mapping(node)

    def run(self) -> list[ChangeRecord]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in old_paths:
                self.add("", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if new_op is None:
                self.add("", "method_removed", BREAKING, f"operation {route} was removed")
            elif old_op is None:
                self.add("", "method_added", NON_BREAKING, f"operation {route} was added")
            else:
                self.diff_parameters(
                    self.parameters(self.base, old_item, _mapping(old_op)),
                    self.parameters(self.candidate, new_item, _mapping(new_op)),
                )
                self.diff_request_body(
                    self.resolve(self.base, _mapping(old_op).get("requestBody")),
                    self.resolve(self.candidate, _mapping(new_op).get("requestBody")),
                )
                self.diff_responses(
                    _mapping(_mapping(old_op).get("responses")),
                    _mapping(_mapping(new_op).get("responses")),
                )

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter; operation overrides path."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(old_params) | set(new_params)):
            location, name = key
            pointer = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new_params:
                self.add(pointer, "parameter_removed", NON_BREAKING, f"{label} was removed")
                continue
            new_required = _parameter_required(new_params[key])
            if key not in old_params:
                if new_required:
                    self.add(
                        pointer, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.add(
                        pointer, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
                continue
            old_required = _parameter_required(old_params[key])
            if new_required and not old_required:
                self.add(
                    pointer, "parameter_became_required", BREAKING, f"{label} became required"
                )
            elif old_required and not new_required:
                self.add(
                    pointer, "parameter_became_optional", NON_BREAKING,
                    f"{label} became optional",
                )
            self.diff_schema(
                old_params[key].get("schema"), new_params[key].get("schema"),
                pointer, _REQUEST, set(),
            )

    def diff_request_body(self, old_body: Mapping, new_body: Mapping) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(
                "requestBody", "request_body_became_required", BREAKING,
                "request body became required",
            )
        self.diff_content(old_body, new_body, "requestBody", _REQUEST)

    def diff_responses(self, old_responses: Mapping, new_responses: Mapping) -> None:
        old_codes = {str(code): response for code, response in old_responses.items()}
        new_codes = {str(code): response for code, response in new_responses.items()}
        for code in sorted(set(old_codes) | set(new_codes)):
            pointer = f"responses.{code}"
            if code not in new_codes:
                self.add(pointer, "response_removed", BREAKING, f"response {code} was removed")
            elif code not in old_codes:
                self.add(pointer, "response_added", NON_BREAKING, f"response {code} was added")
            else:
                self.diff_content(
                    self.resolve(self.base, old_codes[code]),
                    self.resolve(self.candidate, new_codes[code]),
                    pointer, _RESPONSE,
                )

    def diff_content(self, old: Mapping, new: Mapping, pointer: str, direction: str) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_pointer = f"{pointer}.{media_type}"
            if media_type not in new_content:
                self.add(
                    media_pointer, "media_type_removed", BREAKING,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in old_content:
                self.add(
                    media_pointer, "media_type_added", NON_BREAKING,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.diff_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    media_pointer, direction, set(),
                )

    def diff_schema(
        self,
        old_node: object,
        new_node: object,
        pointer: str,
        direction: str,
        visited: set[tuple[int, int]],
    ) -> None:
        old = self.resolve(self.base, old_node)
        new = self.resolve(self.candidate, new_node)
        if (id(old), id(new)) in visited:
            return
        visited = visited | {(id(old), id(new))}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                pointer, "type_changed", BREAKING,
                f"{direction} {pointer} type changed from {old_type!r} to {new_type!r}",
            )
        self.diff_enum(old.get("enum"), new.get("enum"), pointer, direction)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{pointer}.{name}"
            if name not in new_props:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(
                    child, "property_removed", severity, f"{direction} property {child} was removed"
                )
            elif name not in old_props:
                if direction == _REQUEST and name in new_required:
                    self.add(
                        child, "required_property_added", BREAKING,
                        f"required {direction} property {child} was added",
                    )
                else:
                    self.add(
                        child, "optional_property_added", NON_BREAKING,
                        f"{direction} property {child} was added",
                    )
            else:
                became_required = name in new_required and name not in old_required
                became_optional = name in old_required and name not in new_required
                if became_required:
                    severity = BREAKING if direction == _REQUEST else NON_BREAKING
                    self.add(
                        child, "property_became_required", severity,
                        f"{direction} property {child} became required",
                    )
                elif became_optional:
                    severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                    self.add(
                        child, "property_became_optional", severity,
                        f"{direction} property {child} became optional",
                    )
                self.diff_schema(old_props[name], new_props[name], child, direction, visited)

        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], f"{pointer}[]", direction, visited)

    def diff_enum(self, old_enum: object, new_enum: object, pointer: str, direction: str) -> None:
        if not isinstance(old_enum, list) and not isinstance(new_enum, list):
            return
        if not isinstance(new_enum, list):
            self.add(
                pointer, "enum_widened", NON_BREAKING,
                f"{direction} {pointer} no longer has an enum",
            )
            return
        new_values = {_canonical(value) for value in new_enum}
        if not isinstance(old_enum, list):
            self.add(
                pointer, "enum_narrowed", BREAKING,
                f"{direction} {pointer} is now restricted to {sorted(new_values)}",
            )
            return
        old_values = {_canonical(value) for value in old_enum}
        if old_values - new_values:
            self.add(
                pointer, "enum_narrowed", BREAKING,
                f"{direction} {pointer} enum lost {sorted(old_values - new_values)}",
            )
        if new_values - old_values:
            self.add(
                pointer, "enum_widened", NON_BREAKING,
                f"{direction} {pointer} enum gained {sorted(new_values - old_values)}",
            )


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The sorted change records; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).run()))
