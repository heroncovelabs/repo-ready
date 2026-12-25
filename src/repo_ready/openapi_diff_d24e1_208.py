"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per difference and a
boolean ``has_breaking_changes`` gate verdict.

Only a subset of OpenAPI is compared:

* ``paths`` and their HTTP methods (``get``, ``post``, ...);
* ``parameters`` keyed by ``(in, name)``, merged from the path item and the
  operation, and their ``required`` flag and schema;
* the ``requestBody``: its ``required`` flag, media types and schemas;
* ``responses``: status codes, media types and schemas.

Schemas are compared recursively through ``properties`` and ``items``.  Local
``$ref`` pointers (``#/components/...``) are resolved against the document
they appear in; recursive references are followed only once per walk.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``endpoint_removed`` (breaking) / ``endpoint_added``
    A path and method pair disappeared or appeared.
``parameter_required`` (breaking) / ``parameter_optional``
    A required parameter was added, or an existing one became required; or a
    required parameter became optional.
``parameter_added`` / ``parameter_removed``
    An optional parameter was added, or any parameter was dropped (clients
    that still send it are not rejected).
``request_body_required`` (breaking) / ``request_body_added``
    A required request body was added, or an optional one became required; or
    an optional request body was added.
``request_body_removed`` (breaking)
    The operation no longer accepts a request body.
``media_type_removed`` (breaking) / ``media_type_added``
    A request or response media type disappeared or appeared.
``response_removed`` (breaking) / ``response_added``
    A response status code disappeared or appeared.
``request_field_required`` (breaking) / ``request_field_optional``
    A request schema property was added as required or became required; or
    stopped being required.
``request_field_added`` / ``request_field_removed``
    An optional request property was added, or a request property dropped.
``response_field_removed`` (breaking) / ``response_field_added``
    A response schema property disappeared or appeared.
``enum_narrowed`` (breaking) / ``enum_widened``
    An ``enum`` lost values (or was introduced), or gained values (or was
    dropped).
``type_changed`` (breaking)
    A schema's declared ``type`` changed.

Changes are sorted by path, method, location and then kind in
:data:`CHANGE_KINDS` order, so the result depends only on the documents'
contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of a path item, in the order they are compared.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change, in the order they are reported for one location.
CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "parameter_removed",
    "parameter_added",
    "parameter_required",
    "parameter_optional",
    "request_body_removed",
    "request_body_added",
    "request_body_required",
    "media_type_removed",
    "media_type_added",
    "response_removed",
    "response_added",
    "request_field_removed",
    "request_field_added",
    "request_field_required",
    "request_field_optional",
    "response_field_removed",
    "response_field_added",
    "type_changed",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "parameter_required",
        "request_body_removed",
        "request_body_required",
        "media_type_removed",
        "response_removed",
        "request_field_required",
        "response_field_removed",
        "type_changed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` and ``method`` identify the operation (``method`` is upper
    case).  ``location`` is a slash-separated position inside it such as
    ``requestBody/application/json/properties/name``; it is empty for
    endpoint-level changes.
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
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi` and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers in ``node``; unresolvable refs give ``{}``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node)


def _types(schema: Mapping) -> object:
    declared = schema.get("type")
    return sorted(declared) if isinstance(declared, list) else declared


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, message: str) -> None:
        where = f"{self.method} {self.path}" + (f" {location}" if location else "")
        self.changes.append(
            ApiChange(self.path, self.method, location, kind, kind in BREAKING_KINDS, f"{where}: {message}")
        )

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item = _resolve(self.base, old_paths.get(path))
            new_item = _resolve(self.candidate, new_paths.get(path))
            self.path = path
            for method in HTTP_METHODS:
                self.method = method.upper()
                old_op, new_op = old_item.get(method), new_item.get(method)
                if isinstance(old_op, Mapping) and not isinstance(new_op, Mapping):
                    self.add("endpoint_removed", "", "endpoint was removed")
                elif isinstance(new_op, Mapping) and not isinstance(old_op, Mapping):
                    self.add("endpoint_added", "", "endpoint was added")
                elif isinstance(old_op, Mapping):
                    self.compare_operation(old_item, old_op, new_item, new_op)

    def compare_operation(self, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping) -> None:
        self.compare_parameters(
            _parameters(self.base, old_item, old_op), _parameters(self.candidate, new_item, new_op)
        )
        self.compare_request_body(
            _resolve(self.base, old_op.get("requestBody")) if "requestBody" in old_op else None,
            _resolve(self.candidate, new_op.get("requestBody")) if "requestBody" in new_op else None,
        )
        self.compare_responses(_mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    def compare_parameters(self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]) -> None:
        for key in sorted(set(old) | set(new)):
            location = f"parameters/{key[0]}/{key[1]}"
            old_param, new_param = old.get(key), new.get(key)
            if new_param is None:
                self.add("parameter_removed", location, "parameter was removed")
                continue
            new_required = new_param.get("required") is True
            if old_param is None:
                if new_required:
                    self.add("parameter_required", location, "required parameter was added")
                else:
                    self.add("parameter_added", location, "optional parameter was added")
                continue
            old_required = old_param.get("required") is True
            if new_required and not old_required:
                self.add("parameter_required", location, "parameter is now required")
            elif old_required and not new_required:
                self.add("parameter_optional", location, "parameter is no longer required")
            self.compare_schema(old_param.get("schema"), new_param.get("schema"), f"{location}/schema", True, frozenset())

    def compare_request_body(self, old: Mapping | None, new: Mapping | None) -> None:
        location = "requestBody"
        if old is None and new is None:
            return
        if new is None:
            self.add("request_body_removed", location, "request body was removed")
            return
        new_required = new.get("required") is True
        if old is None:
            if new_required:
                self.add("request_body_required", location, "required request body was added")
            else:
                self.add("request_body_added", location, "optional request body was added")
            return
        if new_required and old.get("required") is not True:
            self.add("request_body_required", location, "request body is now required")
        self.compare_content(old, new, location, True)

    def compare_responses(self, old: Mapping, new: Mapping) -> None:
        for status in sorted(set(map(str, old)) | set(map(str, new))):
            location = f"responses/{status}"
            old_response = _lookup(old, status)
            new_response = _lookup(new, status)
            if new_response is None:
                self.add("response_removed", location, f"response {status} was removed")
            elif old_response is None:
                self.add("response_added", location, f"response {status} was added")
            else:
                self.compare_content(
                    _resolve(self.base, old_response), _resolve(self.candidate, new_response), location, False
                )

    def compare_content(self, old: Mapping, new: Mapping, location: str, request: bool) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}/{media_type}"
            if media_type not in new_content:
                self.add("media_type_removed", media_location, f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add("media_type_added", media_location, f"media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    media_location,
                    request,
                    frozenset(),
                )

    def compare_schema(
        self, old: object, new: object, location: str, request: bool, visiting: frozenset[tuple[int, int]]
    ) -> None:
        old_schema, new_schema = _resolve(self.base, old), _resolve(self.candidate, new)
        pair = (id(old_schema), id(new_schema))
        if pair in visiting:
            return
        visiting = visiting | {pair}

        old_type, new_type = _types(old_schema), _types(new_schema)
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add("type_changed", location, f"type changed from {_canonical(old_type)} to {_canonical(new_type)}")
        self.compare_enum(old_schema.get("enum"), new_schema.get("enum"), location)
        self.compare_properties(old_schema, new_schema, location, request, visiting)
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(old_schema["items"], new_schema["items"], f"{location}/items", request, visiting)

    def compare_enum(self, old: object, new: object, location: str) -> None:
        if old is None and new is None:
            return
        if new is None:
            self.add("enum_widened", location, "enum restriction was removed")
            return
        if old is None:
            self.add("enum_narrowed", location, "values are now restricted to an enum")
            return
        old_values = {_canonical(value) for value in old}
        new_values = {_canonical(value) for value in new}
        if old_values - new_values:
            self.add("enum_narrowed", location, f"enum dropped {', '.join(sorted(old_values - new_values))}")
        if new_values - old_values:
            self.add("enum_widened", location, f"enum added {', '.join(sorted(new_values - old_values))}")

    def compare_properties(
        self, old: Mapping, new: Mapping, location: str, request: bool, visiting: frozenset[tuple[int, int]]
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        side = "request" if request else "response"
        for name in sorted(set(old_properties) | set(new_properties)):
            field_location = f"{location}/properties/{name}"
            if name not in new_properties:
                self.add(f"{side}_field_removed", field_location, f"{side} field {name!r} was removed")
            elif name not in old_properties:
                if request and name in new_required:
                    self.add("request_field_required", field_location, f"required request field {name!r} was added")
                else:
                    self.add(f"{side}_field_added", field_location, f"optional {side} field {name!r} was added")
            else:
                if request and name in new_required and name not in old_required:
                    self.add("request_field_required", field_location, f"request field {name!r} is now required")
                elif request and name in old_required and name not in new_required:
                    self.add("request_field_optional", field_location, f"request field {name!r} is no longer required")
                self.compare_schema(old_properties[name], new_properties[name], field_location, request, visiting)


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Return the operation's parameters keyed by ``(in, name)``.

    Operation-level parameters override path-item parameters with the same key.
    """
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (item.get("parameters"), operation.get("parameters")):
        for raw in source if isinstance(source, list) else ():
            parameter = _resolve(document, raw)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return merged


def _lookup(responses: Mapping, status: str) -> object:
    """Find a response by status code, accepting int or str keys."""
    for key, value in responses.items():
        if str(key) == status:
            return value
    return None


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, _KIND_ORDER[change.kind], change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
