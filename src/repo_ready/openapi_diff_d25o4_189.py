"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
OpenAPI document (as dicts) and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per detected change plus a ``has_breaking_changes`` verdict
suitable for a CI gate.

Only a subset of OpenAPI is compared:

* ``paths`` and their HTTP methods: a removed path or method is
  ``endpoint_removed`` (breaking), a new one ``endpoint_added``.
* ``parameters`` (path level and operation level, keyed by ``in`` and
  ``name``): a new required parameter or an existing parameter that became
  required is breaking; new optional and removed parameters are not.
* ``requestBody``: a body that became required is breaking.  Its schemas are
  compared per media type: newly required fields and narrowed enums are
  breaking, additive optional fields and widened enums are not.
* ``responses``: a removed status code is breaking, a new one is not.  Kept
  responses compare their schemas per media type: removed properties and
  narrowed enums are breaking, added properties are not.

In both directions a changed ``type`` is breaking.  Schemas are compared
recursively through ``properties`` and ``items``; ``$ref`` and combinators
(``allOf``, ``oneOf``, ...) are not resolved.

Each change's ``location`` is a JSON Pointer fragment into the operation,
such as ``#/requestBody/content/application~1json/schema/properties/name``.
Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Operation keys of a path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_became_required",
        "required_field_added",
        "field_became_required",
        "property_removed",
        "enum_narrowed",
        "type_changed",
        "response_removed",
    }
)

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One change to the operation ``method`` on ``path`` (method in lower case)."""

    kind: str
    path: str
    method: str
    location: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes found by :func:`diff_openapi`."""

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


def _child(location: str, *tokens: str) -> str:
    for token in tokens:
        location += "/" + str(token).replace("~", "~0").replace("/", "~1")
    return location


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Return the operation's effective parameters keyed by ``(in, name)``."""
    merged: dict[tuple[str, str], Mapping] = {}
    for parameter in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
        if isinstance(parameter, Mapping) and "name" in parameter:
            merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


class _Differ:
    def __init__(self) -> None:
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(kind, self.path, self.method, location, kind in BREAKING_KINDS, message))

    def compare_paths(self, base: Mapping, candidate: Mapping) -> None:
        base_paths = _mapping(base.get("paths"))
        candidate_paths = _mapping(candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path = path
            base_item = _mapping(base_paths.get(path))
            candidate_item = _mapping(candidate_paths.get(path))
            for method in HTTP_METHODS:
                self.method = method
                in_base, in_candidate = method in base_item, method in candidate_item
                endpoint = f"{method.upper()} {path}"
                if in_base and not in_candidate:
                    self.add("endpoint_removed", "#", f"{endpoint} was removed")
                elif in_candidate and not in_base:
                    self.add("endpoint_added", "#", f"{endpoint} was added")
                elif in_base:
                    self.compare_operation(base_item, candidate_item, method)

    def compare_operation(self, base_item: Mapping, candidate_item: Mapping, method: str) -> None:
        base_operation = _mapping(base_item[method])
        candidate_operation = _mapping(candidate_item[method])
        self.compare_parameters(
            _parameters(base_item, base_operation), _parameters(candidate_item, candidate_operation)
        )
        self.compare_request_body(
            _mapping(base_operation.get("requestBody")), _mapping(candidate_operation.get("requestBody"))
        )
        self.compare_responses(
            _mapping(base_operation.get("responses")), _mapping(candidate_operation.get("responses"))
        )

    def compare_parameters(
        self, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = _child("#", "parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add("parameter_removed", location, f"{label} was removed")
                continue
            now_required = candidate[key].get("required") is True
            if key not in base:
                kind = "required_parameter_added" if now_required else "optional_parameter_added"
                state = "required" if now_required else "optional"
                self.add(kind, location, f"{state} {label} was added")
                continue
            was_required = base[key].get("required") is True
            if now_required and not was_required:
                self.add("parameter_became_required", location, f"{label} is now required")
            elif was_required and not now_required:
                self.add("parameter_became_optional", location, f"{label} is no longer required")
            self.compare_schema(
                _mapping(base[key].get("schema")),
                _mapping(candidate[key].get("schema")),
                _child(location, "schema"),
                _REQUEST,
            )

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if candidate.get("required") is True and base.get("required") is not True:
            self.add("request_body_became_required", "#/requestBody", "request body is now required")
        self.compare_content(base, candidate, "#/requestBody", _REQUEST)

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        for status in sorted(set(base) | set(candidate), key=str):
            location = _child("#", "responses", status)
            if status not in candidate:
                self.add("response_removed", location, f"response {status} was removed")
            elif status not in base:
                self.add("response_added", location, f"response {status} was added")
            else:
                self.compare_content(_mapping(base[status]), _mapping(candidate[status]), location, _RESPONSE)

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) & set(candidate_content)):
            self.compare_schema(
                _mapping(_mapping(base_content[media_type]).get("schema")),
                _mapping(_mapping(candidate_content[media_type]).get("schema")),
                _child(location, "content", media_type, "schema"),
                direction,
            )

    def compare_schema(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        if base == candidate:
            return
        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and base_type != candidate_type:
            self.add("type_changed", location, f"type changed from {base_type!r} to {candidate_type!r}")
        self.compare_enum(base, candidate, location)
        self.compare_properties(base, candidate, location, direction)
        base_items, candidate_items = base.get("items"), candidate.get("items")
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            self.compare_schema(base_items, candidate_items, _child(location, "items"), direction)

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add("enum_widened", location, "enum restriction was removed")
            return
        if base_enum is None:
            self.add("enum_narrowed", location, "values are now restricted to an enum")
            return
        dropped = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if dropped:
            self.add("enum_narrowed", location, f"enum dropped {sorted(map(repr, dropped))}")
        if added:
            self.add("enum_widened", location, f"enum added {sorted(map(repr, added))}")

    def compare_properties(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())

        for name in sorted(set(base_properties) | set(candidate_properties)):
            property_location = _child(location, "properties", name)
            if name not in candidate_properties:
                kind = "property_removed" if direction == _RESPONSE else "request_field_removed"
                self.add(kind, property_location, f"{direction} property {name!r} was removed")
            elif name not in base_properties:
                if direction == _REQUEST and name in candidate_required:
                    self.add("required_field_added", property_location, f"required request field {name!r} was added")
                else:
                    self.add("property_added", property_location, f"{direction} property {name!r} was added")
            else:
                if direction == _REQUEST and name in candidate_required and name not in base_required:
                    self.add("field_became_required", property_location, f"request field {name!r} is now required")
                self.compare_schema(
                    _mapping(base_properties[name]),
                    _mapping(candidate_properties[name]),
                    property_location,
                    direction,
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare the ``base`` OpenAPI document with the ``candidate`` one.

    Args:
        base: The currently published OpenAPI 3.x document.
        candidate: The proposed OpenAPI 3.x document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ()
    differ.compare_paths(base, candidate)
    changes = sorted(differ.changes, key=lambda change: (change.path, change.method, change.location, change.kind))
    return OpenApiDiff(tuple(changes))
