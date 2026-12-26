"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`OpenApiChange` per difference plus a
``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and the HTTP methods under each path;
* ``parameters`` (path-level merged with operation-level, keyed by ``in`` and
  ``name``), their ``required`` flag and their ``schema``;
* the ``requestBody`` ``required`` flag and each media type's ``schema``;
* ``responses`` status codes and each media type's ``schema``.

Schemas are compared recursively through ``properties`` and ``items``:
property additions and removals, ``required`` changes, ``type`` changes and
``enum`` changes.  ``$ref``, combinators (``allOf``, ``oneOf``, ...) and
constraint keywords are not resolved or compared.

Classification follows who has to adapt.  In requests, a newly required
parameter or field breaks existing clients while a new optional one does not.
In responses, a removed property or one that stopped being required breaks
clients that read it, while a new property does not.  Removed paths,
operations, parameters, media types and status codes, changed types and
narrowed enums are always breaking; widened enums never are.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "OpenApiChange", "OpenApiDiffReport", "diff_openapi"]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``path`` is the URL template (``/users/{id}``), ``method`` the upper-case
    HTTP method or ``""`` for a path-level change, and ``location`` a dotted
    position inside the operation such as ``parameters.query.limit`` or
    ``responses.200.application/json.items[].id``.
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
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _join(location: str, token: str) -> str:
    return f"{location}.{token}" if location else token


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for parameter in source or ():
            if isinstance(parameter, Mapping) and "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return merged


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self) -> None:
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(OpenApiChange(self.path, self.method, location, kind, breaking, message))

    def compare_paths(self, base: Mapping, candidate: Mapping) -> None:
        base_paths = _mapping(base.get("paths"))
        candidate_paths = _mapping(candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path, self.method = path, ""
            if path not in candidate_paths:
                self.add("", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.add("", "path_added", False, f"path {path} was added")
            else:
                self.compare_path_item(_mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            if not (in_base or in_candidate):
                continue
            self.method = method.upper()
            operation = f"{self.method} {self.path}"
            if not in_candidate:
                self.add("", "operation_removed", True, f"operation {operation} was removed")
            elif not in_base:
                self.add("", "operation_added", False, f"operation {operation} was added")
            else:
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
            location = f"parameters.{key[0]}.{key[1]}"
            if key not in candidate:
                self.add(location, "parameter_removed", True, f"{key[0]} parameter {key[1]!r} was removed")
                continue
            new = candidate[key]
            if key not in base:
                if _is_required(new):
                    self.add(location, "required_parameter_added", True, f"required {key[0]} parameter {key[1]!r} was added")
                else:
                    self.add(location, "optional_parameter_added", False, f"optional {key[0]} parameter {key[1]!r} was added")
                continue
            old = base[key]
            was_required, now_required = _is_required(old), _is_required(new)
            if now_required and not was_required:
                self.add(location, "parameter_became_required", True, f"{key[0]} parameter {key[1]!r} is now required")
            elif was_required and not now_required:
                self.add(location, "parameter_became_optional", False, f"{key[0]} parameter {key[1]!r} is now optional")
            self.compare_schema(_mapping(old.get("schema")), _mapping(new.get("schema")), _join(location, "schema"), _REQUEST)

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        if candidate.get("required") is True and base.get("required") is not True:
            self.add("requestBody", "request_body_became_required", True, "request body is now required")
        self.compare_content(_mapping(base.get("content")), _mapping(candidate.get("content")), "requestBody", _REQUEST)

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        base_codes = {str(code): response for code, response in base.items()}
        candidate_codes = {str(code): response for code, response in candidate.items()}
        for code in sorted(set(base_codes) | set(candidate_codes)):
            location = f"responses.{code}"
            if code not in candidate_codes:
                self.add(location, "response_status_removed", True, f"response status {code} was removed")
            elif code not in base_codes:
                self.add(location, "response_status_added", False, f"response status {code} was added")
            else:
                self.compare_content(
                    _mapping(_mapping(base_codes[code]).get("content")),
                    _mapping(_mapping(candidate_codes[code]).get("content")),
                    location,
                    _RESPONSE,
                )

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        for media_type in sorted(set(base) | set(candidate)):
            media_location = _join(location, media_type)
            if media_type not in candidate:
                self.add(media_location, "media_type_removed", True, f"{direction} media type {media_type} was removed")
            elif media_type not in base:
                self.add(media_location, "media_type_added", False, f"{direction} media type {media_type} was added")
            else:
                self.compare_schema(
                    _mapping(_mapping(base[media_type]).get("schema")),
                    _mapping(_mapping(candidate[media_type]).get("schema")),
                    media_location,
                    direction,
                )

    def compare_schema(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        if base == candidate:
            return
        if base.get("type") != candidate.get("type"):
            self.add(
                location, "type_changed", True,
                f"{location} type changed from {base.get('type')!r} to {candidate.get('type')!r}",
            )
        self.compare_enum(base, candidate, location)
        self.compare_properties(base, candidate, location, direction)
        base_items, candidate_items = base.get("items"), candidate.get("items")
        if isinstance(base_items, Mapping) and isinstance(candidate_items, Mapping):
            self.compare_schema(base_items, candidate_items, f"{location}[]", direction)

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add(location, "enum_widened", False, f"{location} is no longer restricted to an enum")
            return
        if base_enum is None:
            self.add(location, "enum_narrowed", True, f"{location} is now restricted to an enum")
            return
        removed = sorted(repr(value) for value in base_enum if value not in candidate_enum)
        added = sorted(repr(value) for value in candidate_enum if value not in base_enum)
        if removed:
            self.add(location, "enum_narrowed", True, f"{location} enum dropped {', '.join(removed)}")
        if added:
            self.add(location, "enum_widened", False, f"{location} enum added {', '.join(added)}")

    def compare_properties(self, base: Mapping, candidate: Mapping, location: str, direction: str) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        is_request = direction == _REQUEST

        for name in sorted(set(base_properties) | set(candidate_properties)):
            field = _join(location, name)
            if name not in candidate_properties:
                self.add(field, "property_removed", not is_request, f"{direction} property {field} was removed")
            elif name not in base_properties:
                if is_request and name in candidate_required:
                    self.add(field, "required_property_added", True, f"required request property {field} was added")
                else:
                    self.add(field, "optional_property_added", False, f"{direction} property {field} was added")
            else:
                was_required, now_required = name in base_required, name in candidate_required
                if now_required and not was_required:
                    self.add(field, "property_became_required", is_request, f"{direction} property {field} is now required")
                elif was_required and not now_required:
                    self.add(field, "property_became_optional", not is_request, f"{direction} property {field} is now optional")
                self.compare_schema(
                    _mapping(base_properties[name]), _mapping(candidate_properties[name]), field, direction
                )


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind and whose ``has_breaking_changes`` is ``True`` when any change
        is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ()
    differ.compare_paths(base, candidate)
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
