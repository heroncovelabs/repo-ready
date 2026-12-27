"""Compare two OpenAPI 3.x documents and classify each change.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- and
returns a :class:`DiffReport` holding one :class:`Change` per difference,
each marked :data:`BREAKING` or :data:`NON_BREAKING`.

Breaking changes are those that can fail an existing client:

* a removed path, operation, response status code or media type;
* a new required parameter or request field, or an optional one that
  became required (including a request body that became required);
* a narrowed enum (values removed, or an enum added where none was);
* a changed schema ``type``;
* a removed response property, or one that is no longer required.

Additions that clients may ignore -- new paths, operations, status codes,
optional parameters and optional request or response fields, and widened
enums -- are non-breaking, as are removed parameters and request fields.

Schemas are compared recursively through ``properties`` and array
``items``.  ``$ref`` pointers are not resolved: only inline schemas are
compared.  A change's ``location`` names where it happened, for example
``parameters.query.limit``, ``requestBody.application/json.address.city``
or ``responses.200.application/json.items[].id``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"

#: A change found below the operation level: (location, kind, severity, message).
_Finding = tuple[str, str, str, str]


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` is ``""`` for path and operation changes.
    Field order defines the sort order of a report's changes.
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
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _diff_enum(old: Mapping, new: Mapping, location: str) -> list[_Finding]:
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if not isinstance(new_enum, list):
        return []
    if not isinstance(old_enum, list):
        return [(location, "enum_narrowed", BREAKING, f"{location} is now restricted to {new_enum!r}")]
    findings: list[_Finding] = []
    removed = [value for value in old_enum if value not in new_enum]
    added = [value for value in new_enum if value not in old_enum]
    if removed:
        findings.append(
            (location, "enum_narrowed", BREAKING, f"{location} no longer allows {removed!r}")
        )
    if added:
        findings.append(
            (location, "enum_widened", NON_BREAKING, f"{location} now also allows {added!r}")
        )
    return findings


def _diff_schema(old: object, new: object, location: str, direction: str) -> list[_Finding]:
    """Compare two schemas; ``direction`` is whether they are sent or received."""
    old, new = _mapping(old), _mapping(new)
    findings: list[_Finding] = []
    if "type" in old and "type" in new and old["type"] != new["type"]:
        findings.append(
            (location, "type_changed", BREAKING,
             f"{location} changed type from {old['type']!r} to {new['type']!r}")
        )
    findings.extend(_diff_enum(old, new, location))

    old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
    old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
    for name in sorted(old_props.keys() | new_props.keys()):
        field = f"{location}.{name}"
        if name not in new_props:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            findings.append((field, "property_removed", severity, f"{field} was removed"))
        elif name not in old_props:
            if direction == _REQUEST and name in new_required:
                findings.append(
                    (field, "required_field_added", BREAKING, f"{field} was added as required")
                )
            else:
                findings.append(
                    (field, "property_added", NON_BREAKING, f"{field} was added as optional")
                )
        else:
            if direction == _REQUEST and name in new_required - old_required:
                findings.append(
                    (field, "field_became_required", BREAKING, f"{field} is now required")
                )
            if direction == _RESPONSE and name in old_required - new_required:
                findings.append(
                    (field, "property_became_optional", BREAKING, f"{field} is no longer required")
                )
            findings.extend(_diff_schema(old_props[name], new_props[name], field, direction))

    if "items" in old and "items" in new:
        findings.extend(_diff_schema(old["items"], new["items"], f"{location}[]", direction))
    return findings


def _diff_content(old: object, new: object, location: str, direction: str) -> list[_Finding]:
    """Compare two ``content`` maps of media type to ``{"schema": ...}``."""
    old, new = _mapping(old), _mapping(new)
    findings: list[_Finding] = []
    for media_type in sorted(old.keys() | new.keys()):
        where = f"{location}.{media_type}"
        if media_type not in new:
            findings.append((where, "media_type_removed", BREAKING, f"{where} was removed"))
        elif media_type not in old:
            findings.append((where, "media_type_added", NON_BREAKING, f"{where} was added"))
        else:
            findings.extend(
                _diff_schema(
                    _mapping(old[media_type]).get("schema"),
                    _mapping(new[media_type]).get("schema"),
                    where,
                    direction,
                )
            )
    return findings


def _parameters(item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map ``(in, name)`` to the operation's effective parameters."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for parameter in declared or ():
            parameter = _mapping(parameter)
            if "name" in parameter and "in" in parameter:
                result[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _diff_parameters(
    old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
) -> list[_Finding]:
    findings: list[_Finding] = []
    for key in sorted(old.keys() | new.keys()):
        location = f"parameters.{key[0]}.{key[1]}"
        if key not in new:
            findings.append(
                (location, "parameter_removed", NON_BREAKING, f"{location} was removed")
            )
        elif key not in old:
            if _is_required(new[key]):
                findings.append(
                    (location, "required_parameter_added", BREAKING,
                     f"{location} was added as required")
                )
            else:
                findings.append(
                    (location, "optional_parameter_added", NON_BREAKING,
                     f"{location} was added as optional")
                )
        else:
            if _is_required(new[key]) and not _is_required(old[key]):
                findings.append(
                    (location, "parameter_became_required", BREAKING, f"{location} is now required")
                )
            findings.extend(
                _diff_schema(old[key].get("schema"), new[key].get("schema"), location, _REQUEST)
            )
    return findings


def _diff_request_body(old: object, new: object) -> list[_Finding]:
    old, new = _mapping(old), _mapping(new)
    location = "requestBody"
    if not old and not new:
        return []
    if not new:
        return [(location, "request_body_removed", NON_BREAKING, "request body was removed")]
    new_required = new.get("required") is True
    if not old:
        if new_required:
            return [(location, "request_body_added", BREAKING, "a required request body was added")]
        return [(location, "request_body_added", NON_BREAKING, "an optional request body was added")]
    findings: list[_Finding] = []
    if new_required and old.get("required") is not True:
        findings.append(
            (location, "request_body_became_required", BREAKING, "request body is now required")
        )
    findings.extend(_diff_content(old.get("content"), new.get("content"), location, _REQUEST))
    return findings


def _diff_responses(old: object, new: object) -> list[_Finding]:
    # Status codes may be int keys when a document was built in Python.
    old = {str(code): response for code, response in _mapping(old).items()}
    new = {str(code): response for code, response in _mapping(new).items()}
    findings: list[_Finding] = []
    for status in sorted(old.keys() | new.keys()):
        location = f"responses.{status}"
        if status not in new:
            findings.append((location, "response_removed", BREAKING, f"{location} was removed"))
        elif status not in old:
            findings.append((location, "response_added", NON_BREAKING, f"{location} was added"))
        else:
            findings.extend(
                _diff_content(
                    _mapping(old[status]).get("content"),
                    _mapping(new[status]).get("content"),
                    location,
                    _RESPONSE,
                )
            )
    return findings


def _diff_operation(
    old_item: Mapping, old_operation: Mapping, new_item: Mapping, new_operation: Mapping
) -> list[_Finding]:
    return [
        *_diff_parameters(
            _parameters(old_item, old_operation), _parameters(new_item, new_operation)
        ),
        *_diff_request_body(old_operation.get("requestBody"), new_operation.get("requestBody")),
        *_diff_responses(old_operation.get("responses"), new_operation.get("responses")),
    ]


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        A report whose ``changes`` are sorted by path, method, location, kind
        and severity, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    old_paths, new_paths = _mapping(base.get("paths")), _mapping(candidate.get("paths"))
    changes: list[Change] = []

    for path in old_paths.keys() | new_paths.keys():
        if path not in new_paths:
            changes.append(Change(path, "", "", "path_removed", BREAKING, f"{path} was removed"))
            continue
        if path not in old_paths:
            changes.append(Change(path, "", "", "path_added", NON_BREAKING, f"{path} was added"))
            continue
        old_item, new_item = _mapping(old_paths[path]), _mapping(new_paths[path])
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                changes.append(
                    Change(path, method, "", "operation_removed", BREAKING, f"{route} was removed")
                )
            elif method in new_item and method not in old_item:
                changes.append(
                    Change(path, method, "", "operation_added", NON_BREAKING, f"{route} was added")
                )
            elif method in old_item:
                findings = _diff_operation(
                    old_item, _mapping(old_item[method]), new_item, _mapping(new_item[method])
                )
                changes.extend(
                    Change(path, method, location, kind, severity, f"{route}: {message}")
                    for location, kind, severity, message in findings
                )

    return DiffReport(tuple(sorted(changes)))
