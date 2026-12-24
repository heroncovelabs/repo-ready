"""Compare two OpenAPI 3.x documents and classify their changes as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
``base`` and a ``candidate`` document and returns a :class:`DiffReport`
holding one :class:`Change` per difference:

* ``paths`` and their HTTP methods: removals are breaking, additions are not.
* Parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, or an optional one becoming required,
  is breaking; a new optional parameter is not.  Parameter schemas are
  compared like request schemas.
* ``requestBody`` schemas, per media type present in both documents: a new
  required field, or an existing field becoming required, is breaking; a new
  optional field is not.  Removing enum values is breaking (``enum_narrowed``).
* ``responses`` status codes and their schemas: a removed status code or
  response property is breaking; added ones are not.  Because clients read
  responses, *adding* enum values there is breaking and removing them is not.
* A changed ``type`` is breaking anywhere.

Schemas are compared recursively through ``properties`` and array ``items``;
nested locations are dotted (``requestBody.application/json.address.zip``)
with ``[]`` marking array items.  Local ``$ref`` pointers are resolved and
recursive schemas are visited once.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "NON_BREAKING",
    "HTTP_METHODS",
    "Change",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level changes.
    ``location`` names the parameter, body field or response within the
    operation, or is ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the resulting gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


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
        self.changes: list[Change] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base paths")
        new_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(set(old_paths) | set(new_paths)):
            if path not in new_paths:
                self.add(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
            else:
                self.diff_path_item(
                    path,
                    _mapping(old_paths[path], f"base path {path}"),
                    _mapping(new_paths[path], f"candidate path {path}"),
                )

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is None and new_op is None:
                continue
            if new_op is None:
                self.add(BREAKING, "operation_removed", path, method, "", f"{route} was removed")
            elif old_op is None:
                self.add(NON_BREAKING, "operation_added", path, method, "", f"{route} was added")
            else:
                old_op = _mapping(old_op, f"base {route}")
                new_op = _mapping(new_op, f"candidate {route}")
                self.diff_parameters(
                    path,
                    method,
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def diff_parameters(
        self, path: str, method: str, old_params: dict, new_params: dict
    ) -> None:
        for location_in, name in sorted(set(old_params) | set(new_params)):
            key = (location_in, name)
            location = f"parameters.{location_in}.{name}"
            old_param, new_param = old_params.get(key), new_params.get(key)
            if new_param is None:
                self.add(
                    NON_BREAKING, "parameter_removed", path, method, location,
                    f"{location_in} parameter {name!r} was removed",
                )
            elif old_param is None:
                if _is_required_parameter(new_param):
                    self.add(
                        BREAKING, "required_parameter_added", path, method, location,
                        f"required {location_in} parameter {name!r} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", path, method, location,
                        f"optional {location_in} parameter {name!r} was added",
                    )
            else:
                if _is_required_parameter(new_param) and not _is_required_parameter(old_param):
                    self.add(
                        BREAKING, "parameter_became_required", path, method, location,
                        f"{location_in} parameter {name!r} became required",
                    )
                self.diff_schema(
                    path, method, location, old_param.get("schema"), new_param.get("schema"),
                    _REQUEST, set(),
                )

    def diff_request_body(
        self, path: str, method: str, old_op: Mapping, new_op: Mapping
    ) -> None:
        old_body = _resolve(self.base, old_op.get("requestBody"))
        new_body = _resolve(self.candidate, new_op.get("requestBody"))
        old_body = _mapping(old_body, f"base {method.upper()} {path} requestBody")
        new_body = _mapping(new_body, f"candidate {method.upper()} {path} requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(
                BREAKING, "request_body_became_required", path, method, "requestBody",
                "request body became required",
            )
        old_content = _mapping(old_body.get("content"), "base requestBody content")
        new_content = _mapping(new_body.get("content"), "candidate requestBody content")
        for media_type in sorted(set(old_content) & set(new_content)):
            self.diff_schema(
                path, method, f"requestBody.{media_type}",
                _mapping(old_content[media_type], media_type).get("schema"),
                _mapping(new_content[media_type], media_type).get("schema"),
                _REQUEST, set(),
            )

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"), "base responses")
        new_responses = _mapping(new_op.get("responses"), "candidate responses")
        for status in sorted(set(old_responses) | set(new_responses), key=str):
            location = f"responses.{status}"
            if status not in new_responses:
                self.add(
                    BREAKING, "response_removed", path, method, location,
                    f"response status {status} was removed",
                )
                continue
            if status not in old_responses:
                self.add(
                    NON_BREAKING, "response_added", path, method, location,
                    f"response status {status} was added",
                )
                continue
            old_response = _mapping(_resolve(self.base, old_responses[status]), location)
            new_response = _mapping(_resolve(self.candidate, new_responses[status]), location)
            old_content = _mapping(old_response.get("content"), f"{location} content")
            new_content = _mapping(new_response.get("content"), f"{location} content")
            for media_type in sorted(set(old_content) & set(new_content)):
                self.diff_schema(
                    path, method, f"{location}.{media_type}",
                    _mapping(old_content[media_type], media_type).get("schema"),
                    _mapping(new_content[media_type], media_type).get("schema"),
                    _RESPONSE, set(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        direction: str,
        seen: set[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if (id(old), id(new)) in seen:
            return
        seen.add((id(old), id(new)))

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                BREAKING, f"{direction}_type_changed", path, method, location,
                f"type changed from {old_type!r} to {new_type!r}",
            )

        self.diff_enum(path, method, location, old, new, direction)

        old_props = _mapping(old.get("properties"), f"{location} properties")
        new_props = _mapping(new.get("properties"), f"{location} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{location}.{name}"
            if name not in new_props:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(
                    severity, f"{direction}_field_removed", path, method, field,
                    f"{direction} field {name!r} was removed",
                )
            elif name not in old_props:
                if direction == _REQUEST and name in new_required:
                    self.add(
                        BREAKING, "required_request_field_added", path, method, field,
                        f"required request field {name!r} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, f"{direction}_field_added", path, method, field,
                        f"optional {direction} field {name!r} was added",
                    )
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self.add(
                        BREAKING, "request_field_became_required", path, method, field,
                        f"request field {name!r} became required",
                    )
                self.diff_schema(
                    path, method, field, old_props[name], new_props[name], direction, seen
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{location}[]", old["items"], new["items"], direction, seen
            )

    def diff_enum(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, direction: str
    ) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if not isinstance(old_enum, list) or not isinstance(new_enum, list):
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            self.add(
                severity, f"{direction}_enum_narrowed", path, method, location,
                f"enum values removed: {removed!r}",
            )
        if added:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            self.add(
                severity, f"{direction}_enum_widened", path, method, location,
                f"enum values added: {added!r}",
            )


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
    """Map each effective parameter's ``(in, name)`` to its resolved definition."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        if declared is None:
            continue
        if not isinstance(declared, list):
            raise ValueError("'parameters' must be an array")
        for entry in declared:
            parameter = _mapping(_resolve(document, entry), "parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = parameter
    return result


def _is_required_parameter(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section of a document is malformed or a ``$ref``
            is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return DiffReport(tuple(sorted(differ.changes)))
