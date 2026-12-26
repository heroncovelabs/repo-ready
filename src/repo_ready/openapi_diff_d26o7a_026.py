"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

``path_removed`` (breaking) / ``path_added``
    A key under ``paths`` disappeared or appeared.
``operation_removed`` (breaking) / ``operation_added``
    An HTTP method of a kept path disappeared or appeared.
``parameter_added_required`` (breaking) / ``parameter_added_optional``
    A new parameter, keyed by ``in`` and ``name``.  Path-level parameters
    apply to every operation unless the operation overrides them.
``parameter_became_required`` (breaking) / ``parameter_became_optional``
    A kept parameter changed its ``required`` flag.
``parameter_removed``
    A parameter is gone; servers ignore what clients still send.
``request_property_required`` (breaking)
    A request body property was added as required or became required.
``request_property_added`` / ``request_property_removed``
    An optional request body property appeared, or a property is gone.
``response_property_removed`` (breaking) / ``response_property_added``
    A response body property disappeared or appeared.
``enum_narrowed`` (breaking) / ``enum_widened``
    A parameter or body schema ``enum`` lost or gained values, or was
    introduced or dropped.
``response_removed`` (breaking) / ``response_added``
    A response status code disappeared or appeared.

Body schemas are compared per media type present in both documents, and the
walk recurses into kept ``properties`` and ``items``.  ``$ref`` is not
resolved.  Changes are sorted by location, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_added_required",
        "parameter_became_required",
        "request_property_required",
        "response_property_removed",
        "enum_narrowed",
        "response_removed",
    }
)


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``location`` names where the change happened, such as
    ``/pets POST request application/json owner.name``.
    """

    location: str
    kind: str
    message: str
    breaking: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Return the effective parameters of an operation keyed by ``(in, name)``."""
    parameters: dict[tuple[str, str], Mapping] = {}
    for parameter in (*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())):
        if isinstance(parameter, Mapping) and "name" in parameter:
            parameters[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
    return parameters


def _body_schemas(body: Mapping) -> dict[str, Mapping]:
    """Return the schema of each media type in a request body or response."""
    content = _mapping(body.get("content"))
    return {str(media): _mapping(_mapping(entry).get("schema")) for media, entry in content.items()}


class _Differ:
    def __init__(self) -> None:
        self.changes: list[ApiChange] = []

    def add(self, kind: str, location: str, message: str) -> None:
        self.changes.append(ApiChange(location, kind, message, kind in BREAKING_KINDS))

    def compare_paths(self, base: Mapping, candidate: Mapping) -> None:
        base_paths = _mapping(base.get("paths"))
        candidate_paths = _mapping(candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.add("path_removed", path, f"path {path} was removed")
            elif path not in base_paths:
                self.add("path_added", path, f"path {path} was added")
            else:
                self.compare_path_item(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path_item(self, path: str, base: Mapping, candidate: Mapping) -> None:
        for method in HTTP_METHODS:
            location = f"{path} {method.upper()}"
            if method in base and method not in candidate:
                self.add("operation_removed", location, f"operation {location} was removed")
            elif method in candidate and method not in base:
                self.add("operation_added", location, f"operation {location} was added")
            elif method in base:
                base_operation = _mapping(base[method])
                candidate_operation = _mapping(candidate[method])
                self.compare_parameters(
                    location, _parameters(base, base_operation), _parameters(candidate, candidate_operation)
                )
                self.compare_request(location, base_operation, candidate_operation)
                self.compare_responses(location, base_operation, candidate_operation)

    def compare_parameters(
        self, operation: str, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            location = f"{operation} parameter {key[0]}:{key[1]}"
            if key not in candidate:
                self.add("parameter_removed", location, f"parameter {key[1]} was removed")
                continue
            now_required = bool(candidate[key].get("required"))
            if key not in base:
                if now_required:
                    self.add("parameter_added_required", location, f"required parameter {key[1]} was added")
                else:
                    self.add("parameter_added_optional", location, f"optional parameter {key[1]} was added")
                continue
            was_required = bool(base[key].get("required"))
            if now_required and not was_required:
                self.add("parameter_became_required", location, f"parameter {key[1]} is now required")
            elif was_required and not now_required:
                self.add("parameter_became_optional", location, f"parameter {key[1]} is no longer required")
            self.compare_schema(
                "request", location, _mapping(base[key].get("schema")), _mapping(candidate[key].get("schema"))
            )

    def compare_request(self, operation: str, base: Mapping, candidate: Mapping) -> None:
        base_schemas = _body_schemas(_mapping(base.get("requestBody")))
        candidate_schemas = _body_schemas(_mapping(candidate.get("requestBody")))
        for media in sorted(set(base_schemas) & set(candidate_schemas)):
            self.compare_schema(
                "request", f"{operation} request {media}", base_schemas[media], candidate_schemas[media]
            )

    def compare_responses(self, operation: str, base: Mapping, candidate: Mapping) -> None:
        # YAML loaders may parse status codes such as 200 as integers.
        base_responses = {str(code): _mapping(response) for code, response in _mapping(base.get("responses")).items()}
        candidate_responses = {
            str(code): _mapping(response) for code, response in _mapping(candidate.get("responses")).items()
        }
        for code in sorted(set(base_responses) | set(candidate_responses)):
            location = f"{operation} response {code}"
            if code not in candidate_responses:
                self.add("response_removed", location, f"response {code} was removed")
            elif code not in base_responses:
                self.add("response_added", location, f"response {code} was added")
            else:
                base_schemas = _body_schemas(base_responses[code])
                candidate_schemas = _body_schemas(candidate_responses[code])
                for media in sorted(set(base_schemas) & set(candidate_schemas)):
                    self.compare_schema(
                        "response", f"{location} {media}", base_schemas[media], candidate_schemas[media]
                    )

    def compare_schema(self, direction: str, location: str, base: Mapping, candidate: Mapping, field: str = "") -> None:
        where = f"{location} {field}" if field else location
        self.compare_enum(where, base, candidate)
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(set(base_properties) | set(candidate_properties)):
            child = f"{field}.{name}" if field else name
            child_location = f"{location} {child}"
            if name not in candidate_properties:
                self.add(f"{direction}_property_removed", child_location, f"{direction} property {child} was removed")
            elif direction == "request" and name in candidate_required and name not in base_required:
                state = "was added as required" if name not in base_properties else "is now required"
                self.add("request_property_required", child_location, f"request property {child} {state}")
            elif name not in base_properties:
                self.add(f"{direction}_property_added", child_location, f"{direction} property {child} was added")
            if name in base_properties and name in candidate_properties:
                self.compare_schema(
                    direction, location, _mapping(base_properties[name]), _mapping(candidate_properties[name]), child
                )
        if "items" in base and "items" in candidate:
            self.compare_schema(
                direction, location, _mapping(base["items"]), _mapping(candidate["items"]), f"{field}[]"
            )

    def compare_enum(self, location: str, base: Mapping, candidate: Mapping) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is None:
            self.add("enum_widened", location, "enum restriction was dropped")
            return
        if base_enum is None:
            self.add("enum_narrowed", location, "enum restriction was introduced")
            return
        base_values = {_canonical(value) for value in base_enum}
        candidate_values = {_canonical(value) for value in candidate_enum}
        if base_values - candidate_values:
            self.add("enum_narrowed", location, f"enum dropped {', '.join(sorted(base_values - candidate_values))}")
        if candidate_values - base_values:
            self.add("enum_widened", location, f"enum added {', '.join(sorted(candidate_values - base_values))}")


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` OpenAPI document.

    Args:
        base: The published document, parsed into a mapping.
        candidate: The proposed document, in the same form.

    Returns:
        A report whose ``changes`` are sorted by location, kind and message
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ()
    differ.compare_paths(base, candidate)
    return OpenApiDiffReport(tuple(sorted(differ.changes)))
