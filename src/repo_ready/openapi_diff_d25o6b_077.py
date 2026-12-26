"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` takes a base and a candidate
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` of :class:`ApiChange` records plus a
``has_breaking_changes`` gate verdict.

The comparison covers a subset of the specification:

* Operations, keyed by path and HTTP method.  A removed operation is
  ``endpoint_removed`` (breaking); a new one is ``endpoint_added``.
* Parameters, keyed by ``in`` and ``name``, with path-level parameters
  merged under operation-level ones.  Removing a parameter, adding a
  required one or making one required is breaking.  Path parameters always
  count as required.
* The request body: becoming required is breaking, and the schemas of media
  types present on both sides are compared as *request* schemas.
* Responses, keyed by status code.  A removed status code is breaking; the
  schemas of shared media types are compared as *response* schemas.

Schema comparison recurses into ``properties`` and ``items``:

* ``property_removed`` is always breaking.
* A new property is ``required_property_added`` (breaking) when a request
  schema also requires it, and ``property_added`` (non-breaking) otherwise.
* ``property_became_required`` breaks requests; ``property_became_optional``
  breaks responses, since clients may no longer receive the field.
* ``enum_narrowed`` is always breaking; ``enum_widened`` breaks responses,
  since clients may receive values they do not know.
* ``type_changed`` is always breaking.

A media type removed from a request body or response is breaking.
``$ref`` and the combinators (``allOf``, ``oneOf``, ...) are not resolved.

Each change's ``location`` is a JSON Pointer fragment relative to the
operation, such as ``requestBody/content/application~1json/schema/properties/name``
or ``parameters/query/limit``; it is empty for whole-endpoint changes.
Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of an OpenAPI path item, in sorted order.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents."""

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

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _child(location: str, *tokens: str) -> str:
    parts = [location] if location else []
    parts.extend(str(token).replace("~", "~0").replace("/", "~1") for token in tokens)
    return "/".join(parts)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parameters(path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    merged: dict[tuple[str, str], Mapping] = {}
    for source in (path_item.get("parameters"), operation.get("parameters")):
        for parameter in source or ():
            if isinstance(parameter, Mapping) and "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
    return merged


def _operations(spec: Mapping) -> dict[tuple[str, str], tuple[Mapping, dict[tuple[str, str], Mapping]]]:
    operations = {}
    for path, path_item in _mapping(spec.get("paths")).items():
        path_item = _mapping(path_item)
        for method in HTTP_METHODS:
            operation = path_item.get(method)
            if isinstance(operation, Mapping):
                operations[(str(path), method)] = (operation, _parameters(path_item, operation))
    return operations


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


def _content(container: Mapping) -> dict[str, object]:
    return {
        str(media_type): _mapping(entry).get("schema")
        for media_type, entry in _mapping(container.get("content")).items()
    }


class _OperationDiff:
    def __init__(self, path: str, method: str) -> None:
        self.path = path
        self.method = method
        self.changes: list[ApiChange] = []

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        where = f"{self.method.upper()} {self.path}"
        if location:
            where += f" {location}"
        self.changes.append(ApiChange(self.path, self.method, location, kind, breaking, f"{where}: {message}"))

    def compare(self, base: tuple, candidate: tuple) -> None:
        (base_operation, base_parameters), (candidate_operation, candidate_parameters) = base, candidate
        self.compare_parameters(base_parameters, candidate_parameters)
        self.compare_request_body(
            _mapping(base_operation.get("requestBody")), _mapping(candidate_operation.get("requestBody"))
        )
        self.compare_responses(
            _mapping(base_operation.get("responses")), _mapping(candidate_operation.get("responses"))
        )

    def compare_parameters(self, base: dict, candidate: dict) -> None:
        for key in sorted(base.keys() - candidate.keys()):
            self.add(_child("parameters", *key), "parameter_removed", True, "parameter was removed")
        for key in sorted(candidate.keys() - base.keys()):
            if _is_required(candidate[key]):
                self.add(_child("parameters", *key), "required_parameter_added", True, "required parameter was added")
            else:
                self.add(_child("parameters", *key), "optional_parameter_added", False, "optional parameter was added")
        for key in sorted(base.keys() & candidate.keys()):
            location = _child("parameters", *key)
            was_required, is_required = _is_required(base[key]), _is_required(candidate[key])
            if is_required and not was_required:
                self.add(location, "parameter_became_required", True, "parameter is now required")
            elif was_required and not is_required:
                self.add(location, "parameter_became_optional", False, "parameter is no longer required")
            self.compare_schema(base[key].get("schema"), candidate[key].get("schema"), _child(location, "schema"), True)

    def compare_request_body(self, base: Mapping, candidate: Mapping) -> None:
        was_required, is_required = base.get("required") is True, candidate.get("required") is True
        if is_required and not was_required:
            self.add("requestBody", "request_body_became_required", True, "request body is now required")
        elif was_required and not is_required:
            self.add("requestBody", "request_body_became_optional", False, "request body is no longer required")
        self.compare_content(base, candidate, "requestBody", True)

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        base_codes = {str(code): _mapping(response) for code, response in base.items()}
        candidate_codes = {str(code): _mapping(response) for code, response in candidate.items()}
        for code in sorted(base_codes.keys() - candidate_codes.keys()):
            self.add(_child("responses", code), "response_removed", True, f"response {code} was removed")
        for code in sorted(candidate_codes.keys() - base_codes.keys()):
            self.add(_child("responses", code), "response_added", False, f"response {code} was added")
        for code in sorted(base_codes.keys() & candidate_codes.keys()):
            self.compare_content(base_codes[code], candidate_codes[code], _child("responses", code), False)

    def compare_content(self, base: Mapping, candidate: Mapping, location: str, is_request: bool) -> None:
        base_content, candidate_content = _content(base), _content(candidate)
        for media_type in sorted(base_content.keys() - candidate_content.keys()):
            self.add(_child(location, "content", media_type), "media_type_removed", True, "media type was removed")
        for media_type in sorted(candidate_content.keys() - base_content.keys()):
            self.add(_child(location, "content", media_type), "media_type_added", False, "media type was added")
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self.compare_schema(
                base_content[media_type],
                candidate_content[media_type],
                _child(location, "content", media_type, "schema"),
                is_request,
            )

    def compare_schema(self, base: object, candidate: object, location: str, is_request: bool) -> None:
        if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
            return
        base_type, candidate_type = base.get("type"), candidate.get("type")
        if _canonical(base_type) != _canonical(candidate_type):
            self.add(location, "type_changed", True, f"type changed from {base_type!r} to {candidate_type!r}")
            return
        self.compare_enum(base, candidate, location, is_request)
        self.compare_properties(base, candidate, location, is_request)
        self.compare_schema(base.get("items"), candidate.get("items"), _child(location, "items"), is_request)

    def compare_enum(self, base: Mapping, candidate: Mapping, location: str, is_request: bool) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        base_values = None if base_enum is None else {_canonical(value) for value in base_enum}
        candidate_values = None if candidate_enum is None else {_canonical(value) for value in candidate_enum}
        if candidate_values is not None and (base_values is None or base_values - candidate_values):
            dropped = "" if base_values is None else f" (dropped {', '.join(sorted(base_values - candidate_values))})"
            self.add(location, "enum_narrowed", True, f"enum was narrowed{dropped}")
        if base_values is not None and (candidate_values is None or candidate_values - base_values):
            added = "" if candidate_values is None else f" (added {', '.join(sorted(candidate_values - base_values))})"
            self.add(location, "enum_widened", not is_request, f"enum was widened{added}")

    def compare_properties(self, base: Mapping, candidate: Mapping, location: str, is_request: bool) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())

        for name in sorted(base_properties.keys() - candidate_properties.keys()):
            self.add(_child(location, "properties", name), "property_removed", True, "property was removed")
        for name in sorted(candidate_properties.keys() - base_properties.keys()):
            property_location = _child(location, "properties", name)
            if is_request and name in candidate_required:
                self.add(property_location, "required_property_added", True, "required property was added")
            else:
                self.add(property_location, "property_added", False, "property was added")
        for name in sorted(base_properties.keys() & candidate_properties.keys()):
            property_location = _child(location, "properties", name)
            was_required, is_required = name in base_required, name in candidate_required
            if is_required and not was_required:
                self.add(property_location, "property_became_required", is_request, "property is now required")
            elif was_required and not is_required:
                self.add(property_location, "property_became_optional", not is_request, "property is no longer required")
            self.compare_schema(base_properties[name], candidate_properties[name], property_location, is_request)


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document, as a mapping.
        candidate: The proposed OpenAPI 3.x document, as a mapping.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    base_operations, candidate_operations = _operations(base), _operations(candidate)
    changes: list[ApiChange] = []
    for path, method in base_operations.keys() - candidate_operations.keys():
        diff = _OperationDiff(path, method)
        diff.add("", "endpoint_removed", True, "endpoint was removed")
        changes.extend(diff.changes)
    for path, method in candidate_operations.keys() - base_operations.keys():
        diff = _OperationDiff(path, method)
        diff.add("", "endpoint_added", False, "endpoint was added")
        changes.extend(diff.changes)
    for key in base_operations.keys() & candidate_operations.keys():
        diff = _OperationDiff(*key)
        diff.compare(base_operations[key], candidate_operations[key])
        changes.extend(diff.changes)
    return OpenApiDiffReport(tuple(sorted(changes, key=_sort_key)))
