"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents -- paths, HTTP methods, parameters, request body schemas
and response status codes with their schemas -- and returns a
:class:`DiffReport` holding sorted :class:`ApiChange` records and a
``has_breaking_changes`` gate verdict.

Breaking changes:

* a removed path (``endpoint_removed``) or method (``operation_removed``);
* a parameter that is newly required (``required_parameter_added``,
  ``parameter_became_required``);
* a request schema property that is newly required
  (``required_property_added``, ``property_became_required``);
* a removed response status code (``response_removed``) or media type
  (``media_type_removed``);
* a removed response property (``property_removed``) or a response property
  that is no longer required (``property_became_optional``);
* a changed schema ``type`` (``type_changed``);
* an enum that accepts fewer values in a request or parameter
  (``enum_narrowed``), or returns more values in a response
  (``enum_widened``).

Everything else that is detected -- additions of paths, methods, optional
parameters, optional request properties, response properties, status codes
and media types, and the relaxations opposite to the above -- is reported
as non-breaking.

Schemas are compared recursively through ``properties`` and array
``items``, so changes in nested objects are reported with a dotted field
path such as ``address.zip`` or ``tags[].name``.  Local ``$ref`` pointers
are resolved; recursive schemas are compared once per pair of references.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "DiffReport", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the part of the operation that changed, such as
    ``parameter query.limit``, ``request application/json`` or
    ``response 200 application/json``.  ``field`` is the dotted schema path
    inside that location, empty when the change is not inside a schema.
    """

    path: str
    method: str
    location: str
    field: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, sorted by their fields in order."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _as_mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _responses(operation: object) -> dict[str, object]:
    """Map each status code of ``operation`` as a string (YAML may load ints)."""
    responses = _as_mapping(_as_mapping(operation).get("responses"))
    return {str(status): response for status, response in responses.items()}


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in enum}


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._base = base
        self._candidate = candidate
        self.changes: list[ApiChange] = []

    def _add(
        self, path: str, method: str, location: str, field: str,
        kind: str, breaking: bool, message: str,
    ) -> None:
        self.changes.append(ApiChange(path, method, location, field, kind, breaking, message))

    @staticmethod
    def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
        """Follow local ``$ref`` pointers; return the target and the last ref."""
        ref = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return {}, ref
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                node = _as_mapping(node).get(token)
        return _as_mapping(node), ref

    def compare(self) -> None:
        base_paths = _as_mapping(self._base.get("paths"))
        candidate_paths = _as_mapping(self._candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self._add(path, "", "", "", "endpoint_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self._add(path, "", "", "", "endpoint_added", False, f"path {path} was added")
            else:
                self._compare_path(path, base_paths[path], candidate_paths[path])

    def _compare_path(self, path: str, base_item: object, candidate_item: object) -> None:
        base_item = self._resolve(self._base, base_item)[0]
        candidate_item = self._resolve(self._candidate, candidate_item)[0]
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self._add(path, method, "", "", "operation_removed", True,
                          f"operation {route} was removed")
            elif method in candidate_item and method not in base_item:
                self._add(path, method, "", "", "operation_added", False,
                          f"operation {route} was added")
            elif method in base_item:
                self._compare_parameters(path, method, base_item, candidate_item)
                self._compare_request_body(path, method, base_item[method], candidate_item[method])
                self._compare_responses(path, method, base_item[method], candidate_item[method])

    def _parameters(self, document: Mapping, item: Mapping, method: str) -> dict[str, Mapping]:
        """Map ``"<in>.<name>"`` to each effective parameter of an operation."""
        operation = _as_mapping(item.get(method))
        result: dict[str, Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = self._resolve(document, entry)[0]
                result[f"{parameter.get('in')}.{parameter.get('name')}"] = parameter
        return result

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _compare_parameters(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_params = self._parameters(self._base, base_item, method)
        candidate_params = self._parameters(self._candidate, candidate_item, method)
        for key in sorted(base_params.keys() | candidate_params.keys()):
            location = f"parameter {key}"
            if key not in candidate_params:
                self._add(path, method, location, "", "parameter_removed", False,
                          f"parameter {key} was removed")
                continue
            required = self._is_required(candidate_params[key])
            if key not in base_params:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                self._add(path, method, location, "", kind, required,
                          f"parameter {key} was added")
                continue
            was_required = self._is_required(base_params[key])
            if required and not was_required:
                self._add(path, method, location, "", "parameter_became_required", True,
                          f"parameter {key} is now required")
            elif was_required and not required:
                self._add(path, method, location, "", "parameter_became_optional", False,
                          f"parameter {key} is now optional")
            self._compare_schema(
                path, method, location, "", _REQUEST,
                base_params[key].get("schema"), candidate_params[key].get("schema"), frozenset(),
            )

    def _compare_content(
        self, path: str, method: str, prefix: str, direction: str,
        base_content: Mapping, candidate_content: Mapping,
    ) -> None:
        for media_type in sorted(base_content.keys() | candidate_content.keys()):
            location = f"{prefix} {media_type}"
            if media_type not in candidate_content:
                self._add(path, method, location, "", "media_type_removed", True,
                          f"{location} was removed")
            elif media_type not in base_content:
                self._add(path, method, location, "", "media_type_added", False,
                          f"{location} was added")
            else:
                self._compare_schema(
                    path, method, location, "", direction,
                    _as_mapping(base_content[media_type]).get("schema"),
                    _as_mapping(candidate_content[media_type]).get("schema"),
                    frozenset(),
                )

    def _compare_request_body(
        self, path: str, method: str, base_operation: object, candidate_operation: object
    ) -> None:
        base_body = self._resolve(self._base, _as_mapping(base_operation).get("requestBody"))[0]
        candidate_body = self._resolve(
            self._candidate, _as_mapping(candidate_operation).get("requestBody")
        )[0]
        self._compare_content(
            path, method, "request", _REQUEST,
            _as_mapping(base_body.get("content")), _as_mapping(candidate_body.get("content")),
        )

    def _compare_responses(
        self, path: str, method: str, base_operation: object, candidate_operation: object
    ) -> None:
        base_responses = _responses(base_operation)
        candidate_responses = _responses(candidate_operation)
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            location = f"response {status}"
            if status not in candidate_responses:
                self._add(path, method, location, "", "response_removed", True,
                          f"response {status} was removed")
            elif status not in base_responses:
                self._add(path, method, location, "", "response_added", False,
                          f"response {status} was added")
            else:
                base_response = self._resolve(self._base, base_responses[status])[0]
                candidate_response = self._resolve(self._candidate, candidate_responses[status])[0]
                self._compare_content(
                    path, method, location, _RESPONSE,
                    _as_mapping(base_response.get("content")),
                    _as_mapping(candidate_response.get("content")),
                )

    def _compare_schema(
        self, path: str, method: str, location: str, field: str, direction: str,
        base_node: object, candidate_node: object, active: frozenset,
    ) -> None:
        base, base_ref = self._resolve(self._base, base_node)
        candidate, candidate_ref = self._resolve(self._candidate, candidate_node)
        refs = (base_ref, candidate_ref)
        if refs != (None, None):
            if refs in active:
                return
            active = active | {refs}
        label = f"{location} field {field}" if field else location

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self._add(path, method, location, field, "type_changed", True,
                      f"{label} type changed from {base['type']!r} to {candidate['type']!r}")

        self._compare_enum(path, method, location, field, direction, label, base, candidate)
        self._compare_properties(path, method, location, field, direction, base, candidate, active)

        if "items" in base and "items" in candidate:
            self._compare_schema(
                path, method, location, f"{field}[]", direction,
                base["items"], candidate["items"], active,
            )

    def _compare_enum(
        self, path: str, method: str, location: str, field: str, direction: str,
        label: str, base: Mapping, candidate: Mapping,
    ) -> None:
        base_enum = _enum_values(base)
        candidate_enum = _enum_values(candidate)
        if base_enum is None or candidate_enum is None:
            return
        removed = sorted(base_enum.keys() - candidate_enum.keys())
        added = sorted(candidate_enum.keys() - base_enum.keys())
        if removed:
            self._add(path, method, location, field, "enum_narrowed", direction == _REQUEST,
                      f"{label} enum no longer allows {', '.join(removed)}")
        if added:
            self._add(path, method, location, field, "enum_widened", direction == _RESPONSE,
                      f"{label} enum now allows {', '.join(added)}")

    def _compare_properties(
        self, path: str, method: str, location: str, field: str, direction: str,
        base: Mapping, candidate: Mapping, active: frozenset,
    ) -> None:
        base_props = _as_mapping(base.get("properties"))
        candidate_props = _as_mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        is_request = direction == _REQUEST

        for name in sorted(base_props.keys() | candidate_props.keys()):
            child = f"{field}.{name}" if field else name
            label = f"{location} field {child}"
            if name not in candidate_props:
                self._add(path, method, location, child, "property_removed", not is_request,
                          f"{label} was removed")
                continue
            if name not in base_props:
                required = name in candidate_required
                if is_request and required:
                    self._add(path, method, location, child, "required_property_added", True,
                              f"{label} was added as required")
                else:
                    kind = "optional_property_added" if is_request else "property_added"
                    self._add(path, method, location, child, kind, False, f"{label} was added")
                continue
            if name in candidate_required and name not in base_required:
                self._add(path, method, location, child, "property_became_required", is_request,
                          f"{label} is now required")
            elif name in base_required and name not in candidate_required:
                self._add(path, method, location, child, "property_became_optional",
                          not is_request, f"{label} is now optional")
            self._compare_schema(
                path, method, location, child, direction,
                base_props[name], candidate_props[name], active,
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The current document, as returned by :func:`json.loads`.
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose changes are sorted by path, method,
        location, field, kind, verdict and message, so the result depends
        only on the documents' contents.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return DiffReport(tuple(sorted(comparator.changes)))
