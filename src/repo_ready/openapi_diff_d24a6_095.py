"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- and
returns a :class:`DiffReport` whose ``changes`` are :class:`Change` records
tagged :data:`BREAKING` or :data:`NON_BREAKING`.

Breaking changes:

* an endpoint (path) or operation (method) is removed;
* a request parameter or request body field becomes required, either by
  being added as required or by an optional one turning required;
* an enum loses values, or gains an enum constraint it did not have;
* a response status code or a response schema property is removed.

Non-breaking changes are the additive counterparts: new endpoints,
operations, optional parameters, optional request fields, response status
codes, response properties and enum values, plus removed request fields.

Schemas are compared recursively through ``properties`` and array
``items``; local ``$ref`` pointers (``#/components/...``) are resolved and
recursive schemas are visited once.  Request and response schemas are
compared per media type present in both documents.

Changes are sorted by path, method, location, kind, severity and message, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_EMPTY: Mapping = {}


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the element inside the operation, such as
    ``parameter.query.limit`` or ``requestBody[application/json].address.zip``,
    and is ``""`` for endpoint and operation changes.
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


@dataclass(frozen=True)
class DiffReport:
    """Sorted changes plus the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return DiffReport(tuple(sorted(differ.changes)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return _EMPTY, ref
        seen.add(ref)
        node = document
        for part in ref[2:].split("/"):
            node = _mapping(node).get(part.replace("~1", "/").replace("~0", "~"))
    return _mapping(node), ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._base = base
        self._candidate = candidate
        self.changes: list[Change] = []

    def _add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self._base.get("paths"))
        candidate_paths = _mapping(self._candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self._add(BREAKING, "endpoint_removed", path, "", "", f"endpoint {path} was removed")
            elif path not in base_paths:
                self._add(NON_BREAKING, "endpoint_added", path, "", "", f"endpoint {path} was added")
            else:
                self._compare_path_item(path, base_paths[path], candidate_paths[path])

    def _compare_path_item(self, path: str, base_item: object, candidate_item: object) -> None:
        base_item = _mapping(base_item)
        candidate_item = _mapping(candidate_item)
        for method in HTTP_METHODS:
            in_base = isinstance(base_item.get(method), Mapping)
            in_candidate = isinstance(candidate_item.get(method), Mapping)
            label = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self._add(BREAKING, "operation_removed", path, method, "", f"{label} was removed")
            elif in_candidate and not in_base:
                self._add(NON_BREAKING, "operation_added", path, method, "", f"{label} was added")
            elif in_base:
                self._compare_parameters(
                    path,
                    method,
                    self._parameters(self._base, base_item, method),
                    self._parameters(self._candidate, candidate_item, method),
                )
                self._compare_request_body(path, method, base_item[method], candidate_item[method])
                self._compare_responses(path, method, base_item[method], candidate_item[method])

    @staticmethod
    def _parameters(document: Mapping, item: Mapping, method: str) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        parameters: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), item[method].get("parameters")):
            for raw in source if isinstance(source, list) else ():
                parameter, _ = _resolve(document, raw)
                if isinstance(parameter.get("name"), str):
                    parameters[(str(parameter.get("in", "")), parameter["name"])] = parameter
        return parameters

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("required") is True or parameter.get("in") == "path"

    def _compare_parameters(
        self,
        path: str,
        method: str,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key, parameter in candidate_parameters.items():
            location = f"parameter.{key[0]}.{key[1]}"
            name = f"{key[0]} parameter {key[1]!r}"
            required = self._is_required(parameter)
            if key not in base_parameters:
                if required:
                    self._add(BREAKING, "required_parameter_added", path, method, location,
                              f"required {name} was added")
                else:
                    self._add(NON_BREAKING, "optional_parameter_added", path, method, location,
                              f"optional {name} was added")
                continue
            if required and not self._is_required(base_parameters[key]):
                self._add(BREAKING, "parameter_became_required", path, method, location,
                          f"{name} became required")
            self._compare_schema(
                path, method, location, "request",
                base_parameters[key].get("schema"), parameter.get("schema"), frozenset(),
            )

    def _compare_request_body(
        self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        base_body, _ = _resolve(self._base, base_operation.get("requestBody"))
        candidate_body, _ = _resolve(self._candidate, candidate_operation.get("requestBody"))
        self._compare_content(path, method, "requestBody", "request", base_body, candidate_body)

    def _compare_responses(
        self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        base_responses = {str(k): v for k, v in _mapping(base_operation.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_operation.get("responses")).items()
        }
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            location = f"responses.{status}"
            if status not in candidate_responses:
                self._add(BREAKING, "response_status_removed", path, method, location,
                          f"response status {status} was removed")
            elif status not in base_responses:
                self._add(NON_BREAKING, "response_status_added", path, method, location,
                          f"response status {status} was added")
            else:
                base_response, _ = _resolve(self._base, base_responses[status])
                candidate_response, _ = _resolve(self._candidate, candidate_responses[status])
                self._compare_content(
                    path, method, location, "response", base_response, candidate_response
                )

    def _compare_content(
        self,
        path: str,
        method: str,
        prefix: str,
        direction: str,
        base_holder: Mapping,
        candidate_holder: Mapping,
    ) -> None:
        base_content = _mapping(base_holder.get("content"))
        candidate_content = _mapping(candidate_holder.get("content"))
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self._compare_schema(
                path, method, f"{prefix}[{media_type}]", direction,
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                frozenset(),
            )

    def _compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_schema: object,
        candidate_schema: object,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base, base_ref = _resolve(self._base, base_schema)
        candidate, candidate_ref = _resolve(self._candidate, candidate_schema)
        if base_ref is not None or candidate_ref is not None:
            if (base_ref, candidate_ref) in seen:
                return
            seen = seen | {(base_ref, candidate_ref)}

        self._compare_enum(path, method, location, base.get("enum"), candidate.get("enum"))

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            field = f"{location}.{name}"
            if direction == "request":
                if name not in base_properties:
                    if name in candidate_required:
                        self._add(BREAKING, "request_field_required", path, method, field,
                                  f"required request field {field} was added")
                    else:
                        self._add(NON_BREAKING, "request_field_added", path, method, field,
                                  f"optional request field {field} was added")
                    continue
                if name not in candidate_properties:
                    self._add(NON_BREAKING, "request_field_removed", path, method, field,
                              f"request field {field} was removed")
                    continue
                if name in candidate_required and name not in base_required:
                    self._add(BREAKING, "request_field_became_required", path, method, field,
                              f"request field {field} became required")
            else:
                if name not in base_properties:
                    self._add(NON_BREAKING, "response_field_added", path, method, field,
                              f"response field {field} was added")
                    continue
                if name not in candidate_properties:
                    self._add(BREAKING, "response_field_removed", path, method, field,
                              f"response field {field} was removed")
                    continue
            self._compare_schema(
                path, method, field, direction,
                base_properties[name], candidate_properties[name], seen,
            )

        if "items" in base and "items" in candidate:
            self._compare_schema(
                path, method, f"{location}[]", direction, base["items"], candidate["items"], seen
            )

    def _compare_enum(
        self, path: str, method: str, location: str, base_enum: object, candidate_enum: object
    ) -> None:
        if not isinstance(candidate_enum, list):
            return
        if not isinstance(base_enum, list):
            self._add(BREAKING, "enum_narrowed", path, method, location,
                      f"enum constraint was added to {location}")
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self._add(BREAKING, "enum_narrowed", path, method, location,
                      f"enum values {removed!r} were removed from {location}")
        if added:
            self._add(NON_BREAKING, "enum_widened", path, method, location,
                      f"enum values {added!r} were added to {location}")
