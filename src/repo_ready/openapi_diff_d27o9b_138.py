"""Compare two OpenAPI 3.x documents and classify the changes between them.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
base and a candidate document -- paths, HTTP methods, parameters, JSON-like
request body schemas and response status codes with their schemas -- and
returns a :class:`DiffResult` holding sorted :class:`Change` records and a
``has_breaking_changes`` verdict suitable for a CI gate.

Breaking changes:

* a removed path or operation (``endpoint_removed``, ``operation_removed``);
* a parameter that is newly required (``required_parameter_added``);
* a request body that became required (``request_body_required``);
* a request field that is newly required or was removed
  (``request_field_required``, ``request_field_removed``);
* an enum that lost values (``enum_narrowed``);
* a schema whose ``type`` changed (``type_changed``);
* a removed response status code or response property
  (``response_removed``, ``response_property_removed``).

Non-breaking changes are the additive counterparts: added paths, operations,
optional parameters, optional request fields, response codes, response
properties and enum values.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive
schemas are compared once per pair of definitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` points inside the operation, for example
    ``parameters/query/limit``, ``requestBody/application/json#/address/zip``
    or ``responses/200/application/json#/items/[]/id``; it is ``""`` when the
    change concerns the whole path or operation.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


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


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required."""
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = location == "path" or parameter.get("required") is True
    return result


def _media_schemas(document: Mapping, container: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, container)).get("content"))
    return {media: _mapping(body).get("schema") for media, body in content.items()}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(self.path, self.method, location, kind, severity, message))

    def run(self) -> DiffResult:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            self.path, self.method = path, ""
            if path not in candidate_paths:
                self.add("", "endpoint_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                self.add("", "endpoint_added", NON_BREAKING, f"path {path} was added")
            else:
                self.compare_path(_mapping(base_paths[path]), _mapping(candidate_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def compare_path(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method in base_item and method not in candidate_item:
                self.add("", "operation_removed", BREAKING, f"operation {route} was removed")
            elif method in candidate_item and method not in base_item:
                self.add("", "operation_added", NON_BREAKING, f"operation {route} was added")
            elif method in base_item:
                base_op = _mapping(base_item[method])
                candidate_op = _mapping(candidate_item[method])
                self.compare_parameters(
                    _parameters(self.base, base_item, base_op),
                    _parameters(self.candidate, candidate_item, candidate_op),
                )
                self.compare_request_body(base_op.get("requestBody"), candidate_op.get("requestBody"))
                self.compare_responses(
                    _mapping(base_op.get("responses")), _mapping(candidate_op.get("responses"))
                )

    def compare_parameters(
        self, base: dict[tuple[str, str], bool], candidate: dict[tuple[str, str], bool]
    ) -> None:
        for (where, name), required in candidate.items():
            location = f"parameters/{where}/{name}"
            if (where, name) not in base:
                if required:
                    self.add(location, "required_parameter_added", BREAKING,
                             f"new required {where} parameter {name!r}")
                else:
                    self.add(location, "optional_parameter_added", NON_BREAKING,
                             f"new optional {where} parameter {name!r}")
            elif required and not base[(where, name)]:
                self.add(location, "required_parameter_added", BREAKING,
                         f"{where} parameter {name!r} became required")

    def compare_request_body(self, base_body: object, candidate_body: object) -> None:
        base_required = _mapping(_resolve(self.base, base_body)).get("required") is True
        candidate_required = _mapping(_resolve(self.candidate, candidate_body)).get("required") is True
        if candidate_required and not base_required:
            self.add("requestBody", "request_body_required", BREAKING, "request body became required")
        base_media = _media_schemas(self.base, base_body)
        candidate_media = _media_schemas(self.candidate, candidate_body)
        for media in sorted(base_media.keys() & candidate_media.keys()):
            self.compare_schema(
                f"requestBody/{media}#", base_media[media], candidate_media[media], True, set()
            )

    def compare_responses(self, base: Mapping, candidate: Mapping) -> None:
        # Status codes may be written as integers when a document comes from YAML.
        base = {str(status): response for status, response in base.items()}
        candidate = {str(status): response for status, response in candidate.items()}
        for status in sorted(base.keys() | candidate.keys()):
            location = f"responses/{status}"
            base_response = base.get(status)
            candidate_response = candidate.get(status)
            if candidate_response is None:
                self.add(location, "response_removed", BREAKING, f"response {status} was removed")
            elif base_response is None:
                self.add(location, "response_added", NON_BREAKING, f"response {status} was added")
            else:
                base_media = _media_schemas(self.base, base_response)
                candidate_media = _media_schemas(self.candidate, candidate_response)
                for media in sorted(base_media.keys() & candidate_media.keys()):
                    self.compare_schema(
                        f"{location}/{media}#", base_media[media], candidate_media[media],
                        False, set(),
                    )

    def compare_schema(
        self,
        location: str,
        base_node: object,
        candidate_node: object,
        is_request: bool,
        seen: set[tuple[int, int]],
    ) -> None:
        base = _mapping(_resolve(self.base, base_node))
        candidate = _mapping(_resolve(self.candidate, candidate_node))
        if (id(base), id(candidate)) in seen:
            return
        seen = seen | {(id(base), id(candidate))}

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(location, "type_changed", BREAKING,
                     f"type changed from {base['type']!r} to {candidate['type']!r}")
            return

        if isinstance(base.get("enum"), list) and isinstance(candidate.get("enum"), list):
            removed = [value for value in base["enum"] if value not in candidate["enum"]]
            added = [value for value in candidate["enum"] if value not in base["enum"]]
            if removed:
                self.add(location, "enum_narrowed", BREAKING, f"enum values removed: {removed!r}")
            if added:
                self.add(location, "enum_widened", NON_BREAKING, f"enum values added: {added!r}")

        self.compare_properties(location, base, candidate, is_request, seen)
        if "items" in base and "items" in candidate:
            self.compare_schema(f"{location}/[]", base["items"], candidate["items"], is_request, seen)

    def compare_properties(
        self,
        location: str,
        base: Mapping,
        candidate: Mapping,
        is_request: bool,
        seen: set[tuple[int, int]],
    ) -> None:
        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{location}/{name}"
            if name not in candidate_props:
                if is_request:
                    self.add(field, "request_field_removed", BREAKING,
                             f"request field {name!r} was removed")
                else:
                    self.add(field, "response_property_removed", BREAKING,
                             f"response property {name!r} was removed")
            elif is_request and name in candidate_required and name not in base_required:
                detail = "new required" if name not in base_props else "now required"
                self.add(field, "request_field_required", BREAKING,
                         f"request field {name!r} is {detail}")
            elif name not in base_props:
                if is_request:
                    self.add(field, "request_field_added", NON_BREAKING,
                             f"optional request field {name!r} was added")
                else:
                    self.add(field, "response_property_added", NON_BREAKING,
                             f"response property {name!r} was added")
            if name in base_props and name in candidate_props:
                self.compare_schema(field, base_props[name], candidate_props[name], is_request, seen)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the classified changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location, kind, severity and message, so the result depends only on
        the documents' contents.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
