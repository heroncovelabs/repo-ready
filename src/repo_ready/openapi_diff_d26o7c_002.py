"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of the
base and candidate documents -- paths, HTTP methods, parameters, JSON request
bodies and response status codes with their schemas -- and returns a
:class:`OpenApiDiff` holding one :class:`Change` per difference plus a
``has_breaking_changes`` gate verdict.

Breaking changes (clients written against ``base`` may fail):

* a path (``endpoint_removed``) or method (``operation_removed``) is removed;
* a parameter is newly required (``required_parameter_added``,
  ``parameter_became_required``) or the request body becomes required;
* a request schema field is newly required (``required_request_field_added``,
  ``request_field_became_required``);
* a response status code (``response_status_removed``) or response property
  (``response_field_removed``) is removed, or a response property stops being
  required (``response_field_became_optional``);
* an enum loses values (``enum_narrowed``), a response enum gains values, or a
  schema ``type`` changes.

Additive changes -- new paths, methods, optional parameters, optional request
fields, response properties and status codes -- are non-breaking.

Schemas are compared recursively through object ``properties`` and array
``items``; local ``$ref`` pointers are resolved.  Changes are sorted by path,
method in :data:`HTTP_METHODS` order, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the changed element inside the operation, for example
    ``parameter.query.limit``, ``request.application/json.address.zip`` or
    ``response.200.application/json.items[].id``; it is empty for path- and
    operation-level changes.
    """

    kind: str
    severity: str
    path: str
    method: str
    location: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.is_breaking for change in self.changes)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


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


def _sort_key(change: Change) -> tuple:
    method_order = _METHOD_ORDER[change.method] if change.method else -1
    return (change.path, method_order, change.location, change.kind)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method = ""

    def add(self, kind: str, breaking: bool, location: str, message: str) -> None:
        severity = BREAKING if breaking else NON_BREAKING
        self.changes.append(Change(kind, severity, self.path, self.method, location, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path, self.method = path, ""
            if path not in candidate_paths:
                self.add("endpoint_removed", True, "", f"path {path} was removed")
            elif path not in base_paths:
                self.add("endpoint_added", False, "", f"path {path} was added")
            else:
                self.diff_path_item(
                    _mapping(_resolve(self.base, base_paths[path])),
                    _mapping(_resolve(self.candidate, candidate_paths[path])),
                )

    def diff_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method in base_item and method not in candidate_item:
                self.add("operation_removed", True, "", f"operation {route} was removed")
            elif method in candidate_item and method not in base_item:
                self.add("operation_added", False, "", f"operation {route} was added")
            elif method in base_item:
                base_operation = _mapping(base_item[method])
                candidate_operation = _mapping(candidate_item[method])
                self.diff_parameters(
                    self.parameters(self.base, base_item, base_operation),
                    self.parameters(self.candidate, candidate_item, candidate_operation),
                )
                self.diff_request_body(
                    base_operation.get("requestBody"), candidate_operation.get("requestBody")
                )
                self.diff_responses(
                    _mapping(base_operation.get("responses")),
                    _mapping(candidate_operation.get("responses")),
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_parameters) | set(candidate_parameters)):
            location, name = key
            where = f"parameter.{location}.{name}"
            label = f"{location} parameter {name!r}"
            base_parameter = base_parameters.get(key)
            candidate_parameter = candidate_parameters.get(key)
            if candidate_parameter is None:
                self.add("parameter_removed", False, where, f"{label} was removed")
                continue
            required = location == "path" or candidate_parameter.get("required") is True
            if base_parameter is None:
                if required:
                    self.add("required_parameter_added", True, where, f"{label} was added as required")
                else:
                    self.add("optional_parameter_added", False, where, f"{label} was added as optional")
                continue
            was_required = location == "path" or base_parameter.get("required") is True
            if required and not was_required:
                self.add("parameter_became_required", True, where, f"{label} became required")
            self.diff_schema(
                base_parameter.get("schema"), candidate_parameter.get("schema"), where, _REQUEST
            )

    def diff_request_body(self, base_body: object, candidate_body: object) -> None:
        base_body = _mapping(_resolve(self.base, base_body))
        candidate_body = _mapping(_resolve(self.candidate, candidate_body))
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.add("request_body_became_required", True, "request", "request body became required")
        self.diff_content(base_body, candidate_body, "request", _REQUEST)

    def diff_responses(self, base_responses: Mapping, candidate_responses: Mapping) -> None:
        base_codes = {str(code): response for code, response in base_responses.items()}
        candidate_codes = {str(code): response for code, response in candidate_responses.items()}
        for code in sorted(set(base_codes) | set(candidate_codes)):
            where = f"response.{code}"
            if code not in candidate_codes:
                self.add("response_status_removed", True, where, f"response {code} was removed")
            elif code not in base_codes:
                self.add("response_status_added", False, where, f"response {code} was added")
            else:
                self.diff_content(
                    _mapping(_resolve(self.base, base_codes[code])),
                    _mapping(_resolve(self.candidate, candidate_codes[code])),
                    where,
                    _RESPONSE,
                )

    def diff_content(self, base: Mapping, candidate: Mapping, where: str, direction: str) -> None:
        """Compare the schemas of media types present in both ``content`` maps."""
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) & set(candidate_content)):
            self.diff_schema(
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                f"{where}.{media_type}",
                direction,
            )

    def diff_schema(
        self,
        base_schema: object,
        candidate_schema: object,
        where: str,
        direction: str,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        base_schema = _resolve(self.base, base_schema)
        candidate_schema = _resolve(self.candidate, candidate_schema)
        if not isinstance(base_schema, Mapping) or not isinstance(candidate_schema, Mapping):
            return
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                "type_changed", True, where,
                f"{where} type changed from {base_type!r} to {candidate_type!r}",
            )
            return

        self.diff_enum(base_schema.get("enum"), candidate_schema.get("enum"), where, direction)
        self.diff_properties(base_schema, candidate_schema, where, direction, seen)
        if "items" in base_schema and "items" in candidate_schema:
            self.diff_schema(
                base_schema["items"], candidate_schema["items"], f"{where}[]", direction, seen
            )

    def diff_enum(self, base_enum: object, candidate_enum: object, where: str, direction: str) -> None:
        if not isinstance(base_enum, list) or not isinstance(candidate_enum, list):
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.add("enum_narrowed", True, where, f"{where} enum lost values {removed!r}")
        if added:
            self.add(
                "enum_widened", direction == _RESPONSE, where,
                f"{where} enum gained values {added!r}",
            )

    def diff_properties(
        self,
        base_schema: Mapping,
        candidate_schema: Mapping,
        where: str,
        direction: str,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        base_properties = _mapping(base_schema.get("properties"))
        candidate_properties = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(set(base_properties) | set(candidate_properties)):
            field = f"{where}.{name}"
            if name not in candidate_properties:
                self.add(
                    f"{direction}_field_removed", direction == _RESPONSE, field,
                    f"{direction} field {field} was removed",
                )
            elif name not in base_properties:
                if direction == _REQUEST and name in candidate_required:
                    self.add(
                        "required_request_field_added", True, field,
                        f"request field {field} was added as required",
                    )
                else:
                    self.add(
                        f"{direction}_field_added", False, field,
                        f"{direction} field {field} was added",
                    )
            else:
                if direction == _REQUEST and name in candidate_required - base_required:
                    self.add(
                        "request_field_became_required", True, field,
                        f"request field {field} became required",
                    )
                if direction == _RESPONSE and name in base_required - candidate_required:
                    self.add(
                        "response_field_became_optional", True, field,
                        f"response field {field} is no longer required",
                    )
                self.diff_schema(
                    base_properties[name], candidate_properties[name], field, direction, seen
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document, in the same form.

    Returns:
        An :class:`OpenApiDiff` whose changes are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
