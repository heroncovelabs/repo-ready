"""Compare two OpenAPI 3.x documents and classify the changes between them.

Pure standard library.  :func:`compare_openapi` walks a subset of the
specification shared by the ``base`` and ``candidate`` documents (paths, HTTP
methods, parameters, request body schemas and responses) and returns an
:class:`OpenApiDiff` holding one :class:`OpenApiChange` per difference found.

Breaking changes:

``path_removed`` / ``operation_removed``
    A path, or an HTTP method of a kept path, that ``candidate`` dropped.
``required_parameter_added``
    A parameter that is required now and was not before: new, or made
    required.  Parameters are identified by ``in`` and ``name``; path-level
    parameters apply to every operation and path parameters are always
    required.
``required_request_field_added``
    A request body property that is required now and was not before.
``enum_value_removed``
    A value dropped from the ``enum`` of a request body or parameter schema.
``response_status_removed``
    A response status code that an operation no longer declares.
``response_property_removed``
    A property that a response body schema no longer declares.

Non-breaking changes: ``path_added``, ``operation_added``,
``optional_parameter_added``, ``optional_request_field_added``,
``enum_value_added``, ``response_status_added`` and
``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``,
per media type present in both documents.  Local ``$ref`` pointers are
resolved; a recursive schema is compared once per reference cycle.  Schema
composition keywords (``allOf``, ``oneOf``, ``anyOf``) are not inspected.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "required_request_field_added",
        "enum_value_removed",
        "response_status_removed",
        "response_property_removed",
    }
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element within the operation, such as
    ``parameters[query:limit]``, ``requestBody[application/json].address.zip``
    or ``responses[200][application/json].items[].id``; it is empty for path
    and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object, label: str) -> tuple[Mapping, tuple[str, ...]]:
    """Follow local ``$ref`` pointers from ``node``; return it and the refs followed."""
    refs: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in refs:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        refs.append(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node), tuple(refs)


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, location: str, detail: str) -> None:
        route = self.path if self.method is None else f"{self.method.upper()} {self.path}"
        self.changes.append(
            OpenApiChange(kind, kind in BREAKING_KINDS, self.path, self.method, location,
                          f"{route}: {detail}")
        )

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            self.path, self.method = path, None
            if path not in candidate_paths:
                self.add("path_removed", "", "path was removed")
            elif path not in base_paths:
                self.add("path_added", "", "path was added")
            else:
                self.compare_path_item(_mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            if method not in base_item and method not in candidate_item:
                continue
            self.method = method
            if method not in candidate_item:
                self.add("operation_removed", "", "operation was removed")
            elif method not in base_item:
                self.add("operation_added", "", "operation was added")
            else:
                self.compare_parameters(
                    self.parameters(self.base, base_item, method),
                    self.parameters(self.candidate, candidate_item, method),
                )
                base_operation = _mapping(base_item[method])
                candidate_operation = _mapping(candidate_item[method])
                self.compare_request_body(base_operation, candidate_operation)
                self.compare_responses(base_operation, candidate_operation)

    def parameters(
        self, document: Mapping, item: Mapping, method: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each parameter of ``method``, operation-level winning."""
        result: dict[tuple[str, str], Mapping] = {}
        shared = item.get("parameters") or []
        own = _mapping(item[method]).get("parameters") or []
        for entry in [*shared, *own]:
            parameter, _ = _resolve(document, entry, f"{self.path} {method} parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{self.path} {method}: parameter needs string 'name' and 'in'")
            result[(location, name)] = parameter
        return result

    def compare_parameters(
        self,
        base_parameters: dict[tuple[str, str], Mapping],
        candidate_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        for key, parameter in candidate_parameters.items():
            location, name = key
            target = f"parameters[{location}:{name}]"
            required = location == "path" or parameter.get("required") is True
            previous = base_parameters.get(key)
            was_required = previous is not None and (
                location == "path" or previous.get("required") is True
            )
            if required and not was_required:
                self.add("required_parameter_added", target,
                         f"{location} parameter {name!r} is now required")
            elif previous is None:
                self.add("optional_parameter_added", target,
                         f"optional {location} parameter {name!r} was added")
            if previous is not None:
                self.compare_schema(previous.get("schema"), parameter.get("schema"),
                                    target, request=True)

    def compare_request_body(self, base_operation: Mapping, candidate_operation: Mapping) -> None:
        base_body, _ = _resolve(self.base, base_operation.get("requestBody"), self.path)
        candidate_body, _ = _resolve(self.candidate, candidate_operation.get("requestBody"), self.path)
        self.compare_content(base_body, candidate_body, "requestBody", request=True)

    def compare_responses(self, base_operation: Mapping, candidate_operation: Mapping) -> None:
        base_responses = {str(k): v for k, v in _mapping(base_operation.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_operation.get("responses")).items()
        }
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            target = f"responses[{status}]"
            if status not in candidate_responses:
                self.add("response_status_removed", target, f"response {status} was removed")
            elif status not in base_responses:
                self.add("response_status_added", target, f"response {status} was added")
            else:
                base_response, _ = _resolve(self.base, base_responses[status], self.path)
                candidate_response, _ = _resolve(
                    self.candidate, candidate_responses[status], self.path
                )
                self.compare_content(base_response, candidate_response, target, request=False)

    def compare_content(self, base: Mapping, candidate: Mapping, target: str, request: bool) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self.compare_schema(
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                f"{target}[{media_type}]",
                request,
            )

    def compare_schema(
        self,
        base_node: object,
        candidate_node: object,
        target: str,
        request: bool,
        seen: frozenset[str] = frozenset(),
    ) -> None:
        base_schema, base_refs = _resolve(self.base, base_node, f"{self.path} {target}")
        candidate_schema, candidate_refs = _resolve(
            self.candidate, candidate_node, f"{self.path} {target}"
        )
        refs = {f"base{ref}" for ref in base_refs} | {f"candidate{ref}" for ref in candidate_refs}
        if refs and refs <= seen:
            return  # Recursive schema: this pair is already being compared further up.
        seen = seen | refs

        if request:
            self.compare_enum(base_schema, candidate_schema, target)

        base_properties = _mapping(base_schema.get("properties"))
        candidate_properties = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or [])
        candidate_required = set(candidate_schema.get("required") or [])
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            field = f"{target}.{name}"
            if request:
                if name in candidate_required and (
                    name not in base_properties or name not in base_required
                ):
                    self.add("required_request_field_added", field,
                             f"request field {field!r} is now required")
                elif name not in base_properties and name in candidate_properties:
                    self.add("optional_request_field_added", field,
                             f"optional request field {field!r} was added")
            elif name not in candidate_properties:
                self.add("response_property_removed", field,
                         f"response property {field!r} was removed")
            elif name not in base_properties:
                self.add("response_property_added", field,
                         f"response property {field!r} was added")
            if name in base_properties and name in candidate_properties:
                self.compare_schema(base_properties[name], candidate_properties[name],
                                    field, request, seen)

        if "items" in base_schema and "items" in candidate_schema:
            self.compare_schema(base_schema["items"], candidate_schema["items"],
                                f"{target}[]", request, seen)

    def compare_enum(self, base_schema: Mapping, candidate_schema: Mapping, target: str) -> None:
        if "enum" not in base_schema or "enum" not in candidate_schema:
            return
        base_values = list(base_schema["enum"])
        candidate_values = list(candidate_schema["enum"])
        for value in sorted((v for v in base_values if v not in candidate_values), key=repr):
            self.add("enum_value_removed", target, f"enum value {value!r} of {target!r} was removed")
        for value in sorted((v for v in candidate_values if v not in base_values), key=repr):
            self.add("enum_value_added", target, f"enum value {value!r} of {target!r} was added")


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document, in the same form.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a parameter lacks a string ``name`` or ``in``, or a
            ``$ref`` is not local, cannot be resolved, or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=_sort_key)))
