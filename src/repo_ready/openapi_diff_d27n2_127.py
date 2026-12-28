"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` document, both mappings as returned by :func:`json.loads`,
and returns an :class:`OpenApiDiff` holding one :class:`ApiChange` per
difference plus a ``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* paths and their HTTP methods: removing one is breaking, adding one is not;
* parameters, identified by location (``in``) and name, merged from the path
  item and the operation: a new required parameter, or an optional one that
  became required, is breaking; a new optional parameter is not;
* request body schemas, per media type present in both documents: a new
  required field, or an existing field that became required, is breaking; a
  new optional field is not;
* enums of request body and parameter schemas: removing allowed values, or
  constraining a schema that had no ``enum``, is breaking; adding values is
  not;
* responses, per status code: removing a status code or a property of a
  response schema is breaking; adding either is not.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers such as ``#/components/schemas/User`` are
resolved.  Nodes that are not objects where one is expected are ignored.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
field and kind in :data:`CHANGE_KINDS` order, so the result depends only on
the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Every change kind, mapped to whether it is breaking, in reporting order.
CHANGE_KINDS: dict[str, bool] = {
    "endpoint_removed": True,
    "operation_removed": True,
    "required_parameter_added": True,
    "parameter_became_required": True,
    "required_request_field_added": True,
    "request_field_became_required": True,
    "enum_narrowed": True,
    "response_removed": True,
    "response_property_removed": True,
    "endpoint_added": False,
    "operation_added": False,
    "optional_parameter_added": False,
    "optional_request_field_added": False,
    "enum_widened": False,
    "response_added": False,
    "response_property_added": False,
}
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the part of the operation that changed, such as
    ``query parameter limit``, ``request application/json`` or
    ``response 200 application/json``.  ``field`` is the dotted schema path
    within it, with ``[]`` marking array items, empty for the schema root.
    """

    kind: str
    breaking: bool
    path: str
    method: str
    location: str
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(self, kind: str, path: str, method: str = "", location: str = "", field: str = "") -> None:
        route = f"{method.upper()} {path}" if method else path
        detail = " ".join(part for part in (location, field) if part)
        message = f"{route}: {kind.replace('_', ' ')}" + (f" ({detail})" if detail else "")
        self.changes.append(
            ApiChange(kind, CHANGE_KINDS[kind], path, method, location, field, message)
        )

    def paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - candidate_paths.keys():
            self.emit("endpoint_removed", path)
        for path in candidate_paths.keys() - base_paths.keys():
            self.emit("endpoint_added", path)
        for path in base_paths.keys() & candidate_paths.keys():
            self.operations(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def operations(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            base_op, candidate_op = base_item.get(method), candidate_item.get(method)
            if base_op is None and candidate_op is None:
                continue
            if candidate_op is None:
                self.emit("operation_removed", path, method)
            elif base_op is None:
                self.emit("operation_added", path, method)
            else:
                base_op, candidate_op = _mapping(base_op), _mapping(candidate_op)
                self.parameters(path, method, base_item, base_op, candidate_item, candidate_op)
                self.request_body(path, method, base_op, candidate_op)
                self.responses(path, method, base_op, candidate_op)

    def parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        candidate_item: Mapping,
        candidate_op: Mapping,
    ) -> None:
        base_params = _parameters(self.base, base_item, base_op, "base")
        candidate_params = _parameters(self.candidate, candidate_item, candidate_op, "candidate")
        for (where, name), (required, schema) in candidate_params.items():
            location = f"{where} parameter {name}"
            if (where, name) not in base_params:
                kind = "required_parameter_added" if required else "optional_parameter_added"
                self.emit(kind, path, method, location)
                continue
            base_required, base_schema = base_params[(where, name)]
            if required and not base_required:
                self.emit("parameter_became_required", path, method, location)
            self.schema(path, method, location, "", base_schema, schema, request=True)

    def request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_content = _content(self.base, base_op.get("requestBody"), "base")
        candidate_content = _content(self.candidate, candidate_op.get("requestBody"), "candidate")
        for media in base_content.keys() & candidate_content.keys():
            self.schema(
                path, method, f"request {media}", "",
                base_content[media], candidate_content[media], request=True,
            )

    def responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = {str(code): body for code, body in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(code): body for code, body in _mapping(candidate_op.get("responses")).items()
        }
        for status in base_responses.keys() - candidate_responses.keys():
            self.emit("response_removed", path, method, f"response {status}")
        for status in candidate_responses.keys() - base_responses.keys():
            self.emit("response_added", path, method, f"response {status}")
        for status in base_responses.keys() & candidate_responses.keys():
            base_content = _content(self.base, base_responses[status], "base")
            candidate_content = _content(self.candidate, candidate_responses[status], "candidate")
            for media in base_content.keys() & candidate_content.keys():
                self.schema(
                    path, method, f"response {status} {media}", "",
                    base_content[media], candidate_content[media], request=False,
                )

    def schema(
        self,
        path: str,
        method: str,
        location: str,
        field: str,
        base_schema: object,
        candidate_schema: object,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        """Compare two schemas, recursing through properties and items.

        ``request`` selects the rules for data clients send (fields becoming
        required and enums narrowing break) over data they receive (removed
        properties break).  ``seen`` stops recursion through cyclic ``$ref``s.
        """
        base_schema = _resolve(self.base, base_schema, "base")
        candidate_schema = _resolve(self.candidate, candidate_schema, "candidate")
        if not isinstance(base_schema, Mapping) or not isinstance(candidate_schema, Mapping):
            return
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        if request:
            self.enum(path, method, location, field, base_schema, candidate_schema)
            base_required = _required(base_schema)
            candidate_required = _required(candidate_schema)
            for name in candidate_props:
                if name not in base_props:
                    required = name in candidate_required
                    kind = "required_request_field_added" if required else "optional_request_field_added"
                    self.emit(kind, path, method, location, _join(field, name))
                elif name in candidate_required and name not in base_required:
                    self.emit("request_field_became_required", path, method, location, _join(field, name))
        else:
            for name in base_props.keys() - candidate_props.keys():
                self.emit("response_property_removed", path, method, location, _join(field, name))
            for name in candidate_props.keys() - base_props.keys():
                self.emit("response_property_added", path, method, location, _join(field, name))

        for name in base_props.keys() & candidate_props.keys():
            self.schema(
                path, method, location, _join(field, name),
                base_props[name], candidate_props[name], request, seen,
            )
        if "items" in base_schema and "items" in candidate_schema:
            self.schema(
                path, method, location, f"{field}[]",
                base_schema["items"], candidate_schema["items"], request, seen,
            )

    def enum(
        self,
        path: str,
        method: str,
        location: str,
        field: str,
        base_schema: Mapping,
        candidate_schema: Mapping,
    ) -> None:
        base_enum, candidate_enum = base_schema.get("enum"), candidate_schema.get("enum")
        base_values = base_enum if isinstance(base_enum, list) else None
        candidate_values = candidate_enum if isinstance(candidate_enum, list) else None
        if base_values is None and candidate_values is None:
            return
        if candidate_values is not None and (
            base_values is None or any(value not in candidate_values for value in base_values)
        ):
            self.emit("enum_narrowed", path, method, location, field)
        elif candidate_values is None or any(value not in base_values for value in candidate_values):
            self.emit("enum_widened", path, method, location, field)


def _parameters(
    document: Mapping, item: Mapping, operation: Mapping, label: str
) -> dict[tuple[str, str], tuple[bool, object]]:
    """Map each effective parameter's ``(in, name)`` to ``(required, schema)``.

    Operation parameters override path-level ones; path parameters are
    always required.
    """
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        if not isinstance(declared, list):
            continue
        for entry in declared:
            parameter = _mapping(_resolve(document, entry, label))
            name, where = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(where, str):
                required = where == "path" or parameter.get("required") is True
                result[(where, name)] = (required, parameter.get("schema"))
    return result


def _content(document: Mapping, node: object, label: str) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_mapping(_resolve(document, node, label)).get("content"))
    return {
        str(media): _mapping(entry).get("schema")
        for media, entry in content.items()
        if "schema" in _mapping(entry)
    }


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.field,
        _KIND_ORDER[change.kind],
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
