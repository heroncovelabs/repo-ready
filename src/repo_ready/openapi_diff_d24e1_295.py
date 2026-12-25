"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` one (both mappings, as returned by :func:`json.loads`)
over a subset of the specification:

* paths and their HTTP methods: a removed path or method is breaking, an
  added one is not;
* operation parameters, identified by location (``in``) and name: a new
  required parameter, or an optional one that became required, is breaking;
  a new optional parameter is not;
* the request body: a body that became required is breaking;
* response status codes: a removed status code is breaking, an added one
  is not;
* the schemas of parameters, request bodies and responses (matched by
  media type), compared recursively through ``properties`` and ``items``.

Schema changes are classified from the client's point of view.  In a
request, a new required property, a property that became required and a
narrowed ``enum`` are breaking; an added optional property, a removed
property and a widened ``enum`` are not.  In a response, a removed property
and a widened ``enum`` (values the client has never seen) are breaking; an
added property and a narrowed ``enum`` are not.  A changed ``type`` (when
both schemas declare one) is breaking on either side and its sub-schemas
are not compared further.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
and recursive schemas are compared once per pair of sub-schemas.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
field, kind and message, so the result depends only on the documents.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path changes.
    ``location`` names where in the operation the change is, such as
    ``"query parameter"``, ``"request application/json"`` or
    ``"response 200 application/json"``; ``None`` for path and method
    changes.  ``field`` is the parameter name or the dotted property path
    (``[]`` marks array items), ``None`` when not applicable.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str | None
    field: str | None
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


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


def _mapping(document: Mapping, node: object) -> Mapping:
    node = _resolve(document, node)
    return node if isinstance(node, Mapping) else {}


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


# A schema change before it is placed in an operation: (severity, kind, field, message).
_SchemaChange = tuple[str, str, str, str]


def _enum_changes(old: Mapping, new: Mapping, field: str, side: str) -> Iterator[_SchemaChange]:
    old_enum, new_enum = old.get("enum"), new.get("enum")
    if old_enum == new_enum:
        return
    # A missing enum allows every value.
    if new_enum is not None and (old_enum is None or any(v not in new_enum for v in old_enum)):
        removed = [] if old_enum is None else [v for v in old_enum if v not in new_enum]
        severity = BREAKING if side == _REQUEST else NON_BREAKING
        detail = f"no longer accepts {removed!r}" if removed else f"is now restricted to {new_enum!r}"
        yield severity, "enum_narrowed", field, f"enum of {field or 'schema'} {detail}"
    if old_enum is not None and (new_enum is None or any(v not in old_enum for v in new_enum)):
        added = [] if new_enum is None else [v for v in new_enum if v not in old_enum]
        severity = BREAKING if side == _RESPONSE else NON_BREAKING
        detail = f"now allows {added!r}" if added else "is no longer restricted"
        yield severity, "enum_widened", field, f"enum of {field or 'schema'} {detail}"


def _schema_changes(
    old_document: Mapping,
    old_schema: object,
    new_document: Mapping,
    new_schema: object,
    field: str,
    side: str,
    seen: frozenset[tuple[int, int]] = frozenset(),
) -> Iterator[_SchemaChange]:
    """Yield the differences between two schemas used on ``side``."""
    old = _mapping(old_document, old_schema)
    new = _mapping(new_document, new_schema)
    pair = (id(old), id(new))
    if pair in seen:
        return
    seen = seen | {pair}
    label = field or "schema"

    old_type, new_type = old.get("type"), new.get("type")
    if old_type is not None and new_type is not None and old_type != new_type:
        yield (
            BREAKING, "type_changed", field,
            f"type of {label} changed from {old_type!r} to {new_type!r}",
        )
        return
    yield from _enum_changes(old, new, field, side)

    old_properties = _mapping(old_document, old.get("properties"))
    new_properties = _mapping(new_document, new.get("properties"))
    old_required = set(old.get("required") or ())
    new_required = set(new.get("required") or ())
    for name in sorted(old_properties.keys() | new_properties.keys()):
        child = _join(field, name)
        if name not in new_properties:
            severity = BREAKING if side == _RESPONSE else NON_BREAKING
            yield severity, "property_removed", child, f"{side} property {child} was removed"
        elif name not in old_properties:
            if side == _REQUEST and name in new_required:
                yield (
                    BREAKING, "required_property_added", child,
                    f"request property {child} was added as required",
                )
            else:
                yield NON_BREAKING, "property_added", child, f"{side} property {child} was added"
        else:
            if side == _REQUEST and name in new_required and name not in old_required:
                yield (
                    BREAKING, "property_became_required", child,
                    f"request property {child} became required",
                )
            yield from _schema_changes(
                old_document, old_properties[name], new_document, new_properties[name],
                child, side, seen,
            )

    if "items" in old and "items" in new:
        yield from _schema_changes(
            old_document, old["items"], new_document, new["items"], f"{field}[]", side, seen
        )


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
    """Map ``(location, name)`` to the operation's effective parameters."""
    result: dict[tuple[str, str], Mapping] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(document, entry)
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _content(document: Mapping, holder: Mapping) -> Mapping:
    return _mapping(document, holder.get("content"))


class _Differ:
    """Compare one pair of documents, collecting changes in ``changes``."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, severity, kind, path, method=None, location=None, field=None, message=""):
        self.changes.append(OpenApiChange(severity, kind, path, method, location, field, message))

    def schemas(self, path, method, location, old, new, field, side) -> None:
        for severity, kind, child, message in _schema_changes(
            self.base, old, self.candidate, new, field, side
        ):
            self.add(severity, kind, path, method, location, child or None, message)

    def run(self) -> list[OpenApiChange]:
        old_paths = _mapping(self.base, self.base.get("paths"))
        new_paths = _mapping(self.candidate, self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(BREAKING, "path_removed", path, message=f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(NON_BREAKING, "path_added", path, message=f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.path_item(
                path, _mapping(self.base, old_paths[path]), _mapping(self.candidate, new_paths[path])
            )
        return sorted(self.changes, key=_sort_key)

    def path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_old, in_new = method in old_item, method in new_item
            route = f"{method.upper()} {path}"
            if in_old and not in_new:
                self.add(BREAKING, "method_removed", path, method, message=f"operation {route} was removed")
            elif in_new and not in_old:
                self.add(NON_BREAKING, "method_added", path, method, message=f"operation {route} was added")
            elif in_old:
                self.operation(
                    path, method, old_item, _mapping(self.base, old_item[method]),
                    new_item, _mapping(self.candidate, new_item[method]),
                )

    def operation(self, path, method, old_item, old_op, new_item, new_op) -> None:
        route = f"{method.upper()} {path}"
        old_parameters = _parameters(self.base, old_item, old_op)
        new_parameters = _parameters(self.candidate, new_item, new_op)
        for key in sorted(new_parameters):
            location, name = key
            where = f"{location} parameter"
            new_parameter = new_parameters[key]
            old_parameter = old_parameters.get(key)
            if old_parameter is None:
                if _is_required(new_parameter):
                    self.add(BREAKING, "required_parameter_added", path, method, where, name,
                             f"operation {route} now requires {where} {name!r}")
                else:
                    self.add(NON_BREAKING, "parameter_added", path, method, where, name,
                             f"operation {route} accepts new optional {where} {name!r}")
                continue
            if _is_required(new_parameter) and not _is_required(old_parameter):
                self.add(BREAKING, "parameter_became_required", path, method, where, name,
                         f"{where} {name!r} of {route} became required")
            self.schemas(path, method, where, old_parameter.get("schema"),
                         new_parameter.get("schema"), name, _REQUEST)

        old_body = _mapping(self.base, old_op.get("requestBody"))
        new_body = _mapping(self.candidate, new_op.get("requestBody"))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", path, method, "request",
                     message=f"operation {route} now requires a request body")
        old_content = _content(self.base, old_body)
        new_content = _content(self.candidate, new_body)
        for media in sorted(old_content.keys() & new_content.keys()):
            self.schemas(path, method, f"request {media}",
                         _mapping(self.base, old_content[media]).get("schema"),
                         _mapping(self.candidate, new_content[media]).get("schema"), "", _REQUEST)

        old_responses = {str(k): v for k, v in _mapping(self.base, old_op.get("responses")).items()}
        new_responses = {str(k): v for k, v in _mapping(self.candidate, new_op.get("responses")).items()}
        for status in sorted(old_responses.keys() - new_responses.keys()):
            self.add(BREAKING, "response_removed", path, method, f"response {status}",
                     message=f"operation {route} no longer returns status {status}")
        for status in sorted(new_responses.keys() - old_responses.keys()):
            self.add(NON_BREAKING, "response_added", path, method, f"response {status}",
                     message=f"operation {route} may now return status {status}")
        for status in sorted(old_responses.keys() & new_responses.keys()):
            old_content = _content(self.base, _mapping(self.base, old_responses[status]))
            new_content = _content(self.candidate, _mapping(self.candidate, new_responses[status]))
            for media in sorted(old_content.keys() & new_content.keys()):
                self.schemas(path, method, f"response {status} {media}",
                             _mapping(self.base, old_content[media]).get("schema"),
                             _mapping(self.candidate, new_content[media]).get("schema"), "", _RESPONSE)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.field or "",
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current, published document.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).run()))
