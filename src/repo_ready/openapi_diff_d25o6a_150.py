"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec:
paths, HTTP methods, parameters, JSON request body schemas and response
status codes with their schemas, and returns an :class:`OpenApiDiff` holding
one :class:`OpenApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

Breaking kinds (see :data:`CHANGE_KINDS`):

``path_removed`` / ``operation_removed``
    An endpoint the base declares and the candidate does not.  Operations of
    a removed path are not reported separately.
``required_parameter_added``
    A parameter that is required now and was absent or optional before.
``request_field_required``
    A request schema property that is required now and was not before.
``enum_narrowed``
    An ``enum`` that lost values, in a request or response schema.
``response_removed``
    A response status code that is no longer declared.
``response_property_removed``
    A response schema property that is no longer declared.

Non-breaking kinds are the additive counterparts: ``path_added``,
``operation_added``, ``optional_parameter_added``, ``request_field_added``
(an optional property), ``enum_widened``, ``response_added`` and
``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``
and local ``$ref`` pointers (``#/components/schemas/User``) are resolved;
a recursive reference is compared once.  Changes are sorted by path, method,
location and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Every change kind, mapped to whether it breaks existing clients.
CHANGE_KINDS: dict[str, bool] = {
    "path_removed": True,
    "operation_removed": True,
    "required_parameter_added": True,
    "request_field_required": True,
    "enum_narrowed": True,
    "response_removed": True,
    "response_property_removed": True,
    "path_added": False,
    "operation_added": False,
    "optional_parameter_added": False,
    "request_field_added": False,
    "enum_widened": False,
    "response_added": False,
    "response_property_added": False,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the changed element within the operation, such as
    ``parameters[query:limit]``, ``requestBody[application/json].user.name``
    or ``responses[200][application/json].items[].id``; it is empty for
    path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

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


_Emit = Callable[[str, str, str], None]


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            raise ValueError(f"unsupported or circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node)


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
    """Map each ``in:name`` parameter of an operation to whether it is required.

    Operation-level parameters override path-level ones of the same name and
    location; path parameters are always required.
    """
    result: dict[str, bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared if isinstance(declared, list) else ():
            parameter = _resolve(document, entry)
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                required = location == "path" or parameter.get("required") is True
                result[f"{location}:{name}"] = required
    return result


def _content_schemas(document: Mapping, holder: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(_resolve(document, holder).get("content"))
    return {
        media_type: _mapping(media).get("schema")
        for media_type, media in content.items()
        if "schema" in _mapping(media)
    }


def _diff_schema(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_node: object,
    cand_node: object,
    location: str,
    is_request: bool,
    emit: _Emit,
    seen: frozenset = frozenset(),
) -> None:
    refs = (_mapping(base_node).get("$ref"), _mapping(cand_node).get("$ref"))
    if refs != (None, None):
        if refs in seen:
            return
        seen = seen | {refs}
    base = _resolve(base_doc, base_node)
    cand = _resolve(cand_doc, cand_node)

    base_enum, cand_enum = base.get("enum"), cand.get("enum")
    if isinstance(base_enum, list) and isinstance(cand_enum, list):
        removed = [value for value in base_enum if value not in cand_enum]
        added = [value for value in cand_enum if value not in base_enum]
        if removed:
            emit(location, "enum_narrowed", f"enum at {location} lost {removed!r}")
        if added:
            emit(location, "enum_widened", f"enum at {location} gained {added!r}")
    elif isinstance(cand_enum, list):
        emit(location, "enum_narrowed", f"{location} is now restricted to {cand_enum!r}")

    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    if is_request:
        base_required = set(base.get("required") or ())
        newly_required = set(cand.get("required") or ()) - base_required
        for name in sorted(newly_required):
            emit(f"{location}.{name}", "request_field_required",
                 f"request field {location}.{name} is now required")
        for name in sorted(set(cand_props) - set(base_props) - newly_required):
            emit(f"{location}.{name}", "request_field_added",
                 f"optional request field {location}.{name} was added")
    else:
        for name in sorted(set(base_props) - set(cand_props)):
            emit(f"{location}.{name}", "response_property_removed",
                 f"response property {location}.{name} was removed")
        for name in sorted(set(cand_props) - set(base_props)):
            emit(f"{location}.{name}", "response_property_added",
                 f"response property {location}.{name} was added")

    for name in sorted(set(base_props) & set(cand_props)):
        _diff_schema(base_doc, cand_doc, base_props[name], cand_props[name],
                     f"{location}.{name}", is_request, emit, seen)
    if "items" in base and "items" in cand:
        _diff_schema(base_doc, cand_doc, base["items"], cand["items"],
                     f"{location}.items[]", is_request, emit, seen)


def _diff_operation(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_item: Mapping,
    cand_item: Mapping,
    method: str,
    emit: _Emit,
) -> None:
    base_op = _mapping(base_item.get(method))
    cand_op = _mapping(cand_item.get(method))

    base_params = _parameters(base_doc, base_item, base_op)
    for key, required in sorted(_parameters(cand_doc, cand_item, cand_op).items()):
        location = f"parameters[{key}]"
        if required and not base_params.get(key, False):
            emit(location, "required_parameter_added", f"parameter {key} is now required")
        elif key not in base_params:
            emit(location, "optional_parameter_added", f"optional parameter {key} was added")

    base_bodies = _content_schemas(base_doc, base_op.get("requestBody"))
    cand_bodies = _content_schemas(cand_doc, cand_op.get("requestBody"))
    for media_type in sorted(set(base_bodies) & set(cand_bodies)):
        _diff_schema(base_doc, cand_doc, base_bodies[media_type], cand_bodies[media_type],
                     f"requestBody[{media_type}]", True, emit)

    base_responses = {str(code): body for code, body in _mapping(base_op.get("responses")).items()}
    cand_responses = {str(code): body for code, body in _mapping(cand_op.get("responses")).items()}
    for code in sorted(set(base_responses) - set(cand_responses)):
        emit(f"responses[{code}]", "response_removed", f"response {code} was removed")
    for code in sorted(set(cand_responses) - set(base_responses)):
        emit(f"responses[{code}]", "response_added", f"response {code} was added")
    for code in sorted(set(base_responses) & set(cand_responses)):
        base_schemas = _content_schemas(base_doc, base_responses[code])
        cand_schemas = _content_schemas(cand_doc, cand_responses[code])
        for media_type in sorted(set(base_schemas) & set(cand_schemas)):
            _diff_schema(base_doc, cand_doc, base_schemas[media_type], cand_schemas[media_type],
                         f"responses[{code}][{media_type}]", False, emit)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose changes are sorted by path, method,
        location and kind.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))
    changes: list[OpenApiChange] = []

    def emitter(path: str, method: str) -> _Emit:
        def emit(location: str, kind: str, message: str) -> None:
            route = f"{method.upper()} {path}".strip()
            changes.append(
                OpenApiChange(path, method, location, kind, CHANGE_KINDS[kind], f"{route}: {message}")
            )
        return emit

    for path in sorted(set(base_paths) - set(cand_paths)):
        emitter(path, "")("", "path_removed", "path was removed")
    for path in sorted(set(cand_paths) - set(base_paths)):
        emitter(path, "")("", "path_added", "path was added")
    for path in sorted(set(base_paths) & set(cand_paths)):
        base_item, cand_item = _mapping(base_paths[path]), _mapping(cand_paths[path])
        for method in HTTP_METHODS:
            in_base, in_cand = method in base_item, method in cand_item
            if in_base and not in_cand:
                emitter(path, method)("", "operation_removed", "operation was removed")
            elif in_cand and not in_base:
                emitter(path, method)("", "operation_added", "operation was added")
            elif in_base:
                _diff_operation(base, candidate, base_item, cand_item, method,
                                emitter(path, method))

    changes.sort(key=lambda change: (change.path, change.method, change.location, change.kind))
    return OpenApiDiff(tuple(changes))
