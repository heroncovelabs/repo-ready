"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the ``base``
and ``candidate`` documents -- paths, HTTP methods, parameters, JSON request
bodies and responses -- and returns an :class:`OpenApiDiff` holding one
:class:`SpecChange` per difference plus a ``has_breaking_changes`` verdict
suitable for gating a release.

Breaking changes (a client written against ``base`` may stop working):

``path_removed`` / ``operation_removed``
    An endpoint or one of its HTTP methods disappeared.
``required_parameter_added``
    A parameter is required now and was not required (or absent) before.
``request_field_required``
    A request body, or a field of it, is required now and was not before.
``enum_narrowed``
    A request field or parameter accepts fewer ``enum`` values than before.
``response_status_removed``
    An operation no longer documents a response status code.
``response_property_removed``
    A response body property disappeared.

Non-breaking changes are the additive counterparts: ``path_added``,
``operation_added``, ``optional_parameter_added``, ``request_field_added``,
``enum_widened``, ``response_status_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
nested locations are written with dots (``request.body.address.zip``) and
``[]`` for array items.  Local ``$ref`` pointers are resolved.  For request
and response bodies the ``application/json`` media type is used when present,
otherwise the alphabetically first one.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order, path-level
changes first), location and kind (in :data:`CHANGE_KINDS` order), so the
result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiDiff",
    "SpecChange",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Every change kind mapped to its severity, in reporting order.
CHANGE_KINDS: dict[str, str] = {
    "path_removed": BREAKING,
    "path_added": NON_BREAKING,
    "operation_removed": BREAKING,
    "operation_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "request_field_required": BREAKING,
    "request_field_added": NON_BREAKING,
    "enum_narrowed": BREAKING,
    "enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
}
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_Emit = Callable[[str, str, str], None]


@dataclass(frozen=True)
class SpecChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names what changed inside the operation, such as
    ``query.limit``, ``request.body.address.zip`` or ``response.200.id``;
    it is ``""`` for added or removed paths and operations.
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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from ``base`` to ``candidate``."""

    changes: tuple[SpecChange, ...]

    @property
    def breaking_changes(self) -> tuple[SpecChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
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


def _parameters(document: Mapping, *declared: object) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(location, name)`` to its definition.

    Later lists override earlier ones, so operation parameters win over
    path-level parameters.
    """
    result: dict[tuple[str, str], Mapping] = {}
    for entries in declared:
        if not isinstance(entries, list):
            continue
        for entry in entries:
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _media_schema(document: Mapping, container: object) -> object:
    """Return the schema of the preferred media type in ``container['content']``."""
    content = _mapping(_mapping(_resolve(document, container)).get("content"))
    if not content:
        return None
    media = "application/json" if "application/json" in content else min(content)
    return _mapping(content[media]).get("schema")


class _SchemaComparer:
    """Recursive schema comparison for one operation, reporting through ``emit``."""

    def __init__(self, base: Mapping, candidate: Mapping, emit: _Emit) -> None:
        self._base = base
        self._candidate = candidate
        self._emit = emit
        self._active: set[tuple[int, int]] = set()

    def resolve_pair(self, old: object, new: object) -> tuple[Mapping, Mapping] | None:
        """Resolve both schemas, or return ``None`` unless both are objects."""
        old = _resolve(self._base, old)
        new = _resolve(self._candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return None
        return old, new

    def enum(self, old: Mapping, new: Mapping, location: str) -> None:
        old_values, new_values = old.get("enum"), new.get("enum")
        if not isinstance(old_values, list):
            return
        if not isinstance(new_values, list):
            self._emit("enum_widened", location, f"{location} no longer restricts enum values")
            return
        removed = [value for value in old_values if value not in new_values]
        added = [value for value in new_values if value not in old_values]
        if removed:
            self._emit("enum_narrowed", location, f"{location} no longer accepts {removed!r}")
        if added:
            self._emit("enum_widened", location, f"{location} now also accepts {added!r}")

    def request(self, old: object, new: object, location: str) -> None:
        pair = self.resolve_pair(old, new)
        if pair is None or (id(pair[0]), id(pair[1])) in self._active:
            return
        old, new = pair
        self._active.add((id(old), id(new)))
        self.enum(old, new, location)
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(new_properties):
            field = f"{location}.{name}"
            if name in new_required and name not in old_required:
                self._emit("request_field_required", field, f"{field} is now required")
            elif name not in old_properties:
                self._emit("request_field_added", field, f"optional {field} was added")
            if name in old_properties:
                self.request(old_properties[name], new_properties[name], field)
        if "items" in old and "items" in new:
            self.request(old["items"], new["items"], f"{location}[]")
        self._active.discard((id(old), id(new)))

    def response(self, old: object, new: object, location: str) -> None:
        pair = self.resolve_pair(old, new)
        if pair is None or (id(pair[0]), id(pair[1])) in self._active:
            return
        old, new = pair
        self._active.add((id(old), id(new)))
        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        for name in sorted(set(old_properties) | set(new_properties)):
            field = f"{location}.{name}"
            if name not in new_properties:
                self._emit("response_property_removed", field, f"{field} was removed")
            elif name not in old_properties:
                self._emit("response_property_added", field, f"{field} was added")
            else:
                self.response(old_properties[name], new_properties[name], field)
        if "items" in old and "items" in new:
            self.response(old["items"], new["items"], f"{location}[]")
        self._active.discard((id(old), id(new)))


def _compare_operation(
    base: Mapping,
    candidate: Mapping,
    old_item: Mapping,
    new_item: Mapping,
    method: str,
    emit: _Emit,
) -> None:
    old_operation = _mapping(old_item[method])
    new_operation = _mapping(new_item[method])
    schemas = _SchemaComparer(base, candidate, emit)

    old_parameters = _parameters(base, old_item.get("parameters"), old_operation.get("parameters"))
    new_parameters = _parameters(
        candidate, new_item.get("parameters"), new_operation.get("parameters")
    )
    for key in sorted(new_parameters):
        location = ".".join(key)
        new_parameter = new_parameters[key]
        old_parameter = old_parameters.get(key)
        if _is_required(new_parameter) and not (old_parameter and _is_required(old_parameter)):
            emit("required_parameter_added", location, f"parameter {location} is now required")
        elif old_parameter is None:
            emit("optional_parameter_added", location, f"optional parameter {location} was added")
        if old_parameter is not None:
            pair = schemas.resolve_pair(old_parameter.get("schema"), new_parameter.get("schema"))
            if pair is not None:
                schemas.enum(*pair, location)

    old_body = _mapping(_resolve(base, old_operation.get("requestBody")))
    new_body = _mapping(_resolve(candidate, new_operation.get("requestBody")))
    if new_body.get("required") is True and old_body.get("required") is not True:
        emit("request_field_required", "request.body", "request.body is now required")
    schemas.request(
        _media_schema(base, old_body), _media_schema(candidate, new_body), "request.body"
    )

    old_responses = _mapping(old_operation.get("responses"))
    new_responses = _mapping(new_operation.get("responses"))
    for status in sorted(set(old_responses) | set(new_responses), key=str):
        location = f"response.{status}"
        if status not in new_responses:
            emit("response_status_removed", location, f"response status {status} was removed")
        elif status not in old_responses:
            emit("response_status_added", location, f"response status {status} was added")
        else:
            schemas.response(
                _media_schema(base, old_responses[status]),
                _media_schema(candidate, new_responses[status]),
                location,
            )


def _emitter(changes: list[SpecChange], path: str, method: str, prefix: str) -> _Emit:
    """Return a callback that records changes for ``path`` and ``method``."""

    def emit(kind: str, location: str, message: str) -> None:
        changes.append(
            SpecChange(kind, CHANGE_KINDS[kind], path, method, location, prefix + message)
        )

    return emit


def _sort_key(change: SpecChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        _KIND_ORDER[change.kind],
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The sorted changes; ``has_breaking_changes`` is ``True`` when any of
        them may break an existing client.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")

    changes: list[SpecChange] = []
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))

    for path in sorted(set(old_paths) | set(new_paths)):
        emit = _emitter(changes, path, "", "")
        if path not in new_paths:
            emit("path_removed", "", f"path {path} was removed")
            continue
        if path not in old_paths:
            emit("path_added", "", f"path {path} was added")
            continue
        old_item, new_item = _mapping(old_paths[path]), _mapping(new_paths[path])
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            emit = _emitter(changes, path, method, f"{route}: ")
            if method in old_item and method not in new_item:
                emit("operation_removed", "", "operation was removed")
            elif method in new_item and method not in old_item:
                emit("operation_added", "", "operation was added")
            elif method in old_item:
                _compare_operation(base, candidate, old_item, new_item, method, emit)

    return OpenApiDiff(tuple(sorted(changes, key=_sort_key)))
