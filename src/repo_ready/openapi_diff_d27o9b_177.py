"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request bodies and responses -- and
returns a :class:`DiffResult` holding one :class:`Change` per difference.

Breaking changes (an existing client may fail against the candidate):

``path_removed`` / ``operation_removed``
    An endpoint or one of its HTTP methods disappeared.
``required_parameter_added`` / ``parameter_became_required``
    A parameter the client did not have to send is now required.
``request_field_required_added`` / ``request_field_became_required``
    A request body property the client did not have to send is now required.
``request_enum_narrowed``
    A request enum dropped values the client may still send.
``response_status_removed``
    A response status code the client may rely on is no longer declared.
``response_property_removed``
    A response property the client may read is no longer returned.
``response_enum_widened``
    A response enum gained values the client does not know.

Non-breaking changes: ``path_added``, ``operation_added``,
``optional_parameter_added``, ``request_field_added`` (optional),
``response_status_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``,
so nested changes are reported with a dotted location such as
``address.zip`` or ``tags[]``.  Local ``$ref`` pointers are resolved, and
recursive schemas are compared once per pair of resolved nodes.

Changes are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``""`` for path-level changes.
    ``location`` names what changed within the operation, for example
    ``query:limit``, ``request:application/json:address.zip`` or
    ``response:200:application/json:items[].id``; it is ``""`` for
    path- and operation-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents, in deterministic order."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """``True`` when at least one change is breaking; the gate verdict."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


_Emit = Callable[[str, bool, str, str], None]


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


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[str, bool]:
    """Map each effective parameter's ``in:name`` to whether it is required."""
    result: dict[str, bool] = {}
    for declared in (item.get("parameters") or [], operation.get("parameters") or []):
        for entry in declared:
            parameter = _mapping(document, entry)
            location, name = parameter.get("in"), parameter.get("name")
            if isinstance(location, str) and isinstance(name, str):
                required = location == "path" or parameter.get("required") is True
                result[f"{location}:{name}"] = required
    return result


def _content(document: Mapping, holder: Mapping) -> dict[str, Mapping]:
    """Map each media type of a request body or response to its schema."""
    content = _mapping(document, holder.get("content"))
    return {
        str(media_type): _mapping(document, _mapping(document, media).get("schema"))
        for media_type, media in content.items()
    }


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in enum}


class _SchemaComparer:
    """Recursive schema comparison for one direction (request or response)."""

    def __init__(self, base_doc: Mapping, cand_doc: Mapping, request: bool, emit: _Emit):
        self._base_doc = base_doc
        self._cand_doc = cand_doc
        self._request = request
        self._emit = emit
        self._seen: set[tuple[int, int]] = set()

    def compare(self, base: object, cand: object, prefix: str, field: str = "") -> None:
        base = _mapping(self._base_doc, base)
        cand = _mapping(self._cand_doc, cand)
        if (id(base), id(cand)) in self._seen:
            return
        self._seen.add((id(base), id(cand)))
        label = field or "<root>"
        location = f"{prefix}:{label}"

        self._compare_enums(base, cand, location, label)

        base_props = _mapping(self._base_doc, base.get("properties"))
        cand_props = _mapping(self._cand_doc, cand.get("properties"))
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            child = f"{field}.{name}" if field else name
            child_location = f"{prefix}:{child}"
            if name not in cand_props:
                if not self._request:
                    self._emit(child_location, True, "response_property_removed",
                               f"response property {child!r} was removed")
            elif name not in base_props:
                if self._request and name in cand_required:
                    self._emit(child_location, True, "request_field_required_added",
                               f"new request field {child!r} is required")
                elif self._request:
                    self._emit(child_location, False, "request_field_added",
                               f"optional request field {child!r} was added")
                else:
                    self._emit(child_location, False, "response_property_added",
                               f"response property {child!r} was added")
            else:
                if self._request and name in cand_required and name not in base_required:
                    self._emit(child_location, True, "request_field_became_required",
                               f"request field {child!r} became required")
                self.compare(base_props[name], cand_props[name], prefix, child)

        if "items" in base and "items" in cand:
            self.compare(base["items"], cand["items"], prefix, f"{field}[]")

    def _compare_enums(self, base: Mapping, cand: Mapping, location: str, label: str) -> None:
        base_enum, cand_enum = _enum_values(base), _enum_values(cand)
        if base_enum is None or cand_enum is None:
            return
        if self._request:
            removed = sorted(set(base_enum) - set(cand_enum))
            if removed:
                self._emit(location, True, "request_enum_narrowed",
                           f"request enum {label!r} no longer accepts {', '.join(removed)}")
        else:
            added = sorted(set(cand_enum) - set(base_enum))
            if added:
                self._emit(location, True, "response_enum_widened",
                           f"response enum {label!r} may now return {', '.join(added)}")


def _compare_operation(
    base_doc: Mapping,
    cand_doc: Mapping,
    base_item: Mapping,
    cand_item: Mapping,
    base_op: Mapping,
    cand_op: Mapping,
    emit: _Emit,
) -> None:
    base_params = _parameters(base_doc, base_item, base_op)
    cand_params = _parameters(cand_doc, cand_item, cand_op)
    for key, required in cand_params.items():
        if key not in base_params:
            if required:
                emit(key, True, "required_parameter_added", f"new parameter {key} is required")
            else:
                emit(key, False, "optional_parameter_added", f"optional parameter {key} was added")
        elif required and not base_params[key]:
            emit(key, True, "parameter_became_required", f"parameter {key} became required")

    requests = _SchemaComparer(base_doc, cand_doc, True, emit)
    base_body = _content(base_doc, _mapping(base_doc, base_op.get("requestBody")))
    cand_body = _content(cand_doc, _mapping(cand_doc, cand_op.get("requestBody")))
    for media_type in sorted(base_body.keys() & cand_body.keys()):
        requests.compare(base_body[media_type], cand_body[media_type], f"request:{media_type}")

    responses = _SchemaComparer(base_doc, cand_doc, False, emit)
    base_responses = {str(k): v for k, v in _mapping(base_doc, base_op.get("responses")).items()}
    cand_responses = {str(k): v for k, v in _mapping(cand_doc, cand_op.get("responses")).items()}
    for status in sorted(base_responses.keys() | cand_responses.keys()):
        location = f"response:{status}"
        if status not in cand_responses:
            emit(location, True, "response_status_removed", f"response {status} was removed")
        elif status not in base_responses:
            emit(location, False, "response_status_added", f"response {status} was added")
        else:
            base_content = _content(base_doc, _mapping(base_doc, base_responses[status]))
            cand_content = _content(cand_doc, _mapping(cand_doc, cand_responses[status]))
            for media_type in sorted(base_content.keys() & cand_content.keys()):
                responses.compare(
                    base_content[media_type], cand_content[media_type], f"{location}:{media_type}"
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        The changes sorted by path, method, location and kind; use
        :attr:`DiffResult.has_breaking_changes` as the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")

    changes: list[Change] = []
    base_paths = _mapping(base, base.get("paths"))
    cand_paths = _mapping(candidate, candidate.get("paths"))

    for path in sorted(base_paths.keys() | cand_paths.keys()):
        if path not in cand_paths:
            changes.append(Change(path, "", "", "path_removed", True, f"path {path} was removed"))
            continue
        if path not in base_paths:
            changes.append(Change(path, "", "", "path_added", False, f"path {path} was added"))
            continue
        base_item = _mapping(base, base_paths[path])
        cand_item = _mapping(candidate, cand_paths[path])
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in cand_item:
                changes.append(Change(path, method, "", "operation_removed", True,
                                      f"operation {route} was removed"))
            elif method in cand_item and method not in base_item:
                changes.append(Change(path, method, "", "operation_added", False,
                                      f"operation {route} was added"))
            elif method in base_item:

                def emit(location: str, breaking: bool, kind: str, message: str,
                         path: str = path, method: str = method, route: str = route) -> None:
                    changes.append(Change(path, method, location, kind, breaking,
                                          f"{route}: {message}"))

                _compare_operation(
                    base, candidate, base_item, cand_item,
                    _mapping(base, base_item[method]), _mapping(candidate, cand_item[method]),
                    emit,
                )

    changes.sort(key=lambda change: (change.path, change.method, change.location, change.kind))
    return DiffResult(tuple(changes))
