"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, request body schemas and responses -- and
returns a :class:`DiffReport` whose ``changes`` are :class:`Change` records
classified as ``breaking`` or ``non_breaking``:

Breaking
    ``path_removed``, ``method_removed``, ``required_parameter_added``,
    ``parameter_became_required``, ``required_request_field_added``,
    ``request_field_became_required``, ``request_enum_narrowed``,
    ``response_status_removed``, ``response_property_removed``.
Non-breaking
    ``path_added``, ``method_added``, ``optional_parameter_added``,
    ``optional_request_field_added``, ``response_status_added``,
    ``response_property_added``.

Request schemas and response schemas are compared recursively through
object ``properties`` and array ``items``; local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved.  Enum narrowing is checked on
request schemas, where removing an accepted value rejects existing clients.
An operation's parameters are the path-level ``parameters`` overridden by its
own, keyed by ``in`` and ``name``; path parameters are always required.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

__all__ = ["BREAKING", "NON_BREAKING", "HTTP_METHODS", "Change", "DiffReport", "diff_openapi"]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the changed element inside the operation, e.g.
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; empty when the whole
    path or operation changed.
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
class DiffReport:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool


_Emit = Callable[[str, str, str, str], None]


class _Spec:
    """A document plus helpers that resolve its local ``$ref`` pointers."""

    def __init__(self, document: Mapping, label: str) -> None:
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
        self.document = document
        self.label = label

    def resolve(self, node: object) -> tuple[object, frozenset[str]]:
        """Return the object ``node`` points to and the refs followed to reach it."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            node = self.document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                node = node[token]
        return node, frozenset(seen)

    def mapping(self, node: object) -> Mapping:
        resolved, _ = self.resolve(node)
        return resolved if isinstance(resolved, Mapping) else {}

    def paths(self) -> Mapping:
        paths = self.document.get("paths") or {}
        if not isinstance(paths, Mapping):
            raise ValueError(f"{self.label}: 'paths' must be an object")
        return paths

    def parameters(self, item: Mapping, operation: Mapping) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for entry in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            parameter = self.mapping(entry)
            location, name = parameter.get("in"), parameter.get("name")
            if not isinstance(location, str) or not isinstance(name, str):
                raise ValueError(f"{self.label}: parameter needs string 'name' and 'in'")
            result[(location, name)] = location == "path" or parameter.get("required") is True
        return result


def _content_schemas(spec: _Spec, holder: object) -> dict[str, object]:
    """Map each media type of a request body or response to its schema."""
    content = spec.mapping(holder).get("content") or {}
    return {media: spec.mapping(entry).get("schema") for media, entry in content.items()}


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _compare_schema(
    base: _Spec,
    candidate: _Spec,
    old_node: object,
    new_node: object,
    location: str,
    is_request: bool,
    emit: _Emit,
    active_refs: frozenset[str] = frozenset(),
) -> None:
    old, old_refs = base.resolve(old_node)
    new, new_refs = candidate.resolve(new_node)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    followed = old_refs | new_refs
    if followed & active_refs:
        return  # recursive schema already being compared further up
    active_refs |= followed

    if is_request and isinstance(new.get("enum"), list):
        old_values = {_enum_key(v) for v in old.get("enum") or []}
        new_values = {_enum_key(v) for v in new["enum"]}
        removed = sorted(old_values - new_values) if old_values else ["(unrestricted)"]
        if removed:
            emit(location, "request_enum_narrowed", BREAKING,
                 f"enum at {location} no longer accepts {', '.join(removed)}")

    old_props = old.get("properties") or {}
    new_props = new.get("properties") or {}
    old_required = set(old.get("required") or [])
    new_required = set(new.get("required") or [])
    for name in sorted(set(old_props) | set(new_props)):
        field = f"{location}.{name}"
        if name not in new_props:
            if not is_request:
                emit(field, "response_property_removed", BREAKING,
                     f"response property {field} was removed")
        elif name not in old_props:
            if not is_request:
                emit(field, "response_property_added", NON_BREAKING,
                     f"response property {field} was added")
            elif name in new_required:
                emit(field, "required_request_field_added", BREAKING,
                     f"required request field {field} was added")
            else:
                emit(field, "optional_request_field_added", NON_BREAKING,
                     f"optional request field {field} was added")
        else:
            if is_request and name in new_required and name not in old_required:
                emit(field, "request_field_became_required", BREAKING,
                     f"request field {field} became required")
            _compare_schema(base, candidate, old_props[name], new_props[name],
                            field, is_request, emit, active_refs)

    if "items" in old and "items" in new:
        _compare_schema(base, candidate, old["items"], new["items"],
                        f"{location}[]", is_request, emit, active_refs)


def _compare_operation(
    base: _Spec,
    candidate: _Spec,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
    emit: _Emit,
) -> None:
    old_params = base.parameters(old_item, old_op)
    for (where, name), required in sorted(candidate.parameters(new_item, new_op).items()):
        location = f"parameters.{where}.{name}"
        if (where, name) not in old_params:
            if required:
                emit(location, "required_parameter_added", BREAKING,
                     f"required {where} parameter {name!r} was added")
            else:
                emit(location, "optional_parameter_added", NON_BREAKING,
                     f"optional {where} parameter {name!r} was added")
        elif required and not old_params[(where, name)]:
            emit(location, "parameter_became_required", BREAKING,
                 f"{where} parameter {name!r} became required")

    old_bodies = _content_schemas(base, old_op.get("requestBody"))
    new_bodies = _content_schemas(candidate, new_op.get("requestBody"))
    for media in sorted(set(old_bodies) & set(new_bodies)):
        _compare_schema(base, candidate, old_bodies[media], new_bodies[media],
                        f"requestBody.{media}", True, emit)

    old_responses = old_op.get("responses") or {}
    new_responses = new_op.get("responses") or {}
    for status in sorted(set(map(str, old_responses)) | set(map(str, new_responses))):
        old_response = old_responses.get(status, old_responses.get(_as_int(status)))
        new_response = new_responses.get(status, new_responses.get(_as_int(status)))
        location = f"responses.{status}"
        if new_response is None:
            emit(location, "response_status_removed", BREAKING,
                 f"response status {status} was removed")
        elif old_response is None:
            emit(location, "response_status_added", NON_BREAKING,
                 f"response status {status} was added")
        else:
            old_schemas = _content_schemas(base, old_response)
            new_schemas = _content_schemas(candidate, new_response)
            for media in sorted(set(old_schemas) & set(new_schemas)):
                _compare_schema(base, candidate, old_schemas[media], new_schemas[media],
                                f"{location}.{media}", False, emit)


def _as_int(status: str) -> int | None:
    """YAML loaders may key responses by integer status code."""
    return int(status) if status.isdigit() else None


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffReport` with every detected change sorted by path,
        method, location and kind, and ``has_breaking_changes`` set when any
        change would break existing clients.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths`` or a parameter is malformed, or a ``$ref``
            is not local, circular or cannot be resolved.
    """
    old_spec = _Spec(base, "base")
    new_spec = _Spec(candidate, "candidate")
    old_paths = old_spec.paths()
    new_paths = new_spec.paths()
    changes: list[Change] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            changes.append(Change(path, "", "", "path_removed", BREAKING, f"path {path} was removed"))
            continue
        if path not in old_paths:
            changes.append(Change(path, "", "", "path_added", NON_BREAKING, f"path {path} was added"))
            continue
        old_item = old_spec.mapping(old_paths[path])
        new_item = new_spec.mapping(new_paths[path])
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                changes.append(Change(path, method, "", "method_removed", BREAKING,
                                      f"operation {route} was removed"))
            elif method in new_item and method not in old_item:
                changes.append(Change(path, method, "", "method_added", NON_BREAKING,
                                      f"operation {route} was added"))
            elif method in old_item:

                def emit(location: str, kind: str, severity: str, message: str) -> None:
                    changes.append(Change(path, method, location, kind, severity,
                                          f"{route}: {message}"))

                _compare_operation(old_spec, new_spec, old_item, new_item,
                                   old_item[method], new_item[method], emit)

    ordered = tuple(sorted(changes))
    return DiffReport(ordered, any(change.breaking for change in ordered))
