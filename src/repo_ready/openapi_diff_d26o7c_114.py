"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec,
the ``paths`` of a ``base`` and a ``candidate`` document, and reports one
:class:`Change` per difference it understands:

========================= ============ =========================================
kind                      breaking     meaning
========================= ============ =========================================
``endpoint_removed``      yes          a path is gone (its methods are implied)
``endpoint_added``        no           a new path
``method_removed``        yes          a kept path lost an HTTP method
``method_added``          no           a kept path gained an HTTP method
``required_param_added``  yes          a parameter is required now, not before
``optional_param_added``  no           a new optional parameter
``request_body_required`` yes          the request body is required now
``required_field_added``  yes          a request property is required now
``optional_field_added``  no           a new optional request property
``enum_narrowed``         yes          enum values removed, or an enum imposed
``enum_widened``          no           enum values added, or the enum dropped
``response_removed``      yes          a response status code is gone
``response_added``        no           a new response status code
``response_field_removed`` yes         a response property is gone
``response_field_added``  no           a new response property
========================= ============ =========================================

Schemas are compared recursively through ``properties`` and array ``items``,
so nested changes are reported with a dotted ``location`` such as
``request.body.address.zip`` or ``response.200.body.items[].id``.  Each
request body or response uses its ``application/json`` schema, or else the
schema of its first media type in sorted order.  Local ``$ref`` pointers are
resolved, and recursive schemas are compared once per pair of references.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order, path-level
changes first), location and kind, so the result depends only on the
documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "Change",
    "OpenApiDiff",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "method_removed",
        "required_param_added",
        "request_body_required",
        "required_field_added",
        "enum_narrowed",
        "response_removed",
        "response_field_removed",
    }
)


@dataclass(frozen=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the parameter, body field or response the
    change concerns, or is ``""`` for endpoint and method changes.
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
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when the candidate breaks existing clients."""
        return any(change.breaking for change in self.changes)


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last pointer."""
    ref = None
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
    return node, ref


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _enum_values(schema: Mapping) -> dict[str, object] | None:
    """Map each enum value's canonical JSON to the value, or ``None``."""
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return None
    return {json.dumps(value, sort_keys=True): value for value in enum}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def emit(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(
            Change(path, method, location, kind, kind in _BREAKING_KINDS, message)
        )

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.emit(path, "", "", "endpoint_removed", f"path {path} was removed")
            elif path not in base_paths:
                self.emit(path, "", "", "endpoint_added", f"path {path} was added")
            else:
                self.compare_path(
                    path, _mapping(base_paths[path]), _mapping(candidate_paths[path])
                )

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            route = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.emit(path, method, "", "method_removed", f"{route} was removed")
            elif in_candidate and not in_base:
                self.emit(path, method, "", "method_added", f"{route} was added")
            elif in_base:
                self.compare_parameters(path, method, base_item, candidate_item)
                self.compare_request_body(
                    path,
                    method,
                    _mapping(base_item[method]).get("requestBody"),
                    _mapping(candidate_item[method]).get("requestBody"),
                )
                self.compare_responses(
                    path,
                    method,
                    _mapping(_mapping(base_item[method]).get("responses")),
                    _mapping(_mapping(candidate_item[method]).get("responses")),
                )

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), _mapping(item[method]).get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = _mapping(_resolve(document, entry)[0])
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def compare_parameters(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_params = self.parameters(self.base, base_item, method)
        candidate_params = self.parameters(self.candidate, candidate_item, method)
        route = f"{method.upper()} {path}"
        for key, parameter in candidate_params.items():
            location = f"parameter.{key[0]}.{key[1]}"
            required = key[0] == "path" or parameter.get("required") is True
            old = base_params.get(key)
            was_required = old is not None and (key[0] == "path" or old.get("required") is True)
            if required and not was_required:
                self.emit(
                    path, method, location, "required_param_added",
                    f"{route} now requires {key[0]} parameter {key[1]!r}",
                )
            elif old is None:
                self.emit(
                    path, method, location, "optional_param_added",
                    f"{route} accepts new optional {key[0]} parameter {key[1]!r}",
                )
            if old is not None:
                self.compare_schema(
                    path, method, location, old.get("schema"), parameter.get("schema"),
                    request=True, seen=frozenset(),
                )

    def compare_request_body(
        self, path: str, method: str, base_body: object, candidate_body: object
    ) -> None:
        base_body = _mapping(_resolve(self.base, base_body)[0])
        candidate_body = _mapping(_resolve(self.candidate, candidate_body)[0])
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit(
                path, method, "request.body", "request_body_required",
                f"{method.upper()} {path} now requires a request body",
            )
        self.compare_schema(
            path, method, "request.body",
            _content_schema(base_body), _content_schema(candidate_body),
            request=True, seen=frozenset(),
        )

    def compare_responses(
        self, path: str, method: str, base_responses: Mapping, candidate_responses: Mapping
    ) -> None:
        base_codes = {str(code): response for code, response in base_responses.items()}
        candidate_codes = {str(code): response for code, response in candidate_responses.items()}
        route = f"{method.upper()} {path}"
        for code in sorted(set(base_codes) | set(candidate_codes)):
            location = f"response.{code}"
            if code not in candidate_codes:
                self.emit(
                    path, method, location, "response_removed",
                    f"{route} no longer returns status {code}",
                )
            elif code not in base_codes:
                self.emit(
                    path, method, location, "response_added",
                    f"{route} may now return status {code}",
                )
            else:
                self.compare_schema(
                    path, method, f"{location}.body",
                    _content_schema(_mapping(_resolve(self.base, base_codes[code])[0])),
                    _content_schema(_mapping(_resolve(self.candidate, candidate_codes[code])[0])),
                    request=False, seen=frozenset(),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: object,
        candidate_schema: object,
        *,
        request: bool,
        seen: frozenset,
    ) -> None:
        base_schema, base_ref = _resolve(self.base, base_schema)
        candidate_schema, candidate_ref = _resolve(self.candidate, candidate_schema)
        if base_ref is not None and candidate_ref is not None:
            if (base_ref, candidate_ref) in seen:
                return
            seen = seen | {(base_ref, candidate_ref)}
        base_schema, candidate_schema = _mapping(base_schema), _mapping(candidate_schema)
        if not base_schema or not candidate_schema:
            return

        self.compare_enum(path, method, location, base_schema, candidate_schema)

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(set(base_props) | set(candidate_props)):
            field = f"{location}.{name}"
            if request:
                newly_required = name in candidate_required and (
                    name not in base_props or name not in base_required
                )
                if name in candidate_props and newly_required:
                    self.emit(
                        path, method, field, "required_field_added",
                        f"request field {field} is now required",
                    )
                elif name not in base_props:
                    self.emit(
                        path, method, field, "optional_field_added",
                        f"request accepts new optional field {field}",
                    )
            elif name not in candidate_props:
                self.emit(
                    path, method, field, "response_field_removed",
                    f"response field {field} was removed",
                )
            elif name not in base_props:
                self.emit(
                    path, method, field, "response_field_added",
                    f"response field {field} was added",
                )
            if name in base_props and name in candidate_props:
                self.compare_schema(
                    path, method, field, base_props[name], candidate_props[name],
                    request=request, seen=seen,
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.compare_schema(
                path, method, f"{location}[]", base_schema["items"], candidate_schema["items"],
                request=request, seen=seen,
            )

    def compare_enum(
        self, path: str, method: str, location: str, base_schema: Mapping, candidate_schema: Mapping
    ) -> None:
        base_enum = _enum_values(base_schema)
        candidate_enum = _enum_values(candidate_schema)
        if base_enum is None and candidate_enum is None:
            return
        if base_enum is None:
            self.emit(
                path, method, location, "enum_narrowed",
                f"{location} is now restricted to an enum",
            )
            return
        if candidate_enum is None:
            self.emit(
                path, method, location, "enum_widened",
                f"{location} is no longer restricted to an enum",
            )
            return
        removed = sorted(set(base_enum) - set(candidate_enum))
        added = sorted(set(candidate_enum) - set(base_enum))
        if removed:
            self.emit(
                path, method, location, "enum_narrowed",
                f"{location} no longer allows {', '.join(removed)}",
            )
        if added:
            self.emit(
                path, method, location, "enum_widened",
                f"{location} now also allows {', '.join(added)}",
            )


def _content_schema(container: Mapping) -> object:
    """Return the JSON schema of a request body or response, if any."""
    content = _mapping(container.get("content"))
    if "application/json" in content:
        return _mapping(content["application/json"]).get("schema")
    for media_type in sorted(content):
        schema = _mapping(content[media_type]).get("schema")
        if schema is not None:
            return schema
    return None


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
