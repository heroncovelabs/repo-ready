"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec in a
``base`` and a ``candidate`` document -- paths, HTTP methods, parameters, the
request body schema and the response status codes and schemas -- and returns
an :class:`OpenApiDiff` holding one :class:`ApiChange` per difference plus a
``has_breaking_changes`` gate verdict.

A change is breaking when an existing client can stop working: something it
calls or reads disappears (endpoint, method, status code, response property),
it must send something it did not have to send before (required parameter,
required request field or body), an enum loses values, or a schema's ``type``
changes.  Additions a client may ignore are non-breaking.  :data:`CHANGE_KINDS`
maps every kind to its classification.

Schemas are compared recursively through ``properties`` and array ``items``;
the ``location`` of a nested change is a dotted path such as
``request.address.city`` or ``response.200.items[].id``.  Local ``$ref``
pointers (``#/components/...``) are resolved, and recursive schemas are
compared once per pair of referenced objects.  The request schema is the
``application/json`` media type, or the first media type by name if absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Every change kind, mapped to whether it is breaking.
CHANGE_KINDS: dict[str, bool] = {
    "endpoint_removed": True,
    "endpoint_added": False,
    "method_removed": True,
    "method_added": False,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_became_required": True,
    "parameter_removed": False,
    "request_body_became_required": True,
    "required_request_field_added": True,
    "request_field_added": False,
    "request_field_became_required": True,
    "request_field_removed": False,
    "response_status_removed": True,
    "response_status_added": False,
    "response_field_removed": True,
    "response_field_added": False,
    "enum_narrowed": True,
    "enum_widened": False,
    "type_changed": True,
}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for endpoint-level
    changes.  ``location`` names the parameter, schema field or response
    inside the operation, empty for endpoint and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes, sorted by path, method, location and kind."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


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


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, CHANGE_KINDS[kind], message))

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add(path, "", "", "endpoint_removed", f"endpoint {path} was removed")
            elif path not in base_paths:
                self.add(path, "", "", "endpoint_added", f"endpoint {path} was added")
            else:
                self.compare_path(
                    path, _mapping(base_paths[path]), _mapping(candidate_paths[path])
                )

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.add(path, method, "", "method_removed", f"{route} was removed")
            elif method in candidate_item and method not in base_item:
                self.add(path, method, "", "method_added", f"{route} was added")
            elif method in base_item:
                base_op = _mapping(_resolve(self.base, base_item[method]))
                candidate_op = _mapping(_resolve(self.candidate, candidate_item[method]))
                self.compare_parameters(
                    path, method,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.compare_request_body(path, method, base_op, candidate_op)
                self.compare_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameters of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(base_params.keys() | candidate_params.keys()):
            location, name = key
            where = f"parameter.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in candidate_params:
                self.add(path, method, where, "parameter_removed", f"{route}: {label} was removed")
                continue
            now_required = _is_required(candidate_params[key])
            if key not in base_params:
                kind = "required_parameter_added" if now_required else "optional_parameter_added"
                state = "required" if now_required else "optional"
                self.add(path, method, where, kind, f"{route}: {state} {label} was added")
                continue
            if now_required and not _is_required(base_params[key]):
                self.add(
                    path, method, where, "parameter_became_required",
                    f"{route}: {label} became required",
                )
            self.compare_schema(
                path, method, where, "request",
                base_params[key].get("schema"), candidate_params[key].get("schema"), set(),
            )

    def compare_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_body = _mapping(_resolve(self.base, base_op.get("requestBody")))
        candidate_body = _mapping(_resolve(self.candidate, candidate_op.get("requestBody")))
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.add(
                path, method, "request", "request_body_became_required",
                f"{method.upper()} {path}: request body became required",
            )
        self.compare_schema(
            path, method, "request", "request",
            _media_schema(base_body), _media_schema(candidate_body), set(),
        )

    def compare_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_op.get("responses")).items()
        }
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            where = f"response.{status}"
            if status not in candidate_responses:
                self.add(
                    path, method, where, "response_status_removed",
                    f"{route}: response {status} was removed",
                )
            elif status not in base_responses:
                self.add(
                    path, method, where, "response_status_added",
                    f"{route}: response {status} was added",
                )
            else:
                base_response = _mapping(_resolve(self.base, base_responses[status]))
                candidate_response = _mapping(
                    _resolve(self.candidate, candidate_responses[status])
                )
                self.compare_schema(
                    path, method, where, "response",
                    _media_schema(base_response), _media_schema(candidate_response), set(),
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        base_schema: object,
        candidate_schema: object,
        seen: set[tuple[int, int]],
    ) -> None:
        """Record differences between two schemas; ``direction`` is request or response."""
        base_schema = _mapping(_resolve(self.base, base_schema))
        candidate_schema = _mapping(_resolve(self.candidate, candidate_schema))
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}
        route = f"{method.upper()} {path}"

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                path, method, where, "type_changed",
                f"{route}: {where} type changed from {base_type!r} to {candidate_type!r}",
            )

        base_enum, candidate_enum = base_schema.get("enum"), candidate_schema.get("enum")
        if isinstance(base_enum, list) and isinstance(candidate_enum, list):
            removed = [value for value in base_enum if value not in candidate_enum]
            added = [value for value in candidate_enum if value not in base_enum]
            if removed:
                self.add(
                    path, method, where, "enum_narrowed",
                    f"{route}: {where} enum no longer allows {removed!r}",
                )
            if added:
                self.add(
                    path, method, where, "enum_widened",
                    f"{route}: {where} enum now allows {added!r}",
                )

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{where}.{name}"
            if name not in candidate_props:
                self.add(
                    path, method, field, f"{direction}_field_removed",
                    f"{route}: {direction} field {field} was removed",
                )
            elif name not in base_props:
                if direction == "request" and name in candidate_required:
                    self.add(
                        path, method, field, "required_request_field_added",
                        f"{route}: required request field {field} was added",
                    )
                else:
                    self.add(
                        path, method, field, f"{direction}_field_added",
                        f"{route}: {direction} field {field} was added",
                    )
            else:
                if (
                    direction == "request"
                    and name in candidate_required
                    and name not in base_required
                ):
                    self.add(
                        path, method, field, "request_field_became_required",
                        f"{route}: request field {field} became required",
                    )
                self.compare_schema(
                    path, method, field, direction,
                    base_props[name], candidate_props[name], seen,
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.compare_schema(
                path, method, f"{where}[]", direction,
                base_schema["items"], candidate_schema["items"], seen,
            )


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _media_schema(body: Mapping) -> object:
    """Return the ``application/json`` schema of a body, else the first by media type."""
    content = _mapping(body.get("content"))
    if "application/json" in content:
        return _mapping(content["application/json"]).get("schema")
    for media_type in sorted(content):
        return _mapping(content[media_type]).get("schema")
    return None


def _sort_key(change: ApiChange) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from ``json.loads``).
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose changes are sorted by path, method,
        location and kind, so the result depends only on the documents.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular without reaching an object.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=_sort_key)))
