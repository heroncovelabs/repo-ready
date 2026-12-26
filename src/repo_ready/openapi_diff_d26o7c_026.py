"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` walks a subset of the OpenAPI
3.x object model in a *base* and a *candidate* document:

* ``paths`` and the HTTP methods (operations) under each path;
* operation parameters, keyed by location (``in``) and name, merged from
  the path item and the operation (the operation wins);
* the ``requestBody`` schema of every media type present in both documents;
* response status codes and the response body schema of every media type
  present in both documents.

Schemas are compared recursively through ``properties`` and ``items``;
local ``$ref`` pointers (``#/...``) are resolved, and recursive schemas are
visited once per pair.  Every difference becomes an :class:`ApiChange` whose
``kind`` is classified as breaking or not by :data:`CHANGE_KINDS`.

Breaking: removed paths, operations and response codes, new required
parameters and request fields (or existing ones becoming required), a
request body becoming required, narrowed enums, changed schema types and
removed response properties.  Additive optional parameters and fields, new
endpoints and response codes, widened enums and relaxed requirements are
non-breaking.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order, path-level
changes first), location and kind, so the result depends only on the
documents' contents.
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

#: Every change kind mapped to whether it is breaking.
CHANGE_KINDS: Mapping[str, bool] = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_became_required": True,
    "parameter_became_optional": False,
    "parameter_removed": False,
    "request_body_became_required": True,
    "required_request_property_added": True,
    "optional_request_property_added": False,
    "request_property_became_required": True,
    "request_property_became_optional": False,
    "request_property_removed": False,
    "enum_narrowed": True,
    "enum_widened": False,
    "type_changed": True,
    "response_removed": True,
    "response_added": False,
    "response_property_removed": True,
    "response_property_added": False,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` pinpoints the change inside the operation, for
    example ``parameter[query:limit]``, ``request[application/json].user.name``
    or ``response[200][application/json].items[].id``; it is ``""`` for
    path and operation changes.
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
    """Sorted changes and the gate verdict derived from them."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers until a non-reference node is reached."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported: {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref chain at {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolvable $ref {ref!r}")
            node = node[token]
    return _mapping(node)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(
        self, kind: str, path: str, method: str | None, location: str, message: str
    ) -> None:
        self.changes.append(
            ApiChange(kind, CHANGE_KINDS[kind], path, method, location, message)
        )

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.emit("path_removed", path, None, "", f"path {path} was removed")
            elif path not in base_paths:
                self.emit("path_added", path, None, "", f"path {path} was added")
            else:
                self.diff_path_item(
                    path,
                    _resolve(self.base, base_paths[path]),
                    _resolve(self.candidate, candidate_paths[path]),
                )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.emit("operation_removed", path, method, "", f"{label} was removed")
            elif method in candidate_item and method not in base_item:
                self.emit("operation_added", path, method, "", f"{label} was added")
            elif method in base_item:
                base_op = _resolve(self.base, base_item[method])
                candidate_op = _resolve(self.candidate, candidate_item[method])
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.diff_request_body(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = _resolve(document, raw)
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                merged[(location, name)] = parameter
        return merged

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: Mapping[tuple[str, str], Mapping],
        candidate_params: Mapping[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(base_params.keys() | candidate_params.keys()):
            where = f"parameter[{key[0]}:{key[1]}]"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_params:
                self.emit("parameter_removed", path, method, where, f"{label} was removed")
                continue
            now_required = _is_required(candidate_params[key])
            if key not in base_params:
                kind = "required_parameter_added" if now_required else "optional_parameter_added"
                state = "required" if now_required else "optional"
                self.emit(kind, path, method, where, f"{state} {label} was added")
                continue
            was_required = _is_required(base_params[key])
            if now_required and not was_required:
                kind = "parameter_became_required"
                self.emit(kind, path, method, where, f"{label} is now required")
            elif was_required and not now_required:
                kind = "parameter_became_optional"
                self.emit(kind, path, method, where, f"{label} is now optional")
            self.diff_schema(
                path,
                method,
                where,
                _REQUEST,
                base_params[key].get("schema"),
                candidate_params[key].get("schema"),
                frozenset(),
            )

    def diff_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody"))
        candidate_body = _resolve(self.candidate, candidate_op.get("requestBody"))
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit(
                "request_body_became_required", path, method, "request", "request body is now required"
            )
        self.diff_content(path, method, "request", _REQUEST, base_body, candidate_body)

    def diff_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        codes = {str(code) for code in base_responses} | {str(code) for code in candidate_responses}
        base_by_code = {str(code): value for code, value in base_responses.items()}
        candidate_by_code = {str(code): value for code, value in candidate_responses.items()}
        for code in sorted(codes):
            where = f"response[{code}]"
            if code not in candidate_by_code:
                self.emit("response_removed", path, method, where, f"response {code} was removed")
            elif code not in base_by_code:
                self.emit("response_added", path, method, where, f"response {code} was added")
            else:
                self.diff_content(
                    path,
                    method,
                    where,
                    _RESPONSE,
                    _resolve(self.base, base_by_code[code]),
                    _resolve(self.candidate, candidate_by_code[code]),
                )

    def diff_content(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        base_holder: Mapping,
        candidate_holder: Mapping,
    ) -> None:
        base_content = _mapping(base_holder.get("content"))
        candidate_content = _mapping(candidate_holder.get("content"))
        for media in sorted(base_content.keys() & candidate_content.keys()):
            self.diff_schema(
                path,
                method,
                f"{where}[{media}]",
                direction,
                _mapping(base_content[media]).get("schema"),
                _mapping(candidate_content[media]).get("schema"),
                frozenset(),
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        base_raw: object,
        candidate_raw: object,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        base_schema = _resolve(self.base, base_raw)
        candidate_schema = _resolve(self.candidate, candidate_raw)
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.emit(
                "type_changed",
                path,
                method,
                where,
                f"type changed from {base_type!r} to {candidate_type!r}",
            )
            return
        self.diff_enum(path, method, where, base_schema, candidate_schema)

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{where}.{name}"
            label = f"{direction} property {name!r}"
            if name not in candidate_props:
                kind = f"{direction}_property_removed"
                self.emit(kind, path, method, field, f"{label} was removed")
            elif name not in base_props:
                if direction == _RESPONSE:
                    kind = "response_property_added"
                elif name in candidate_required:
                    kind = "required_request_property_added"
                else:
                    kind = "optional_request_property_added"
                self.emit(kind, path, method, field, f"{label} was added")
            else:
                if direction == _REQUEST:
                    if name in candidate_required and name not in base_required:
                        kind = "request_property_became_required"
                        self.emit(kind, path, method, field, f"{label} is now required")
                    elif name in base_required and name not in candidate_required:
                        kind = "request_property_became_optional"
                        self.emit(kind, path, method, field, f"{label} is now optional")
                self.diff_schema(
                    path, method, field, direction, base_props[name], candidate_props[name], seen
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.diff_schema(
                path,
                method,
                f"{where}[]",
                direction,
                base_schema["items"],
                candidate_schema["items"],
                seen,
            )

    def diff_enum(
        self, path: str, method: str, where: str, base_schema: Mapping, candidate_schema: Mapping
    ) -> None:
        base_enum, candidate_enum = base_schema.get("enum"), candidate_schema.get("enum")
        if base_enum is None and candidate_enum is None:
            return
        if candidate_enum is not None and base_enum is None:
            self.emit("enum_narrowed", path, method, where, "enum restriction was added")
            return
        if candidate_enum is None:
            self.emit("enum_widened", path, method, where, "enum restriction was removed")
            return
        removed = sorted(repr(value) for value in base_enum if value not in candidate_enum)
        added = sorted(repr(value) for value in candidate_enum if value not in base_enum)
        if removed:
            message = f"enum values removed: {', '.join(removed)}"
            self.emit("enum_narrowed", path, method, where, message)
        if added:
            message = f"enum values added: {', '.join(added)}"
            self.emit("enum_widened", path, method, where, message)


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("required") is True or parameter.get("in") == "path"


def _sort_key(change: ApiChange) -> tuple[str, int, str, str, str]:
    method_rank = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method_rank, change.location, change.kind, change.message)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be OpenAPI documents (mappings)")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
