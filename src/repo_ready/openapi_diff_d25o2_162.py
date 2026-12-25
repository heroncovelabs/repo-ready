"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` compares a ``base`` and a
``candidate`` document (mappings, as returned by :func:`json.loads`) across a
subset of the specification:

* paths and their HTTP methods,
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``; path parameters are always required),
* request body schemas, per media type declared by both documents,
* response status codes and their schemas, per media type declared by both.

Schemas are compared recursively through ``properties`` and array ``items``,
checking ``type``, ``enum`` and ``required``.  Local ``$ref`` pointers are
resolved; composition keywords (``allOf``, ``oneOf``, ...) are not inspected.

A change is breaking when a client written against ``base`` may fail against
``candidate``: removed endpoints, methods and response status codes, newly
required parameters or request fields, narrowed enums, changed types and
removed response properties.  Additions of optional parameters, optional
request fields, response properties, endpoints and status codes are not.

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "Change",
    "DiffResult",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element within the operation, such as
    ``parameters.query.limit``, ``requestBody.application/json.address.city``
    or ``responses.200``; it is empty for path and method changes.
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
class DiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _require_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _resolve(document: Mapping, node: object, label: str) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    seen: set[str] = set()
    ref = None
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
    return node, ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, breaking: bool, location: str, message: str) -> None:
        self.changes.append(Change(kind, breaking, self.path, self.method, location, message))

    def run(self) -> DiffResult:
        base_paths = _require_mapping(self.base.get("paths") or {}, "base paths")
        candidate_paths = _require_mapping(self.candidate.get("paths") or {}, "candidate paths")
        for path in sorted(set(base_paths) | set(candidate_paths)):
            self.path, self.method = path, None
            if path not in candidate_paths:
                self.add("endpoint_removed", True, "", f"path {path} was removed")
            elif path not in base_paths:
                self.add("endpoint_added", False, "", f"path {path} was added")
            else:
                self.diff_path_item(
                    _require_mapping(base_paths[path], f"base path {path}"),
                    _require_mapping(candidate_paths[path], f"candidate path {path}"),
                )
        return DiffResult(tuple(sorted(self.changes, key=_sort_key)))

    def diff_path_item(self, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            base_op, candidate_op = base_item.get(method), candidate_item.get(method)
            if base_op is None and candidate_op is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if candidate_op is None:
                self.add("method_removed", True, "", f"operation {route} was removed")
            elif base_op is None:
                self.add("method_added", False, "", f"operation {route} was added")
            else:
                self.diff_parameters(
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.diff_request_body(base_op, candidate_op)
                self.diff_responses(base_op, candidate_op)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to each effective parameter of ``operation``."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters") or [], operation.get("parameters") or []):
            for entry in declared:
                parameter, _ = _resolve(document, entry, f"{self.path} parameter")
                parameter = _require_mapping(parameter, f"{self.path} parameter")
                result[(parameter.get("in", ""), parameter.get("name", ""))] = parameter
        return result

    def diff_parameters(
        self,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(set(base_params) | set(candidate_params)):
            location, name = key
            where = f"parameters.{location}.{name}"
            base_param, candidate_param = base_params.get(key), candidate_params.get(key)
            if candidate_param is None:
                self.add("parameter_removed", False, where, f"{location} parameter {name!r} was removed")
                continue
            required = location == "path" or candidate_param.get("required") is True
            if base_param is None:
                if required:
                    self.add(
                        "required_parameter_added", True, where,
                        f"required {location} parameter {name!r} was added",
                    )
                else:
                    self.add(
                        "optional_parameter_added", False, where,
                        f"optional {location} parameter {name!r} was added",
                    )
                continue
            was_required = location == "path" or base_param.get("required") is True
            if required and not was_required:
                self.add(
                    "parameter_became_required", True, where,
                    f"{location} parameter {name!r} became required",
                )
            if "schema" in base_param and "schema" in candidate_param:
                self.diff_schema(
                    base_param["schema"], candidate_param["schema"], where, "request", frozenset()
                )

    def diff_request_body(self, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body, _ = _resolve(self.base, base_op.get("requestBody") or {}, self.path)
        candidate_body, _ = _resolve(self.candidate, candidate_op.get("requestBody") or {}, self.path)
        self.diff_content(base_body, candidate_body, "requestBody", "request")

    def diff_responses(self, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = {str(code): value for code, value in (base_op.get("responses") or {}).items()}
        candidate_responses = {
            str(code): value for code, value in (candidate_op.get("responses") or {}).items()
        }
        for code in sorted(set(base_responses) | set(candidate_responses)):
            where = f"responses.{code}"
            if code not in candidate_responses:
                self.add("response_status_removed", True, where, f"response status {code} was removed")
            elif code not in base_responses:
                self.add("response_status_added", False, where, f"response status {code} was added")
            else:
                base_response, _ = _resolve(self.base, base_responses[code], self.path)
                candidate_response, _ = _resolve(self.candidate, candidate_responses[code], self.path)
                self.diff_content(base_response, candidate_response, where, "response")

    def diff_content(self, base: object, candidate: object, where: str, direction: str) -> None:
        base_content = _require_mapping(base, where).get("content") or {}
        candidate_content = _require_mapping(candidate, where).get("content") or {}
        for media_type in sorted(set(base_content) & set(candidate_content)):
            base_schema = base_content[media_type].get("schema")
            candidate_schema = candidate_content[media_type].get("schema")
            if base_schema is not None and candidate_schema is not None:
                self.diff_schema(
                    base_schema, candidate_schema, f"{where}.{media_type}", direction, frozenset()
                )

    def diff_schema(
        self,
        base_node: object,
        candidate_node: object,
        where: str,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base, base_ref = _resolve(self.base, base_node, where)
        candidate, candidate_ref = _resolve(self.candidate, candidate_node, where)
        if base_ref is not None or candidate_ref is not None:
            if (base_ref, candidate_ref) in seen:
                return
            seen = seen | {(base_ref, candidate_ref)}
        base = _require_mapping(base, f"base schema {where}")
        candidate = _require_mapping(candidate, f"candidate schema {where}")

        base_type, candidate_type = base.get("type"), candidate.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.add(
                "type_changed", True, where,
                f"type of {where} changed from {base_type!r} to {candidate_type!r}",
            )
            return

        self.diff_enum(base, candidate, where)
        self.diff_properties(base, candidate, where, direction, seen)
        if "items" in base and "items" in candidate:
            self.diff_schema(base["items"], candidate["items"], f"{where}[]", direction, seen)

    def diff_enum(self, base: Mapping, candidate: Mapping, where: str) -> None:
        base_enum, candidate_enum = base.get("enum"), candidate.get("enum")
        if candidate_enum is None:
            if base_enum is not None:
                self.add("enum_widened", False, where, f"enum restriction on {where} was removed")
            return
        if base_enum is None:
            self.add("enum_narrowed", True, where, f"enum restriction on {where} was added")
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.add("enum_narrowed", True, where, f"enum values {removed!r} removed from {where}")
        if added:
            self.add("enum_widened", False, where, f"enum values {added!r} added to {where}")

    def diff_properties(
        self,
        base: Mapping,
        candidate: Mapping,
        where: str,
        direction: str,
        seen: frozenset[tuple[str | None, str | None]],
    ) -> None:
        base_props = base.get("properties") or {}
        candidate_props = candidate.get("properties") or {}
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        request = direction == "request"
        for name in sorted(set(base_props) | set(candidate_props)):
            field = f"{where}.{name}"
            if name not in candidate_props:
                if request:
                    self.add("request_field_removed", False, field, f"request field {field} was removed")
                else:
                    self.add(
                        "response_property_removed", True, field,
                        f"response property {field} was removed",
                    )
            elif name not in base_props:
                if not request:
                    self.add(
                        "response_property_added", False, field,
                        f"response property {field} was added",
                    )
                elif name in candidate_required:
                    self.add(
                        "required_field_added", True, field,
                        f"required request field {field} was added",
                    )
                else:
                    self.add(
                        "optional_field_added", False, field,
                        f"optional request field {field} was added",
                    )
            else:
                if request and name in candidate_required and name not in base_required:
                    self.add(
                        "field_became_required", True, field,
                        f"request field {field} became required",
                    )
                self.diff_schema(base_props[name], candidate_props[name], field, direction, seen)


def _sort_key(change: Change) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document, its ``paths``, a path item, a parameter,
            a response or a schema is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    base = _require_mapping(base, "base")
    candidate = _require_mapping(candidate, "candidate")
    return _Differ(base, candidate).run()
