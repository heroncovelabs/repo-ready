"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the base and
candidate documents -- paths, HTTP methods, parameters, request body schemas
and responses -- and returns a :class:`DiffResult` holding one
:class:`Change` per difference plus a ``has_breaking_changes`` gate verdict.

Breaking changes:

* a removed path or operation;
* a new required parameter, or an optional parameter that became required;
* a new required request field, or an optional request field that became
  required, at any depth of the request schema;
* a removed request media type or response status code;
* a removed response property, a removed response media type, or a response
  property that is no longer required;
* a narrowed enum (values removed, or an enum added where there was none);
* a changed schema ``type``.

Additive changes -- new paths, operations, optional parameters, optional
request fields, response properties, status codes and enum values -- and
removed parameters or request fields are non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers such as ``#/components/schemas/Pet`` are resolved;
recursive schemas are compared once per pair of nodes.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the changed element inside the operation,
    e.g. ``parameters.query.limit``, ``requestBody.application/json.owner.name``
    or ``responses.200.application/json.items[].id``; it is ``""`` for path
    and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool = field(compare=False)
    message: str = field(compare=False)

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


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def emit(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(Change(path, method, location, kind, breaking, message))

    @staticmethod
    def resolve(document: Mapping, node: object) -> object:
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

    def compare(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.emit(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.emit(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.compare_path(
                    path, _mapping(base_paths[path]), _mapping(candidate_paths[path])
                )

    def compare_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.emit(path, method, "", "operation_removed", True, f"{route} was removed")
            elif method in candidate_item and method not in base_item:
                self.emit(path, method, "", "operation_added", False, f"{route} was added")
            elif method in base_item:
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

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict[tuple, Mapping]:
        """Map ``(in, name)`` to each effective parameter of an operation."""
        result: dict[tuple, Mapping] = {}
        shared = item.get("parameters") or []
        own = _mapping(item[method]).get("parameters") or []
        for entry in [*shared, *own]:
            parameter = _mapping(self.resolve(document, entry))
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    @staticmethod
    def required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def compare_parameters(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_params = self.parameters(self.base, base_item, method)
        candidate_params = self.parameters(self.candidate, candidate_item, method)
        for key in sorted(set(base_params) | set(candidate_params)):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_params:
                self.emit(path, method, location, "parameter_removed", False, f"{label} was removed")
                continue
            candidate_required = self.required(candidate_params[key])
            if key not in base_params:
                if candidate_required:
                    self.emit(
                        path, method, location, "required_parameter_added", True,
                        f"required {label} was added",
                    )
                else:
                    self.emit(
                        path, method, location, "optional_parameter_added", False,
                        f"optional {label} was added",
                    )
                continue
            if candidate_required and not self.required(base_params[key]):
                self.emit(
                    path, method, location, "parameter_became_required", True,
                    f"{label} became required",
                )
            self.compare_schema(
                path, method, location, _REQUEST,
                base_params[key].get("schema"), candidate_params[key].get("schema"), set(),
            )

    def compare_content(
        self, path: str, method: str, prefix: str, direction: str,
        base_content: Mapping, candidate_content: Mapping,
    ) -> None:
        for media_type in sorted(set(base_content) | set(candidate_content)):
            location = f"{prefix}.{media_type}"
            if media_type not in candidate_content:
                self.emit(
                    path, method, location, f"{direction}_media_type_removed", True,
                    f"{direction} media type {media_type} was removed",
                )
            elif media_type not in base_content:
                self.emit(
                    path, method, location, f"{direction}_media_type_added", False,
                    f"{direction} media type {media_type} was added",
                )
            else:
                self.compare_schema(
                    path, method, location, direction,
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    set(),
                )

    def compare_request_body(
        self, path: str, method: str, base_body: object, candidate_body: object
    ) -> None:
        base_body = _mapping(self.resolve(self.base, base_body))
        candidate_body = _mapping(self.resolve(self.candidate, candidate_body))
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit(
                path, method, "requestBody", "request_body_became_required", True,
                "request body became required",
            )
        self.compare_content(
            path, method, "requestBody", _REQUEST,
            _mapping(base_body.get("content")), _mapping(candidate_body.get("content")),
        )

    def compare_responses(
        self, path: str, method: str, base_responses: Mapping, candidate_responses: Mapping
    ) -> None:
        base_codes = {str(code): response for code, response in base_responses.items()}
        candidate_codes = {str(code): response for code, response in candidate_responses.items()}
        for code in sorted(set(base_codes) | set(candidate_codes)):
            location = f"responses.{code}"
            if code not in candidate_codes:
                self.emit(
                    path, method, location, "response_status_removed", True,
                    f"response status {code} was removed",
                )
            elif code not in base_codes:
                self.emit(
                    path, method, location, "response_status_added", False,
                    f"response status {code} was added",
                )
            else:
                base_response = _mapping(self.resolve(self.base, base_codes[code]))
                candidate_response = _mapping(self.resolve(self.candidate, candidate_codes[code]))
                self.compare_content(
                    path, method, location, _RESPONSE,
                    _mapping(base_response.get("content")),
                    _mapping(candidate_response.get("content")),
                )

    def compare_schema(
        self, path: str, method: str, location: str, direction: str,
        base_schema: object, candidate_schema: object, seen: set[tuple[int, int]],
    ) -> None:
        base_schema = self.resolve(self.base, base_schema)
        candidate_schema = self.resolve(self.candidate, candidate_schema)
        if not isinstance(base_schema, Mapping) or not isinstance(candidate_schema, Mapping):
            return
        pair = (id(base_schema), id(candidate_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type != candidate_type:
            self.emit(
                path, method, location, "type_changed", True,
                f"type changed from {base_type!r} to {candidate_type!r}",
            )
            return

        self.compare_enum(
            path, method, location, base_schema.get("enum"), candidate_schema.get("enum")
        )

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(set(base_props) | set(candidate_props)):
            field_location = f"{location}.{name}"
            if name not in candidate_props:
                breaking = direction == _RESPONSE
                self.emit(
                    path, method, field_location, f"{direction}_property_removed", breaking,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in base_props:
                if direction == _REQUEST and name in candidate_required:
                    self.emit(
                        path, method, field_location, "request_required_property_added", True,
                        f"required request property {name!r} was added",
                    )
                else:
                    self.emit(
                        path, method, field_location, f"{direction}_property_added", False,
                        f"{direction} property {name!r} was added",
                    )
            else:
                if direction == _REQUEST and name in candidate_required - base_required:
                    self.emit(
                        path, method, field_location, "request_property_became_required", True,
                        f"request property {name!r} became required",
                    )
                if direction == _RESPONSE and name in base_required - candidate_required:
                    self.emit(
                        path, method, field_location, "response_property_became_optional", True,
                        f"response property {name!r} is no longer required",
                    )
                self.compare_schema(
                    path, method, field_location, direction,
                    base_props[name], candidate_props[name], seen,
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.compare_schema(
                path, method, f"{location}[]", direction,
                base_schema["items"], candidate_schema["items"], seen,
            )

    def compare_enum(
        self, path: str, method: str, location: str, base_enum: object, candidate_enum: object
    ) -> None:
        if not isinstance(candidate_enum, list):
            return
        if not isinstance(base_enum, list):
            self.emit(
                path, method, location, "enum_narrowed", True,
                f"enum {candidate_enum!r} was added",
            )
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.emit(
                path, method, location, "enum_narrowed", True,
                f"enum values {removed!r} were removed",
            )
        if added:
            self.emit(
                path, method, location, "enum_widened", False,
                f"enum values {added!r} were added",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` with the changes sorted by path, method,
        location and kind; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return DiffResult(tuple(sorted(comparator.changes)))
