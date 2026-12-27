"""Compare two OpenAPI 3.x documents and classify the changes between them.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON-like request body schemas and response
status codes and schemas -- and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per difference.

Breaking changes (``severity == "breaking"``):

``path_removed`` / ``operation_removed``
    An endpoint the base declares and the candidate does not.
``required_parameter_added`` / ``parameter_became_required``
    A parameter the candidate requires and the base did not.
``required_request_field_added`` / ``request_field_became_required``
    A request schema property the candidate requires and the base did not.
``enum_narrowed``
    A request field or parameter that no longer accepts some enum value.
``response_status_removed`` / ``response_property_removed``
    A response clients relied on that the candidate no longer returns.

Non-breaking changes (``severity == "non_breaking"``): ``path_added``,
``operation_added``, ``optional_parameter_added``,
``optional_request_field_added``, ``enum_widened``, ``response_status_added``
and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers are resolved and recursive schemas are visited once.
Request bodies and responses are compared per media type present in both
documents.  ``location`` names the changed element inside the operation, for
example ``requestBody.application/json.address.zip`` or
``responses.200.application/json.items[].id``.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` is ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted changes between two documents plus the gate verdict."""

    changes: tuple[ApiChange, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return bool(self.breaking_changes)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes going from ``base`` to ``candidate``."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return OpenApiDiff(tuple(sorted(differ.changes)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node`` to the referenced mapping."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            return {}
        seen.add(ref)
        target: object = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[part]
        node = target
    return _mapping(node)


def _join(location: str, name: str) -> str:
    return f"{location}.{name}" if location else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def emit(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - candidate_paths.keys():
            self.emit(BREAKING, "path_removed", path, "", "", f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self.emit(NON_BREAKING, "path_added", path, "", "", f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self.diff_path_item(
                path,
                _resolve(self.base, base_paths[path]),
                _resolve(self.candidate, candidate_paths[path]),
            )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            if in_base and not in_candidate:
                self.emit(
                    BREAKING, "operation_removed", path, method, "",
                    f"{method.upper()} {path} was removed",
                )
            elif in_candidate and not in_base:
                self.emit(
                    NON_BREAKING, "operation_added", path, method, "",
                    f"{method.upper()} {path} was added",
                )
            elif in_base:
                base_op = _resolve(self.base, base_item[method])
                candidate_op = _resolve(self.candidate, candidate_item[method])
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.diff_request_body(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(
        document: Mapping, path_item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (path_item, operation):
            for raw in source.get("parameters") or ():
                parameter = _resolve(document, raw)
                key = (str(parameter.get("in", "")), str(parameter.get("name", "")))
                merged[key] = parameter
        return merged

    @staticmethod
    def is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key, parameter in candidate_params.items():
            location = f"parameters.{key[0]}.{key[1]}"
            required = self.is_required(parameter)
            if key not in base_params:
                if required:
                    self.emit(
                        BREAKING, "required_parameter_added", path, method, location,
                        f"required {key[0]} parameter {key[1]!r} was added",
                    )
                else:
                    self.emit(
                        NON_BREAKING, "optional_parameter_added", path, method, location,
                        f"optional {key[0]} parameter {key[1]!r} was added",
                    )
                continue
            if required and not self.is_required(base_params[key]):
                self.emit(
                    BREAKING, "parameter_became_required", path, method, location,
                    f"{key[0]} parameter {key[1]!r} became required",
                )
            self.diff_schema(
                path, method, location, _REQUEST,
                base_params[key].get("schema"), parameter.get("schema"), frozenset(),
            )

    def diff_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_content = _mapping(_resolve(self.base, base_op.get("requestBody")).get("content"))
        candidate_content = _mapping(
            _resolve(self.candidate, candidate_op.get("requestBody")).get("content")
        )
        for media_type in sorted(base_content.keys() & candidate_content.keys()):
            self.diff_schema(
                path, method, f"requestBody.{media_type}", _REQUEST,
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                frozenset(),
            )

    def diff_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_op.get("responses")).items()
        }
        for status in base_responses.keys() - candidate_responses.keys():
            self.emit(
                BREAKING, "response_status_removed", path, method, f"responses.{status}",
                f"response status {status} was removed",
            )
        for status in candidate_responses.keys() - base_responses.keys():
            self.emit(
                NON_BREAKING, "response_status_added", path, method, f"responses.{status}",
                f"response status {status} was added",
            )
        for status in base_responses.keys() & candidate_responses.keys():
            base_content = _mapping(
                _resolve(self.base, base_responses[status]).get("content")
            )
            candidate_content = _mapping(
                _resolve(self.candidate, candidate_responses[status]).get("content")
            )
            for media_type in base_content.keys() & candidate_content.keys():
                self.diff_schema(
                    path, method, f"responses.{status}.{media_type}", _RESPONSE,
                    _mapping(base_content[media_type]).get("schema"),
                    _mapping(candidate_content[media_type]).get("schema"),
                    frozenset(),
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        direction: str,
        base_node: object,
        candidate_node: object,
        visiting: frozenset,
    ) -> None:
        refs = (_mapping(base_node).get("$ref"), _mapping(candidate_node).get("$ref"))
        if refs != (None, None):
            if refs in visiting:
                return
            visiting = visiting | {refs}
        base = _resolve(self.base, base_node)
        candidate = _resolve(self.candidate, candidate_node)

        if direction == _REQUEST:
            self.diff_enum(path, method, location, base, candidate)
            self.diff_request_properties(path, method, location, base, candidate, visiting)
        else:
            self.diff_response_properties(path, method, location, base, candidate, visiting)
        if "items" in base and "items" in candidate:
            self.diff_schema(
                path, method, f"{location}[]", direction,
                base["items"], candidate["items"], visiting,
            )

    def diff_enum(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping
    ) -> None:
        # A schema without ``enum`` accepts any value of its type.
        if "enum" not in candidate:
            return
        candidate_enum = list(candidate["enum"])
        if "enum" not in base:
            self.emit(
                BREAKING, "enum_narrowed", path, method, location,
                f"values restricted to {sorted(map(repr, candidate_enum))}",
            )
            return
        base_enum = list(base["enum"])
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.emit(
                BREAKING, "enum_narrowed", path, method, location,
                f"enum values removed: {sorted(map(repr, removed))}",
            )
        if added:
            self.emit(
                NON_BREAKING, "enum_widened", path, method, location,
                f"enum values added: {sorted(map(repr, added))}",
            )

    def diff_request_properties(
        self,
        path: str,
        method: str,
        location: str,
        base: Mapping,
        candidate: Mapping,
        visiting: frozenset,
    ) -> None:
        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in candidate_props.keys() - base_props.keys():
            field_location = _join(location, name)
            if name in candidate_required:
                self.emit(
                    BREAKING, "required_request_field_added", path, method, field_location,
                    f"required request field {name!r} was added",
                )
            else:
                self.emit(
                    NON_BREAKING, "optional_request_field_added", path, method,
                    field_location, f"optional request field {name!r} was added",
                )
        for name in base_props.keys() & candidate_props.keys():
            field_location = _join(location, name)
            if name in candidate_required and name not in base_required:
                self.emit(
                    BREAKING, "request_field_became_required", path, method, field_location,
                    f"request field {name!r} became required",
                )
            self.diff_schema(
                path, method, field_location, _REQUEST,
                base_props[name], candidate_props[name], visiting,
            )

    def diff_response_properties(
        self,
        path: str,
        method: str,
        location: str,
        base: Mapping,
        candidate: Mapping,
        visiting: frozenset,
    ) -> None:
        base_props = _mapping(base.get("properties"))
        candidate_props = _mapping(candidate.get("properties"))
        for name in base_props.keys() - candidate_props.keys():
            self.emit(
                BREAKING, "response_property_removed", path, method, _join(location, name),
                f"response property {name!r} was removed",
            )
        for name in candidate_props.keys() - base_props.keys():
            self.emit(
                NON_BREAKING, "response_property_added", path, method, _join(location, name),
                f"response property {name!r} was added",
            )
        for name in base_props.keys() & candidate_props.keys():
            self.diff_schema(
                path, method, _join(location, name), _RESPONSE,
                base_props[name], candidate_props[name], visiting,
            )
