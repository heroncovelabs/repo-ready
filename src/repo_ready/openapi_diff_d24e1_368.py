"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` across a subset of the specification: paths, HTTP
methods, parameters, request body schemas and responses.  It returns an
:class:`OpenApiDiff` whose ``changes`` are :class:`OpenApiChange` records
and whose ``has_breaking_changes`` is the gate verdict.

Breaking changes:

``endpoint_removed``
    A path ``base`` declares and ``candidate`` does not.  Its operations are
    not reported separately.
``operation_removed``
    An HTTP method a kept path no longer declares.
``parameter_required``
    A parameter the candidate requires that ``base`` did not: a new required
    parameter or an optional one that became required.
``request_body_required``
    A request body the candidate requires that ``base`` did not.
``request_field_required``
    A request schema property the candidate requires that ``base`` did not.
``enum_narrowed``
    A request or parameter schema whose ``enum`` lost values, or that gained
    an ``enum`` it did not have.
``response_removed``
    A response status code a kept operation no longer declares.
``response_property_removed``
    A response schema property the candidate no longer declares.

Non-breaking changes: ``endpoint_added``, ``operation_added``,
``parameter_added`` (optional), ``request_field_added`` (optional),
``response_added`` and ``response_property_added``.

Schemas are compared recursively through ``properties`` and array ``items``;
a nested field is named by its dotted path, with ``[]`` marking array items
(``items[].sku``).  Request and response schemas are compared per media type
present in both documents.  Local ``$ref`` pointers are resolved.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, subject
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for endpoint changes.
    ``subject`` names what changed within the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.user.zip`` or
    ``responses.200.application/json.id``; it is ``""`` for endpoint and
    operation changes.
    """

    path: str
    method: str | None
    subject: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object")
    return node


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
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
    return node


def _join(field: str, name: str) -> str:
    return f"{field}.{name}" if field else name


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def emit(
        self, path: str, method: str | None, subject: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(OpenApiChange(path, method, subject, kind, severity, message))

    def run(self) -> None:
        base_paths = _mapping(self.base.get("paths"), "base paths")
        candidate_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in base_paths.keys() - candidate_paths.keys():
            self.emit(path, None, "", "endpoint_removed", BREAKING, f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self.emit(path, None, "", "endpoint_added", NON_BREAKING, f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self.diff_path(
                path,
                _mapping(base_paths[path], f"base path {path}"),
                _mapping(candidate_paths[path], f"candidate path {path}"),
            )

    def diff_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            route = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.emit(path, method, "", "operation_removed", BREAKING, f"{route} was removed")
            elif in_candidate and not in_base:
                self.emit(path, method, "", "operation_added", NON_BREAKING, f"{route} was added")
            elif in_base:
                base_op = _mapping(base_item[method], f"base {route}")
                candidate_op = _mapping(candidate_item[method], f"candidate {route}")
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, base_item, base_op, f"base {route}"),
                    self.parameters(self.candidate, candidate_item, candidate_op, f"candidate {route}"),
                )
                self.diff_request_body(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(location, name)`` to each effective parameter of an operation."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in declared:
                parameter = _mapping(_resolve(document, entry, label), f"{label} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (location, name), parameter in candidate_params.items():
            subject = f"parameters.{location}.{name}"
            required = location == "path" or parameter.get("required") is True
            base_param = base_params.get((location, name))
            if base_param is None:
                if required:
                    self.emit(path, method, subject, "parameter_required", BREAKING,
                              f"{route} now requires {location} parameter {name!r}")
                else:
                    self.emit(path, method, subject, "parameter_added", NON_BREAKING,
                              f"{route} accepts new optional {location} parameter {name!r}")
                continue
            if required and not (location == "path" or base_param.get("required") is True):
                self.emit(path, method, subject, "parameter_required", BREAKING,
                          f"{route} now requires {location} parameter {name!r}")
            self.diff_enum(path, method, subject, base_param.get("schema"), parameter.get("schema"))

    def diff_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        base_body = _mapping(_resolve(self.base, base_op.get("requestBody"), route), route)
        candidate_body = _mapping(
            _resolve(self.candidate, candidate_op.get("requestBody"), route), route
        )
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit(path, method, "requestBody", "request_body_required", BREAKING,
                      f"{route} now requires a request body")
        for media, base_schema, candidate_schema in self.shared_schemas(base_body, candidate_body, route):
            self.diff_request_schema(
                path, method, f"requestBody.{media}", "", base_schema, candidate_schema, frozenset()
            )

    def diff_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        base_responses = {str(k): v for k, v in _mapping(base_op.get("responses"), route).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_op.get("responses"), route).items()
        }
        for status in base_responses.keys() - candidate_responses.keys():
            self.emit(path, method, f"responses.{status}", "response_removed", BREAKING,
                      f"{route} no longer returns status {status}")
        for status in candidate_responses.keys() - base_responses.keys():
            self.emit(path, method, f"responses.{status}", "response_added", NON_BREAKING,
                      f"{route} may now return status {status}")
        for status in base_responses.keys() & candidate_responses.keys():
            label = f"{route} response {status}"
            base_response = _mapping(_resolve(self.base, base_responses[status], label), label)
            candidate_response = _mapping(
                _resolve(self.candidate, candidate_responses[status], label), label
            )
            for media, base_schema, candidate_schema in self.shared_schemas(
                base_response, candidate_response, label
            ):
                self.diff_response_schema(
                    path, method, f"responses.{status}.{media}", "",
                    base_schema, candidate_schema, frozenset(),
                )

    @staticmethod
    def shared_schemas(base: Mapping, candidate: Mapping, label: str) -> list[tuple[str, object, object]]:
        """Return ``(media type, base schema, candidate schema)`` for shared media types."""
        base_content = _mapping(base.get("content"), f"{label} content")
        candidate_content = _mapping(candidate.get("content"), f"{label} content")
        return [
            (
                media,
                _mapping(base_content[media], f"{label} {media}").get("schema"),
                _mapping(candidate_content[media], f"{label} {media}").get("schema"),
            )
            for media in sorted(base_content.keys() & candidate_content.keys())
        ]

    def schemas(
        self, base_schema: object, candidate_schema: object, label: str, seen: frozenset
    ) -> tuple[Mapping, Mapping, frozenset] | None:
        """Resolve both schemas and extend ``seen``, the ``$ref`` pairs being compared above.

        Returns ``None`` when this pair is already being compared by an
        enclosing schema, which stops recursive schemas.
        """
        key = (_ref_of(base_schema), _ref_of(candidate_schema))
        if key != (None, None):
            if key in seen:
                return None
            seen = seen | {key}
        return (
            _mapping(_resolve(self.base, base_schema, label), label),
            _mapping(_resolve(self.candidate, candidate_schema, label), label),
            seen,
        )

    def diff_enum(
        self, path: str, method: str, subject: str, base_schema: object, candidate_schema: object
    ) -> None:
        base = _mapping(_resolve(self.base, base_schema, subject), subject)
        candidate = _mapping(_resolve(self.candidate, candidate_schema, subject), subject)
        if "enum" not in candidate:
            return
        candidate_values = {repr(value) for value in candidate["enum"]}
        if "enum" in base:
            removed = sorted({repr(value) for value in base["enum"]} - candidate_values)
            if removed:
                self.emit(path, method, subject, "enum_narrowed", BREAKING,
                          f"{subject} no longer accepts {', '.join(removed)}")
        else:
            self.emit(path, method, subject, "enum_narrowed", BREAKING,
                      f"{subject} is now restricted to an enum")

    def diff_request_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        field: str,
        base_schema: object,
        candidate_schema: object,
        seen: frozenset,
    ) -> None:
        subject = _join(prefix, field)
        resolved = self.schemas(base_schema, candidate_schema, subject, seen)
        if resolved is None:
            return
        base, candidate, seen = resolved
        self.diff_enum(path, method, subject, base, candidate)
        base_props = _mapping(base.get("properties"), f"{subject} properties")
        candidate_props = _mapping(candidate.get("properties"), f"{subject} properties")
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(candidate_props):
            child = _join(field, name)
            child_subject = _join(prefix, child)
            if name in candidate_required and name not in base_required:
                self.emit(path, method, child_subject, "request_field_required", BREAKING,
                          f"request field {child!r} is now required")
            elif name not in base_props:
                self.emit(path, method, child_subject, "request_field_added", NON_BREAKING,
                          f"optional request field {child!r} was added")
            if name in base_props:
                self.diff_request_schema(
                    path, method, prefix, child, base_props[name], candidate_props[name], seen
                )
        if "items" in base and "items" in candidate:
            self.diff_request_schema(
                path, method, prefix, f"{field}[]", base["items"], candidate["items"], seen
            )

    def diff_response_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        field: str,
        base_schema: object,
        candidate_schema: object,
        seen: frozenset,
    ) -> None:
        subject = _join(prefix, field)
        resolved = self.schemas(base_schema, candidate_schema, subject, seen)
        if resolved is None:
            return
        base, candidate, seen = resolved
        base_props = _mapping(base.get("properties"), f"{subject} properties")
        candidate_props = _mapping(candidate.get("properties"), f"{subject} properties")
        for name in sorted(base_props.keys() | candidate_props.keys()):
            child = _join(field, name)
            child_subject = _join(prefix, child)
            if name not in candidate_props:
                self.emit(path, method, child_subject, "response_property_removed", BREAKING,
                          f"response property {child!r} was removed")
            elif name not in base_props:
                self.emit(path, method, child_subject, "response_property_added", NON_BREAKING,
                          f"response property {child!r} was added")
            else:
                self.diff_response_schema(
                    path, method, prefix, child, base_props[name], candidate_props[name], seen
                )
        if "items" in base and "items" in candidate:
            self.diff_response_schema(
                path, method, prefix, f"{field}[]", base["items"], candidate["items"], seen
            )


def _ref_of(schema: object) -> str | None:
    if isinstance(schema, Mapping) and isinstance(schema.get("$ref"), str):
        return schema["$ref"]
    return None


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.subject,
        change.kind,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` with the changes sorted by path, method,
        subject and kind, and its ``has_breaking_changes`` verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document the comparison reads is
            malformed, or a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
