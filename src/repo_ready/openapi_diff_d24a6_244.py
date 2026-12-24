"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` across a subset of the specification:

* ``paths`` and the HTTP methods (operations) under each path;
* operation parameters (path-level parameters merged with the operation's
  own, keyed by ``in`` and ``name``);
* the request body: whether it is required, and the schema of each media type
  present in both documents;
* response status codes, and the schema of each media type of a status code
  present in both documents.

Schemas are compared recursively through ``properties`` and array ``items``,
so changes deep inside nested objects are reported with a dotted location such
as ``address.zip`` or ``tags[]``.  Local ``$ref`` pointers are resolved.

Classification follows what an existing client can rely on:

Breaking
    a removed path, operation or response status code; a new required
    parameter or a parameter that became required; a request body that became
    required; a new required request field or a request field that became
    required; a request enum that lost values; a response enum that gained
    values; a removed response property; a changed schema ``type``.
Non-breaking
    an added path, operation or status code; a new optional parameter; a
    parameter that became optional or was removed; a new optional request
    field; a removed request field; a widened request enum or narrowed
    response enum; an added response property.

Every :class:`ApiChange` is returned in a deterministic order (path, method,
location, kind, message) inside an :class:`OpenApiDiff`, whose
``has_breaking_changes`` is the gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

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

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` names the element inside the operation, for example
    ``parameter query:limit``, ``request application/json: address.zip`` or
    ``response 200``; it is ``""`` for path and operation changes.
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
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, kind: str, severity: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(ApiChange(kind, severity, path, method, location, message))

    # -- references -------------------------------------------------------

    @staticmethod
    def resolve(document: Mapping, node: object) -> Mapping:
        """Follow local ``$ref`` pointers from ``node``; unresolvable gives ``{}``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return {}
            seen.add(ref)
            node = document
            for token in ref[2:].split("/"):
                node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
        return _mapping(node)

    # -- paths and operations ---------------------------------------------

    def run(self) -> list[ApiChange]:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in base_paths.keys() - candidate_paths.keys():
            self.add("path_removed", BREAKING, path, "", "", f"path {path} was removed")
        for path in candidate_paths.keys() - base_paths.keys():
            self.add("path_added", NON_BREAKING, path, "", "", f"path {path} was added")
        for path in base_paths.keys() & candidate_paths.keys():
            self.diff_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def diff_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            in_base, in_candidate = method in base_item, method in candidate_item
            if in_base and not in_candidate:
                self.add("operation_removed", BREAKING, path, method, "", f"{route} was removed")
            elif in_candidate and not in_base:
                self.add("operation_added", NON_BREAKING, path, method, "", f"{route} was added")
            elif in_base:
                base_op = _mapping(base_item[method])
                candidate_op = _mapping(candidate_item[method])
                self.diff_parameters(
                    path, method,
                    self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.diff_request(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    # -- parameters -------------------------------------------------------

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(in, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else ():
                parameter = self.resolve(document, entry)
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = (
                        location == "path" or parameter.get("required") is True
                    )
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        base: dict[tuple[str, str], bool],
        candidate: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in base.keys() | candidate.keys():
            location = f"parameter {key[0]}:{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate:
                self.add("parameter_removed", NON_BREAKING, path, method, location,
                         f"{route} no longer accepts {label}")
            elif key not in base:
                if candidate[key]:
                    self.add("required_parameter_added", BREAKING, path, method, location,
                             f"{route} now requires new {label}")
                else:
                    self.add("optional_parameter_added", NON_BREAKING, path, method, location,
                             f"{route} accepts new optional {label}")
            elif candidate[key] and not base[key]:
                self.add("parameter_became_required", BREAKING, path, method, location,
                         f"{route} now requires {label}")
            elif base[key] and not candidate[key]:
                self.add("parameter_became_optional", NON_BREAKING, path, method, location,
                         f"{route} no longer requires {label}")

    # -- request body -----------------------------------------------------

    def diff_request(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body = self.resolve(self.base, base_op.get("requestBody"))
        candidate_body = self.resolve(self.candidate, candidate_op.get("requestBody"))
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.add("request_body_became_required", BREAKING, path, method, "request",
                     f"{method.upper()} {path} now requires a request body")
        self.diff_content(path, method, "request", _REQUEST, base_body, candidate_body)

    # -- responses --------------------------------------------------------

    def diff_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        for status in base_responses.keys() - candidate_responses.keys():
            self.add("response_status_removed", BREAKING, path, method, f"response {status}",
                     f"{route} no longer returns status {status}")
        for status in candidate_responses.keys() - base_responses.keys():
            self.add("response_status_added", NON_BREAKING, path, method, f"response {status}",
                     f"{route} may now return status {status}")
        for status in base_responses.keys() & candidate_responses.keys():
            self.diff_content(
                path, method, f"response {status}", _RESPONSE,
                self.resolve(self.base, base_responses[status]),
                self.resolve(self.candidate, candidate_responses[status]),
            )

    # -- schemas ----------------------------------------------------------

    def diff_content(
        self, path: str, method: str, prefix: str, direction: str,
        base_holder: Mapping, candidate_holder: Mapping,
    ) -> None:
        base_content = _mapping(base_holder.get("content"))
        candidate_content = _mapping(candidate_holder.get("content"))
        for media_type in base_content.keys() & candidate_content.keys():
            self.diff_schema(
                path, method, f"{prefix} {media_type}", direction, "",
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                frozenset(),
            )

    def diff_schema(
        self, path: str, method: str, prefix: str, direction: str, field: str,
        base_node: object, candidate_node: object, seen: frozenset,
    ) -> None:
        base = self.resolve(self.base, base_node)
        candidate = self.resolve(self.candidate, candidate_node)
        # Recursive schemas are compared once per pair of resolved nodes.
        key = (id(base), id(candidate))
        if key in seen:
            return
        seen = seen | {key}
        location = f"{prefix}: {field}" if field else prefix
        subject = f"{direction} field {field!r}" if field else f"{direction} body"

        def add(kind: str, severity: str, message: str) -> None:
            self.add(kind, severity, path, method, location, f"{subject} {message}")

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            add(f"{direction}_type_changed", BREAKING,
                f"changed type from {base['type']!r} to {candidate['type']!r}")
            return

        self.diff_enum(direction, base, candidate, add)

        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = _required(base)
        candidate_required = _required(candidate)

        for name in base_properties.keys() | candidate_properties.keys():
            child = f"{field}.{name}" if field else name
            child_location = f"{prefix}: {child}"
            child_subject = f"{direction} field {child!r}"
            if name not in candidate_properties:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(f"{direction}_property_removed", severity, path, method,
                         child_location, f"{child_subject} was removed")
            elif name not in base_properties:
                if direction == _REQUEST and name in candidate_required:
                    self.add("request_required_field_added", BREAKING, path, method,
                             child_location, f"{child_subject} was added as required")
                else:
                    self.add(f"{direction}_property_added", NON_BREAKING, path, method,
                             child_location, f"{child_subject} was added")
            else:
                if (direction == _REQUEST and name in candidate_required
                        and name not in base_required):
                    self.add("request_field_became_required", BREAKING, path, method,
                             child_location, f"{child_subject} became required")
                self.diff_schema(
                    path, method, prefix, direction, child,
                    base_properties[name], candidate_properties[name], seen,
                )

        if "items" in base and "items" in candidate:
            self.diff_schema(
                path, method, prefix, direction, f"{field}[]",
                base["items"], candidate["items"], seen,
            )

    @staticmethod
    def diff_enum(direction: str, base: Mapping, candidate: Mapping, add) -> None:
        if not isinstance(base.get("enum"), list) or not isinstance(candidate.get("enum"), list):
            return
        removed = [value for value in base["enum"] if value not in candidate["enum"]]
        added = [value for value in candidate["enum"] if value not in base["enum"]]
        if removed:
            # Clients may still send removed values; they never receive them.
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            add(f"{direction}_enum_narrowed", severity,
                f"no longer allows {sorted(map(repr, removed))}")
        if added:
            # Servers already accept old values; clients may not handle new ones.
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            add(f"{direction}_enum_widened", severity,
                f"now allows {sorted(map(repr, added))}")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER.get(change.method, -1),
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI 3.x documents ``base`` and ``candidate``.

    Args:
        base: The currently published document, as a parsed mapping.
        candidate: The proposed document, as a parsed mapping.

    Returns:
        An :class:`OpenApiDiff` holding every change in deterministic order;
        its ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).run()))
