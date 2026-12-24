"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
OpenAPI document (already parsed into dicts) and returns an
:class:`OpenApiDiffReport` holding one :class:`ApiChange` per detected change
plus a ``has_breaking_changes`` gate verdict.

The comparison covers a deliberate subset of the specification:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation parameters, keyed by ``(in, name)``, including path-level
  parameters that operations inherit;
* the request body: whether it is required and, per shared media type, its
  schema;
* response status codes and, per shared media type, their schemas.

Schemas are compared recursively through ``properties`` and ``items``; local
``$ref`` pointers such as ``#/components/schemas/Pet`` are resolved against
their own document.  A change is *breaking* when a client written against the
base document may stop working against the candidate:

``endpoint_removed`` / ``operation_removed`` / ``response_removed``
    A path, an operation or a response status code is gone.
``parameter_added_required`` / ``parameter_became_required``
    A request now needs a parameter it did not need before.
``parameter_removed``
    A parameter clients may still send is no longer accepted.
``request_body_became_required``
    Requests without a body are now rejected.
``request_property_added_required`` / ``request_property_became_required``
    A request schema now needs a field it did not need before.
``request_property_removed``
    A request field clients may still send is no longer accepted.
``response_property_removed``
    A response field clients may rely on is no longer returned.
``enum_narrowed`` / ``type_changed``
    A schema lost enum values or changed its ``type``.

Everything else (new endpoints, operations, responses, optional parameters,
optional request fields, response fields, widened enums, relaxed requirements)
is non-breaking.

Changes are sorted by URL path, HTTP method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys of a path item, in the order they are reported.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Kinds of change that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "operation_removed",
        "parameter_added_required",
        "parameter_became_required",
        "parameter_removed",
        "request_body_became_required",
        "request_property_added_required",
        "request_property_became_required",
        "request_property_removed",
        "response_removed",
        "response_property_removed",
        "enum_narrowed",
        "type_changed",
    }
)


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` is the URL path template and ``method`` the upper-case HTTP
    method, empty for path-level changes.  ``location`` points inside the
    operation, for example ``requestBody/application/json/properties/name``.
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
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers until a non-reference mapping is reached."""
    seen: set[str] = set()
    node = _mapping(node)
    while isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/"):
        ref = node["$ref"]
        if ref in seen:
            return {}
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node


def _join(location: str, *tokens: str) -> str:
    return "/".join(part for part in (location, *tokens) if part)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, kind in BREAKING_KINDS, message))

    def compare_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) - set(candidate_paths)):
            self.add(path, "", "", "endpoint_removed", f"endpoint {path} was removed")
        for path in sorted(set(candidate_paths) - set(base_paths)):
            self.add(path, "", "", "endpoint_added", f"endpoint {path} was added")
        for path in sorted(set(base_paths) & set(candidate_paths)):
            self.compare_path_item(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))

    def compare_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = method.upper()
            if method in base_item and method not in candidate_item:
                self.add(path, label, "", "operation_removed", f"{label} {path} was removed")
            elif method in candidate_item and method not in base_item:
                self.add(path, label, "", "operation_added", f"{label} {path} was added")
            elif method in base_item:
                base_op, candidate_op = _mapping(base_item[method]), _mapping(candidate_item[method])
                self.compare_parameters(
                    path, label, self.parameters(self.base, base_item, base_op),
                    self.parameters(self.candidate, candidate_item, candidate_op),
                )
                self.compare_request_body(path, label, base_op, candidate_op)
                self.compare_responses(path, label, base_op, candidate_op)

    @staticmethod
    def parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Return the operation's parameters by ``(in, name)``, overriding path-level ones."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in (*(item.get("parameters") or ()), *(operation.get("parameters") or ())):
            parameter = _resolve(document, raw)
            merged[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return merged

    def compare_parameters(
        self, path: str, method: str, base: dict[tuple[str, str], Mapping], candidate: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(set(base) | set(candidate)):
            where, name = key
            location = _join("parameters", where, name)
            if key not in candidate:
                self.add(path, method, location, "parameter_removed", f"{where} parameter {name!r} was removed")
                continue
            # Path parameters are always required, whatever the document says.
            candidate_required = bool(candidate[key].get("required")) or where == "path"
            if key not in base:
                if candidate_required:
                    self.add(path, method, location, "parameter_added_required", f"required {where} parameter {name!r} was added")
                else:
                    self.add(path, method, location, "parameter_added_optional", f"optional {where} parameter {name!r} was added")
                continue
            base_required = bool(base[key].get("required")) or where == "path"
            if candidate_required and not base_required:
                self.add(path, method, location, "parameter_became_required", f"{where} parameter {name!r} is now required")
            elif base_required and not candidate_required:
                self.add(path, method, location, "parameter_became_optional", f"{where} parameter {name!r} is now optional")
            self.compare_schema(
                path, method, _join(location, "schema"), base[key].get("schema"), candidate[key].get("schema"), "request"
            )

    def compare_request_body(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_body = _resolve(self.base, base_op.get("requestBody"))
        candidate_body = _resolve(self.candidate, candidate_op.get("requestBody"))
        if candidate_body.get("required") and not base_body.get("required"):
            self.add(path, method, "requestBody", "request_body_became_required", "request body is now required")
        self.compare_content(path, method, "requestBody", base_body, candidate_body, "request")

    def compare_responses(self, path: str, method: str, base_op: Mapping, candidate_op: Mapping) -> None:
        base_responses = _mapping(base_op.get("responses"))
        candidate_responses = _mapping(candidate_op.get("responses"))
        for status in sorted(set(base_responses) | set(candidate_responses), key=str):
            location = _join("responses", str(status))
            if status not in candidate_responses:
                self.add(path, method, location, "response_removed", f"response {status} was removed")
            elif status not in base_responses:
                self.add(path, method, location, "response_added", f"response {status} was added")
            else:
                self.compare_content(
                    path, method, location,
                    _resolve(self.base, base_responses[status]),
                    _resolve(self.candidate, candidate_responses[status]),
                    "response",
                )

    def compare_content(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str
    ) -> None:
        base_content = _mapping(base.get("content"))
        candidate_content = _mapping(candidate.get("content"))
        for media_type in sorted(set(base_content) & set(candidate_content)):
            self.compare_schema(
                path, method, _join(location, media_type),
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                direction,
            )

    def compare_schema(
        self, path: str, method: str, location: str, base_raw: object, candidate_raw: object, direction: str,
        seen: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        refs = (str(_mapping(base_raw).get("$ref", "")), str(_mapping(candidate_raw).get("$ref", "")))
        if any(refs) and refs in seen:
            return  # recursive schema already being compared on this branch
        seen = seen | {refs}
        base = _resolve(self.base, base_raw)
        candidate = _resolve(self.candidate, candidate_raw)

        if "type" in base and "type" in candidate and base["type"] != candidate["type"]:
            self.add(
                path, method, location, "type_changed",
                f"{location} type changed from {base['type']!r} to {candidate['type']!r}",
            )
        self.compare_enum(path, method, location, base.get("enum"), candidate.get("enum"))
        self.compare_properties(path, method, location, base, candidate, direction, seen)
        if "items" in base and "items" in candidate:
            self.compare_schema(path, method, _join(location, "items"), base["items"], candidate["items"], direction, seen)

    def compare_enum(self, path: str, method: str, location: str, base: object, candidate: object) -> None:
        if not isinstance(base, list) and not isinstance(candidate, list):
            return
        if not isinstance(candidate, list):
            self.add(path, method, location, "enum_widened", f"{location} is no longer restricted to an enum")
            return
        if not isinstance(base, list):
            self.add(path, method, location, "enum_narrowed", f"{location} is now restricted to {candidate!r}")
            return
        removed = [value for value in base if value not in candidate]
        added = [value for value in candidate if value not in base]
        if removed:
            self.add(path, method, location, "enum_narrowed", f"{location} enum dropped {removed!r}")
        if added:
            self.add(path, method, location, "enum_widened", f"{location} enum added {added!r}")

    def compare_properties(
        self, path: str, method: str, location: str, base: Mapping, candidate: Mapping, direction: str,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        base_properties = _mapping(base.get("properties"))
        candidate_properties = _mapping(candidate.get("properties"))
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())

        for name in sorted(set(base_properties) | set(candidate_properties)):
            field = _join(location, "properties", name)
            if name not in candidate_properties:
                self.add(path, method, field, f"{direction}_property_removed", f"{direction} field {field} was removed")
            elif name not in base_properties:
                if direction == "request" and name in candidate_required:
                    self.add(path, method, field, "request_property_added_required", f"required request field {field} was added")
                else:
                    self.add(path, method, field, f"{direction}_property_added", f"{direction} field {field} was added")
            else:
                if direction == "request" and name in candidate_required and name not in base_required:
                    self.add(path, method, field, "request_property_became_required", f"request field {field} is now required")
                self.compare_schema(
                    path, method, field, base_properties[name], candidate_properties[name], direction, seen
                )


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
