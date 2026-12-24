"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` document across this subset of the specification:

* ``paths`` and their HTTP methods: a removed path or operation is breaking,
  an added one is not.
* Operation parameters, identified by ``in`` and ``name`` (path-level
  parameters are inherited and overridden by the operation's own): a new
  required parameter, or an optional one that became required, is breaking;
  a new optional or a removed parameter is not.  Parameter schemas are
  compared like request schemas.
* ``requestBody`` schemas, per media type present in both documents: a new
  required property, or an existing one that became required, is breaking; a
  new optional or a removed property is not.
* ``responses`` status codes and their schemas, per media type present in
  both documents: a removed status code, a removed property, or a property
  that is no longer required is breaking; an added status code or property
  is not.

In request and response schemas alike, removing ``enum`` values (or adding
an ``enum`` where there was none) is breaking, adding values is not, and a
changed ``type`` is breaking.  Schemas are compared recursively through
``properties`` and array ``items``, and local ``$ref`` pointers such as
``#/components/schemas/Pet`` are resolved.

Change records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element within the operation,
    e.g. ``parameter.query.limit``, ``request.application/json.owner.name``
    or ``response.200.application/json.items[].id``; it is ``""`` for path
    and operation changes.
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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _enum_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def record(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, severity, message))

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

    def run(self) -> OpenApiDiff:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.record(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
            elif path not in base_paths:
                self.record(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
            else:
                self.diff_path(path, _mapping(base_paths[path]), _mapping(candidate_paths[path]))
        return OpenApiDiff(tuple(sorted(self.changes)))

    def diff_path(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in base_item and method not in candidate_item:
                self.record(
                    path, method, "", "operation_removed", BREAKING,
                    f"operation {route} was removed",
                )
            elif method in candidate_item and method not in base_item:
                self.record(
                    path, method, "", "operation_added", NON_BREAKING,
                    f"operation {route} was added",
                )
            elif method in base_item:
                self.diff_parameters(path, method, base_item, candidate_item)
                self.diff_request(path, method, base_item[method], candidate_item[method])
                self.diff_responses(path, method, base_item[method], candidate_item[method])

    def parameters(self, document: Mapping, item: Mapping, method: str) -> dict:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        shared = item.get("parameters") or []
        own = _mapping(item[method]).get("parameters") or []
        for entry in [*shared, *own]:
            parameter = _mapping(self.resolve(document, entry))
            result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_params = self.parameters(self.base, base_item, method)
        candidate_params = self.parameters(self.candidate, candidate_item, method)
        for key in sorted(set(base_params) | set(candidate_params)):
            location_in, name = key
            location = f"parameter.{location_in}.{name}"
            label = f"{location_in} parameter {name!r}"
            if key not in candidate_params:
                self.record(
                    path, method, location, "parameter_removed", NON_BREAKING,
                    f"{label} was removed",
                )
                continue
            new = candidate_params[key]
            new_required = location_in == "path" or new.get("required") is True
            if key not in base_params:
                if new_required:
                    self.record(
                        path, method, location, "required_parameter_added", BREAKING,
                        f"required {label} was added",
                    )
                else:
                    self.record(
                        path, method, location, "optional_parameter_added", NON_BREAKING,
                        f"optional {label} was added",
                    )
                continue
            old = base_params[key]
            if new_required and not (location_in == "path" or old.get("required") is True):
                self.record(
                    path, method, location, "parameter_became_required", BREAKING,
                    f"{label} became required",
                )
            self.diff_schema(
                path, method, location, old.get("schema"), new.get("schema"), "request", frozenset()
            )

    def diff_content(
        self, path: str, method: str, prefix: str, base: object, candidate: object, direction: str
    ) -> None:
        base_content = _mapping(_mapping(base).get("content"))
        candidate_content = _mapping(_mapping(candidate).get("content"))
        for media_type in sorted(set(base_content) & set(candidate_content)):
            self.diff_schema(
                path, method, f"{prefix}.{media_type}",
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                direction, frozenset(),
            )

    def diff_request(self, path: str, method: str, base_op: object, candidate_op: object) -> None:
        self.diff_content(
            path, method, "request",
            self.resolve(self.base, _mapping(base_op).get("requestBody")),
            self.resolve(self.candidate, _mapping(candidate_op).get("requestBody")),
            "request",
        )

    def diff_responses(
        self, path: str, method: str, base_op: object, candidate_op: object
    ) -> None:
        base_responses = _mapping(_mapping(base_op).get("responses"))
        candidate_responses = _mapping(_mapping(candidate_op).get("responses"))
        for status in sorted(set(base_responses) | set(candidate_responses), key=str):
            location = f"response.{status}"
            if status not in candidate_responses:
                self.record(
                    path, method, location, "response_status_removed", BREAKING,
                    f"response status {status} was removed",
                )
            elif status not in base_responses:
                self.record(
                    path, method, location, "response_status_added", NON_BREAKING,
                    f"response status {status} was added",
                )
            else:
                self.diff_content(
                    path, method, location,
                    self.resolve(self.base, base_responses[status]),
                    self.resolve(self.candidate, candidate_responses[status]),
                    "response",
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: object,
        candidate_schema: object,
        direction: str,
        visiting: frozenset,
    ) -> None:
        old = self.resolve(self.base, base_schema)
        new = self.resolve(self.candidate, candidate_schema)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in visiting:
            return  # recursive schema already being compared further up
        visiting = visiting | {pair}

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.record(
                path, method, location, "type_changed", BREAKING,
                f"type changed from {old['type']!r} to {new['type']!r}",
            )
        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(set(old_props) | set(new_props)):
            child = f"{location}.{name}"
            if name not in new_props:
                severity = BREAKING if direction == "response" else NON_BREAKING
                self.record(
                    path, method, child, f"{direction}_property_removed", severity,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in old_props:
                if direction == "request" and name in new_required:
                    self.record(
                        path, method, child, "request_required_property_added", BREAKING,
                        f"required request property {name!r} was added",
                    )
                else:
                    self.record(
                        path, method, child, f"{direction}_optional_property_added",
                        NON_BREAKING, f"optional {direction} property {name!r} was added",
                    )
            else:
                if direction == "request" and name in new_required - old_required:
                    self.record(
                        path, method, child, "request_property_became_required", BREAKING,
                        f"request property {name!r} became required",
                    )
                if direction == "response" and name in old_required - new_required:
                    self.record(
                        path, method, child, "response_property_became_optional", BREAKING,
                        f"response property {name!r} is no longer required",
                    )
                self.diff_schema(
                    path, method, child, old_props[name], new_props[name], direction, visiting
                )

        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{location}[]", old["items"], new["items"], direction, visiting
            )

    def diff_enum(
        self, path: str, method: str, location: str, old_enum: object, new_enum: object
    ) -> None:
        if not isinstance(new_enum, list):
            return
        new_values = {_enum_key(value) for value in new_enum}
        if not isinstance(old_enum, list):
            self.record(
                path, method, location, "enum_narrowed", BREAKING,
                f"values restricted to enum {sorted(new_values)}",
            )
            return
        old_values = {_enum_key(value) for value in old_enum}
        removed = sorted(old_values - new_values)
        added = sorted(new_values - old_values)
        if removed:
            self.record(
                path, method, location, "enum_narrowed", BREAKING,
                f"enum values removed: {', '.join(removed)}",
            )
        if added:
            self.record(
                path, method, location, "enum_widened", NON_BREAKING,
                f"enum values added: {', '.join(added)}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is ``True``
        when any change is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
