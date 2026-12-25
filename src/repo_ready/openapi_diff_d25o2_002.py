"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document with
a ``candidate`` across a subset of the specification:

* endpoints, i.e. each HTTP method of each path;
* operation parameters (path-level ones overridden by the operation's own,
  identified by location and name), their required flag and schema;
* the request body's required flag and ``content`` schemas;
* response status codes and their ``content`` schemas.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are walked once per pair of resolved nodes.

Classification follows who has to adapt to a change.  Breaking changes are:
removed endpoints, newly required parameters, a newly required request body,
newly required or removed request fields, enum values removed from a request
schema or added to a response schema, removed response status codes and
removed response properties.  Everything else that is reported (added
endpoints, parameters, status codes and optional fields, removed
parameters, widened request enums, narrowed response enums) is non-breaking.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "OpenApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``location`` names the changed element within the operation, for example
    ``parameter.query.limit``, ``requestBody.application/json.address.city``
    or ``responses.200.application/json.items[].id``; it is empty for
    endpoint-level changes.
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


@dataclass(frozen=True)
class OpenApiDiff:
    """All changes from ``base`` to ``candidate``, in deterministic order."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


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


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


class _Comparison:
    """Accumulates the changes between one ``base`` and ``candidate`` pair."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []
        self.path = ""
        self.method = ""

    def _add(self, kind: str, severity: str, location: str, message: str) -> None:
        route = f"{self.method.upper()} {self.path}"
        self.changes.append(
            OpenApiChange(kind, severity, self.path, self.method, location, f"{route}: {message}")
        )

    def _old(self, node: object) -> Mapping:
        return _mapping(_resolve(self.base, node))

    def _new(self, node: object) -> Mapping:
        return _mapping(_resolve(self.candidate, node))

    def endpoints(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in old_paths.keys() | new_paths.keys():
            old_item = _mapping(old_paths.get(path))
            new_item = _mapping(new_paths.get(path))
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                if method in old_item and method not in new_item:
                    self._add("endpoint_removed", BREAKING, "", "endpoint was removed")
                elif method in new_item and method not in old_item:
                    self._add("endpoint_added", NON_BREAKING, "", "endpoint was added")
                elif method in old_item:
                    self._operation(old_item, new_item)

    def _operation(self, old_item: Mapping, new_item: Mapping) -> None:
        old_operation = _mapping(old_item[self.method])
        new_operation = _mapping(new_item[self.method])
        self._parameters(
            self._effective_parameters(self.base, old_item, old_operation),
            self._effective_parameters(self.candidate, new_item, new_operation),
        )
        self._request_body(old_operation.get("requestBody"), new_operation.get("requestBody"))
        self._responses(
            _mapping(old_operation.get("responses")), _mapping(new_operation.get("responses"))
        )

    @staticmethod
    def _effective_parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    @staticmethod
    def _is_required(parameter: Mapping) -> bool:
        return parameter.get("in") == "path" or parameter.get("required") is True

    def _parameters(
        self,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in old.keys() | new.keys():
            location = f"parameter.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new:
                self._add("parameter_removed", NON_BREAKING, location, f"{label} was removed")
                continue
            required = self._is_required(new[key])
            if key not in old:
                if required:
                    self._add(
                        "parameter_required_added", BREAKING, location,
                        f"new required {label} was added",
                    )
                else:
                    self._add(
                        "parameter_added", NON_BREAKING, location,
                        f"optional {label} was added",
                    )
                continue
            if required and not self._is_required(old[key]):
                self._add(
                    "parameter_required_added", BREAKING, location, f"{label} became required"
                )
            self._schema(old[key].get("schema"), new[key].get("schema"), location, _REQUEST)

    def _request_body(self, old_node: object, new_node: object) -> None:
        old, new = self._old(old_node), self._new(new_node)
        if new.get("required") is True and old.get("required") is not True:
            self._add(
                "request_body_required", BREAKING, "requestBody", "request body became required"
            )
        self._content(old, new, "requestBody", _REQUEST)

    def _responses(self, old: Mapping, new: Mapping) -> None:
        for status in old.keys() | new.keys():
            location = f"responses.{status}"
            if status not in new:
                self._add(
                    "response_status_removed", BREAKING, location,
                    f"response status {status} was removed",
                )
            elif status not in old:
                self._add(
                    "response_status_added", NON_BREAKING, location,
                    f"response status {status} was added",
                )
            else:
                self._content(self._old(old[status]), self._new(new[status]), location, _RESPONSE)

    def _content(self, old: Mapping, new: Mapping, location: str, direction: str) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in old_content.keys() & new_content.keys():
            self._schema(
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                f"{location}.{media_type}",
                direction,
            )

    def _schema(
        self,
        old_node: object,
        new_node: object,
        location: str,
        direction: str,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old, new = self._old(old_node), self._new(new_node)
        key = (id(old), id(new))
        if key in seen:
            return
        seen = seen | {key}

        self._enum(old.get("enum"), new.get("enum"), location, direction)

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in old_properties.keys() | new_properties.keys():
            field = f"{location}.{name}"
            if name not in new_properties:
                self._add(
                    f"{direction}_field_removed", BREAKING, field,
                    f"{direction} field {field!r} was removed",
                )
            elif name not in old_properties:
                if direction == _REQUEST and name in new_required:
                    self._add(
                        "request_field_required_added", BREAKING, field,
                        f"new required request field {field!r} was added",
                    )
                else:
                    self._add(
                        f"{direction}_field_added", NON_BREAKING, field,
                        f"optional {direction} field {field!r} was added",
                    )
            else:
                if direction == _REQUEST and name in new_required and name not in old_required:
                    self._add(
                        "request_field_required_added", BREAKING, field,
                        f"request field {field!r} became required",
                    )
                self._schema(
                    old_properties[name], new_properties[name], field, direction, seen
                )

        if "items" in old and "items" in new:
            self._schema(old["items"], new["items"], f"{location}[]", direction, seen)

    def _enum(self, old: object, new: object, location: str, direction: str) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self._add(
                "enum_narrowed", BREAKING if direction == _REQUEST else NON_BREAKING, location,
                f"{direction} enum at {location!r} lost values {removed!r}",
            )
        if added:
            self._add(
                "enum_widened", BREAKING if direction == _RESPONSE else NON_BREAKING, location,
                f"{direction} enum at {location!r} gained values {added!r}",
            )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return every change from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (e.g. from :func:`json.loads`).
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location, kind and message, and whose ``has_breaking_changes`` is the
        gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparison = _Comparison(base, candidate)
    comparison.endpoints()
    return OpenApiDiff(tuple(sorted(comparison.changes, key=_sort_key)))
