"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a *base* document with
a *candidate* document (both mappings, as returned by :func:`json.loads`)
and returns an :class:`OpenApiDiff` holding one :class:`ApiChange` per
difference plus the ``has_breaking_changes`` gate verdict.

The comparison covers this subset of the specification:

* ``paths`` and their HTTP methods: a removed endpoint is breaking, an added
  one is not.
* Operation parameters (path-level overridden by operation-level, keyed by
  ``in`` and ``name``): a new required parameter, or an optional one that
  became required, is breaking; a new optional parameter is not.  Path
  parameters are always required.
* Request body schemas, per media type present in both documents: a new
  required field, or an existing field that became required, is breaking; a
  new optional field is not.
* Responses: a removed status code is breaking, an added one is not.  In the
  response schemas, per media type present in both documents, a removed
  property is breaking and an added property is not.
* Enums: narrowing the accepted values of a request field or parameter is
  breaking and widening them is not; for response fields it is the other
  way round, since clients must handle every value the server may send.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved, and recursive
schemas are walked only once per pair of references.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "CHANGE_SEVERITIES",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Severity of every change kind this module reports.
CHANGE_SEVERITIES = {
    "endpoint_removed": BREAKING,
    "endpoint_added": NON_BREAKING,
    "required_parameter_added": BREAKING,
    "optional_parameter_added": NON_BREAKING,
    "required_request_field_added": BREAKING,
    "optional_request_field_added": NON_BREAKING,
    "request_enum_narrowed": BREAKING,
    "request_enum_widened": NON_BREAKING,
    "response_status_removed": BREAKING,
    "response_status_added": NON_BREAKING,
    "response_property_removed": BREAKING,
    "response_property_added": NON_BREAKING,
    "response_enum_widened": BREAKING,
    "response_enum_narrowed": NON_BREAKING,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``location`` names where in the operation the change is, for example
    ``parameters[query:limit]``,
    ``requestBody[application/json].address.zip`` or
    ``responses[200][application/json].items[].id``; it is empty for
    endpoint changes.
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

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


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


def _mapping(document: Mapping, node: object) -> Mapping:
    """Resolve ``node`` and return it, or an empty mapping if it is not one."""
    node = _resolve(document, node)
    return node if isinstance(node, Mapping) else {}


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def report(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        route = f"{method.upper()} {path}"
        self.changes.append(
            ApiChange(kind, CHANGE_SEVERITIES[kind], path, method, location, f"{route}: {message}")
        )

    def operations(self, document: Mapping) -> dict[tuple[str, str], Mapping]:
        operations: dict[tuple[str, str], Mapping] = {}
        for path, item in _mapping(document, document.get("paths")).items():
            item = _mapping(document, item)
            for method in HTTP_METHODS:
                if isinstance(item.get(method), Mapping):
                    operations[(path, method)] = item
        return operations

    def diff(self) -> None:
        old_operations = self.operations(self.base)
        new_operations = self.operations(self.candidate)
        for path, method in old_operations.keys() - new_operations.keys():
            self.report("endpoint_removed", path, method, "", "endpoint was removed")
        for path, method in new_operations.keys() - old_operations.keys():
            self.report("endpoint_added", path, method, "", "endpoint was added")
        for path, method in old_operations.keys() & new_operations.keys():
            old_item, new_item = old_operations[(path, method)], new_operations[(path, method)]
            old_operation, new_operation = old_item[method], new_item[method]
            self.diff_parameters(path, method, old_item, old_operation, new_item, new_operation)
            self.diff_request_body(path, method, old_operation, new_operation)
            self.diff_responses(path, method, old_operation, new_operation)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(in, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(document, entry)
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_operation: Mapping,
        new_item: Mapping,
        new_operation: Mapping,
    ) -> None:
        old_parameters = self.parameters(self.base, old_item, old_operation)
        new_parameters = self.parameters(self.candidate, new_item, new_operation)
        for key, parameter in new_parameters.items():
            location, name = key
            where = f"parameters[{location}:{name}]"
            required = location == "path" or parameter.get("required") is True
            if key not in old_parameters:
                if required:
                    self.report(
                        "required_parameter_added", path, method, where,
                        f"new required {location} parameter {name!r}",
                    )
                else:
                    self.report(
                        "optional_parameter_added", path, method, where,
                        f"new optional {location} parameter {name!r}",
                    )
                continue
            old_parameter = old_parameters[key]
            was_required = location == "path" or old_parameter.get("required") is True
            if required and not was_required:
                self.report(
                    "required_parameter_added", path, method, where,
                    f"{location} parameter {name!r} became required",
                )
            self.diff_schema(
                path, method, where, "request",
                old_parameter.get("schema"), parameter.get("schema"), frozenset(),
            )

    def diff_content(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_holder: Mapping,
        new_holder: Mapping,
    ) -> None:
        """Compare the schemas of the media types both ``content`` maps share."""
        old_content = _mapping(self.base, old_holder.get("content"))
        new_content = _mapping(self.candidate, new_holder.get("content"))
        for media_type in old_content.keys() & new_content.keys():
            self.diff_schema(
                path, method, f"{where}[{media_type}]", direction,
                _mapping(self.base, old_content[media_type]).get("schema"),
                _mapping(self.candidate, new_content[media_type]).get("schema"),
                frozenset(),
            )

    def diff_request_body(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        self.diff_content(
            path, method, "requestBody", "request",
            _mapping(self.base, old_operation.get("requestBody")),
            _mapping(self.candidate, new_operation.get("requestBody")),
        )

    def diff_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_responses = {
            str(status): response
            for status, response in _mapping(self.base, old_operation.get("responses")).items()
        }
        new_responses = {
            str(status): response
            for status, response in _mapping(self.candidate, new_operation.get("responses")).items()
        }
        for status in old_responses.keys() - new_responses.keys():
            self.report(
                "response_status_removed", path, method, f"responses[{status}]",
                f"response status {status} was removed",
            )
        for status in new_responses.keys() - old_responses.keys():
            self.report(
                "response_status_added", path, method, f"responses[{status}]",
                f"response status {status} was added",
            )
        for status in old_responses.keys() & new_responses.keys():
            self.diff_content(
                path, method, f"responses[{status}]", "response",
                _mapping(self.base, old_responses[status]),
                _mapping(self.candidate, new_responses[status]),
            )

    def diff_enum(
        self, path: str, method: str, where: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        removed = [] if old_enum is None else [v for v in old_enum if v not in (new_enum or ())]
        added = [] if new_enum is None else [v for v in new_enum if v not in (old_enum or ())]
        if new_enum is not None and (old_enum is None or removed):
            detail = f"no longer allows {removed!r}" if removed else f"is now limited to {new_enum!r}"
            self.report(f"{direction}_enum_narrowed", path, method, where, f"enum {detail}")
        if old_enum is not None and (new_enum is None or added):
            detail = f"now allows {added!r}" if added else "is no longer restricted"
            self.report(f"{direction}_enum_widened", path, method, where, f"enum {detail}")

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_node: object,
        new_node: object,
        visited: frozenset[tuple[str | None, str | None]],
    ) -> None:
        refs = (_ref(old_node), _ref(new_node))
        if refs != (None, None):
            if refs in visited:
                return
            visited = visited | {refs}
        old, new = _mapping(self.base, old_node), _mapping(self.candidate, new_node)
        if not old or not new:
            return
        self.diff_enum(path, method, where, direction, old, new)

        old_properties = _mapping(self.base, old.get("properties"))
        new_properties = _mapping(self.candidate, new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        if direction == "request":
            for name in new_properties:
                field = f"{where}.{name}"
                if name not in old_properties:
                    if name in new_required:
                        self.report(
                            "required_request_field_added", path, method, field,
                            f"new required request field {name!r}",
                        )
                    else:
                        self.report(
                            "optional_request_field_added", path, method, field,
                            f"new optional request field {name!r}",
                        )
                elif name in new_required and name not in old_required:
                    self.report(
                        "required_request_field_added", path, method, field,
                        f"request field {name!r} became required",
                    )
        else:
            for name in old_properties.keys() - new_properties.keys():
                self.report(
                    "response_property_removed", path, method, f"{where}.{name}",
                    f"response property {name!r} was removed",
                )
            for name in new_properties.keys() - old_properties.keys():
                self.report(
                    "response_property_added", path, method, f"{where}.{name}",
                    f"response property {name!r} was added",
                )

        for name in old_properties.keys() & new_properties.keys():
            self.diff_schema(
                path, method, f"{where}.{name}", direction,
                old_properties[name], new_properties[name], visited,
            )
        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{where}[]", direction, old["items"], new["items"], visited
            )


def _sort_key(change: ApiChange) -> tuple:
    return (change.path, _METHOD_ORDER[change.method], change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current (published) document.
        candidate: The proposed document.

    Returns:
        The changes, sorted by path, method, location and kind, and the
        ``has_breaking_changes`` verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
