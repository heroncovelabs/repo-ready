"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base
and a candidate document and reports one :class:`ApiChange` per difference
in the supported subset:

* paths and HTTP methods: removing one is breaking, adding one is not;
* parameters, identified by location (``in``) and name, merged from the path
  item and the operation: a parameter that is required now and was not
  before is breaking, a new optional parameter is not;
* request body schemas (``requestBody.content.<media>.schema``): a new
  required field, an existing field that became required, a changed
  ``type`` or a narrowed ``enum`` is breaking; a new optional field, a
  removed field or a widened ``enum`` is not;
* response status codes: removing one is breaking, adding one is not;
* response schemas (``responses.<code>.content.<media>.schema``): a removed
  property, a changed ``type`` or a narrowed ``enum`` is breaking; a new
  property or a widened ``enum`` is not.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers such as ``#/components/schemas/User`` are
resolved.  Changes are sorted by path, method in :data:`HTTP_METHODS` order,
location and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "OpenApiDiff", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the changed element, for example
    ``parameters.query.limit``, ``requestBody[application/json].address.zip``
    or ``responses.200[application/json].items[].id``; it is empty for path
    and method changes.
    """

    path: str
    method: str | None
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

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


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, path: str, method: str | None, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            if path not in new_paths:
                self.add(path, None, "", "endpoint_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add(path, None, "", "endpoint_added", False, f"path {path} was added")
            else:
                self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "method_removed", True, f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "method_added", False, f"operation {route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self.compare_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.compare_request(path, method, old_operation, new_operation)
                self.compare_responses(path, method, old_operation, new_operation)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    result[(location, name)] = (
                        location == "path" or parameter.get("required") is True
                    )
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], bool],
        new: dict[tuple[str, str], bool],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (location, name), required in new.items():
            where = f"parameters.{location}.{name}"
            if required and not old.get((location, name), False):
                self.add(
                    path, method, where, "required_parameter_added", True,
                    f"operation {route} now requires {location} parameter {name!r}",
                )
            elif (location, name) not in old:
                self.add(
                    path, method, where, "optional_parameter_added", False,
                    f"operation {route} accepts new optional {location} parameter {name!r}",
                )

    def compare_request(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        old_body = _mapping(_resolve(self.base, old_operation.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_operation.get("requestBody")))
        self.compare_content(path, method, "requestBody", old_body, new_body, request=True)

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = {str(code): r for code, r in _mapping(old_operation.get("responses")).items()}
        new_responses = {str(code): r for code, r in _mapping(new_operation.get("responses")).items()}
        for code in sorted(old_responses.keys() | new_responses.keys()):
            where = f"responses.{code}"
            if code not in new_responses:
                self.add(
                    path, method, where, "response_status_removed", True,
                    f"operation {route} no longer returns status {code}",
                )
            elif code not in old_responses:
                self.add(
                    path, method, where, "response_status_added", False,
                    f"operation {route} may now return status {code}",
                )
            else:
                old_response = _mapping(_resolve(self.base, old_responses[code]))
                new_response = _mapping(_resolve(self.candidate, new_responses[code]))
                self.compare_content(path, method, where, old_response, new_response, request=False)

    def compare_content(
        self, path: str, method: str, where: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self.compare_schema(
                path,
                method,
                f"{where}[{media}]",
                _mapping(old_content[media]).get("schema"),
                _mapping(new_content[media]).get("schema"),
                request=request,
                seen=frozenset(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        old_schema: object,
        new_schema: object,
        *,
        request: bool,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_schema)
        new = _resolve(self.candidate, new_schema)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                path, method, where, "type_changed", True,
                f"{where} changed type from {old_type!r} to {new_type!r}",
            )
            return

        self.compare_enum(path, method, where, old.get("enum"), new.get("enum"))

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            field = f"{where}.{name}"
            if name not in new_properties:
                if request:
                    self.add(
                        path, method, field, "request_field_removed", False,
                        f"request field {field} is no longer accepted",
                    )
                else:
                    self.add(
                        path, method, field, "response_property_removed", True,
                        f"response property {field} was removed",
                    )
            elif name not in old_properties:
                if request and name in new_required:
                    self.add(
                        path, method, field, "required_request_field_added", True,
                        f"request field {field} was added as required",
                    )
                elif request:
                    self.add(
                        path, method, field, "optional_request_field_added", False,
                        f"optional request field {field} was added",
                    )
                else:
                    self.add(
                        path, method, field, "response_property_added", False,
                        f"response property {field} was added",
                    )
            else:
                if request and name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "request_field_became_required", True,
                        f"request field {field} is now required",
                    )
                self.compare_schema(
                    path, method, field, old_properties[name], new_properties[name],
                    request=request, seen=seen,
                )

        if "items" in old and "items" in new:
            self.compare_schema(
                path, method, f"{where}[]", old["items"], new["items"],
                request=request, seen=seen,
            )

    def compare_enum(
        self, path: str, method: str, where: str, old_enum: object, new_enum: object
    ) -> None:
        old_values = old_enum if isinstance(old_enum, list) else None
        new_values = new_enum if isinstance(new_enum, list) else None
        if old_values == new_values:
            return
        if new_values is not None and (
            old_values is None or any(value not in new_values for value in old_values)
        ):
            self.add(
                path, method, where, "enum_narrowed", True,
                f"{where} enum was narrowed to {new_values!r}",
            )
        elif old_values is None or any(value not in old_values for value in new_values or ()):
            self.add(
                path, method, where, "enum_widened", False,
                f"{where} enum was widened" if new_values is None
                else f"{where} enum was widened to {new_values!r}",
            )


def _sort_key(change: ApiChange) -> tuple:
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document, in the same form.

    Returns:
        The sorted changes; ``has_breaking_changes`` is ``True`` when any of
        them would break an existing client.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparer = _Comparer(base, candidate)
    comparer.compare()
    return OpenApiDiff(tuple(sorted(comparer.changes, key=_sort_key)))
