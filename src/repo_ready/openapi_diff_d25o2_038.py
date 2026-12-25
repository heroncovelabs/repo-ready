"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a supported subset of a
``base`` and a ``candidate`` document -- paths, HTTP methods, parameters,
request body schemas and response status codes and schemas -- and returns an
:class:`OpenApiDiff` holding one :class:`ChangeRecord` per change.

Endpoints are identified by path and method:

``endpoint_removed`` (breaking) / ``endpoint_added``
    An operation that only one of the documents declares.
``required_parameter_added`` (breaking) / ``optional_parameter_added``
    A parameter, identified by name and location (``in``), that the
    candidate declares and the base did not.  An optional parameter that
    became required is also ``required_parameter_added``.  Path parameters
    are always required.
``response_removed`` (breaking) / ``response_added``
    A response status code that only one of the documents declares.

Schemas of parameters, of request bodies and of responses are compared for
each media type both documents declare, recursing into ``properties`` and
array ``items``:

``required_field_added`` (breaking) / ``optional_field_added``
    A request property that is new, or that became required.
``response_property_removed`` (breaking) / ``response_property_added``
    A response property that only one of the documents declares.
``enum_narrowed`` (breaking) / ``enum_widened``
    Enum values were removed (or an enum was introduced) / added.
``type_changed`` (breaking)
    The schema ``type`` differs; its subschemas are not compared further.

Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
and recursive schemas are compared only once per pair of schema objects.
Records are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One change between two OpenAPI documents.

    ``location`` names the changed element within the operation, such as
    ``"parameter query:limit"``, ``"response 404"`` or
    ``"request application/json $.address.city"``; it is empty for
    endpoint-level changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple:
        return (self.path, _METHOD_ORDER[self.method], self.location, self.kind, self.message)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base to a candidate document."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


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


def _endpoints(document: Mapping, label: str) -> dict[tuple[str, str], tuple[Mapping, object]]:
    """Map each ``(path, method)`` to its operation and path-level parameters."""
    endpoints: dict[tuple[str, str], tuple[Mapping, object]] = {}
    for path, item in _mapping(document.get("paths"), f"{label} paths").items():
        item = _mapping(item, f"{label} path {path}")
        for method in HTTP_METHODS:
            if method in item:
                operation = _mapping(item[method], f"{label} {method.upper()} {path}")
                endpoints[(path, method)] = (operation, item.get("parameters"))
    return endpoints


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(location, name)`` to its resolved definition."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _mapping(_resolve(document, entry, label), f"{label} parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _content(document: Mapping, node: object, label: str) -> Mapping:
    """Return the ``content`` map of a request body or response ``node``."""
    resolved = _mapping(_resolve(document, node, label), label)
    return _mapping(resolved.get("content"), f"{label} content")


class _Comparator:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(
        self, path: str, method: str, location: str, kind: str, breaking: bool, detail: str
    ) -> None:
        where = f" {location}" if location else ""
        message = f"{method.upper()} {path}{where}: {detail}"
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def compare(self) -> None:
        old_endpoints = _endpoints(self.base, "base")
        new_endpoints = _endpoints(self.candidate, "candidate")
        for path, method in old_endpoints.keys() - new_endpoints.keys():
            self.add(path, method, "", "endpoint_removed", True, "endpoint was removed")
        for path, method in new_endpoints.keys() - old_endpoints.keys():
            self.add(path, method, "", "endpoint_added", False, "endpoint was added")
        for key in old_endpoints.keys() & new_endpoints.keys():
            self.compare_operation(*key, old_endpoints[key], new_endpoints[key])

    def compare_operation(
        self,
        path: str,
        method: str,
        old: tuple[Mapping, object],
        new: tuple[Mapping, object],
    ) -> None:
        (old_operation, old_shared), (new_operation, new_shared) = old, new
        label = f"{method.upper()} {path}"
        old_parameters = {
            **_parameters(self.base, old_shared, f"base {path}"),
            **_parameters(self.base, old_operation.get("parameters"), f"base {label}"),
        }
        new_parameters = {
            **_parameters(self.candidate, new_shared, f"candidate {path}"),
            **_parameters(self.candidate, new_operation.get("parameters"), f"candidate {label}"),
        }
        for location, name in new_parameters:
            where = f"parameter {location}:{name}"
            new_parameter = new_parameters[(location, name)]
            old_parameter = old_parameters.get((location, name))
            if old_parameter is None:
                if _is_required(new_parameter):
                    self.add(path, method, where, "required_parameter_added", True,
                             "required parameter was added")
                else:
                    self.add(path, method, where, "optional_parameter_added", False,
                             "optional parameter was added")
                continue
            if _is_required(new_parameter) and not _is_required(old_parameter):
                self.add(path, method, where, "required_parameter_added", True,
                         "parameter became required")
            self.compare_schema(path, method, f"{where} $", old_parameter.get("schema"),
                                new_parameter.get("schema"), in_request=True)

        if "requestBody" in old_operation and "requestBody" in new_operation:
            old_content = _content(self.base, old_operation["requestBody"], f"base {label} request")
            new_content = _content(
                self.candidate, new_operation["requestBody"], f"candidate {label} request"
            )
            for media in old_content.keys() & new_content.keys():
                self.compare_schema(
                    path, method, f"request {media} $",
                    _mapping(old_content[media], media).get("schema"),
                    _mapping(new_content[media], media).get("schema"),
                    in_request=True,
                )

        old_responses = _mapping(old_operation.get("responses"), f"base {label} responses")
        new_responses = _mapping(new_operation.get("responses"), f"candidate {label} responses")
        for status in old_responses.keys() - new_responses.keys():
            self.add(path, method, f"response {status}", "response_removed", True,
                     "response status was removed")
        for status in new_responses.keys() - old_responses.keys():
            self.add(path, method, f"response {status}", "response_added", False,
                     "response status was added")
        for status in old_responses.keys() & new_responses.keys():
            old_content = _content(self.base, old_responses[status], f"base {label} {status}")
            new_content = _content(
                self.candidate, new_responses[status], f"candidate {label} {status}"
            )
            for media in old_content.keys() & new_content.keys():
                self.compare_schema(
                    path, method, f"response {status} {media} $",
                    _mapping(old_content[media], media).get("schema"),
                    _mapping(new_content[media], media).get("schema"),
                    in_request=False,
                )

    def compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        old: object,
        new: object,
        in_request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old, f"base {where}")
        new = _resolve(self.candidate, new, f"candidate {where}")
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, where, "type_changed", True,
                     f"type changed from {old_type!r} to {new_type!r}")
            return

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if isinstance(new_enum, list):
            if old_enum is None:
                self.add(path, method, where, "enum_narrowed", True,
                         f"values are now restricted to {new_enum!r}")
            elif isinstance(old_enum, list):
                removed = [value for value in old_enum if value not in new_enum]
                added = [value for value in new_enum if value not in old_enum]
                if removed:
                    self.add(path, method, where, "enum_narrowed", True,
                             f"enum values {removed!r} were removed")
                if added:
                    self.add(path, method, where, "enum_widened", False,
                             f"enum values {added!r} were added")

        old_properties = _mapping(old.get("properties"), f"base {where} properties")
        new_properties = _mapping(new.get("properties"), f"candidate {where} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in old_properties.keys() | new_properties.keys():
            field = f"{where}.{name}"
            if name not in new_properties:
                if not in_request:
                    self.add(path, method, field, "response_property_removed", True,
                             "response property was removed")
            elif name not in old_properties:
                if not in_request:
                    self.add(path, method, field, "response_property_added", False,
                             "response property was added")
                elif name in new_required:
                    self.add(path, method, field, "required_field_added", True,
                             "required field was added")
                else:
                    self.add(path, method, field, "optional_field_added", False,
                             "optional field was added")
            else:
                if in_request and name in new_required and name not in old_required:
                    self.add(path, method, field, "required_field_added", True,
                             "field became required")
                self.compare_schema(path, method, field, old_properties[name],
                                    new_properties[name], in_request, seen)

        if "items" in old and "items" in new:
            self.compare_schema(path, method, f"{where}[]", old["items"], new["items"],
                                in_request, seen)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document.

    Returns:
        The sorted change records; ``has_breaking_changes`` is the verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document that is compared is malformed,
            or a ``$ref`` is not local or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare()
    return OpenApiDiff(tuple(sorted(comparator.changes, key=ChangeRecord.sort_key)))
