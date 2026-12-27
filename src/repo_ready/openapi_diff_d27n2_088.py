"""Compare two OpenAPI 3 documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiff` holding one
:class:`ApiChange` per difference.  :data:`CHANGE_KINDS` maps each kind to
whether it is breaking:

``path_removed`` / ``path_added``
    A path only one document declares.  Its operations are not reported
    separately.
``operation_removed`` / ``operation_added``
    An HTTP method only one side of a kept path declares.
``required_parameter_added`` / ``optional_parameter_added``
    A parameter, identified by name and location (``in``), that only the
    candidate declares.  Path parameters are always required.
``parameter_became_required``
    An optional parameter the candidate requires.
``required_request_field_added`` / ``optional_request_field_added``
    A request body property that only the candidate declares.
``request_field_became_required``
    A request body property the candidate lists in ``required``.
``enum_narrowed`` / ``enum_widened``
    A parameter or request body schema whose ``enum`` drops or adds values.
    Introducing an ``enum`` where there was none narrows it.
``response_removed`` / ``response_added``
    A status code only one side of a kept operation declares.
``response_property_removed`` / ``response_property_added``
    A response body property only one side declares.

Request and response bodies are compared through their ``application/json``
schema.  Schemas are compared recursively through ``properties`` and array
``items``, and local ``$ref`` pointers are resolved; recursive schemas are
walked once.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
target, then kind in :data:`CHANGE_KINDS` order, so the result depends only
on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "compare_openapi",
]

#: Every change kind, mapped to whether it breaks existing clients.
CHANGE_KINDS = {
    "path_removed": True,
    "path_added": False,
    "operation_removed": True,
    "operation_added": False,
    "required_parameter_added": True,
    "optional_parameter_added": False,
    "parameter_became_required": True,
    "required_request_field_added": True,
    "optional_request_field_added": False,
    "request_field_became_required": True,
    "enum_narrowed": True,
    "enum_widened": False,
    "response_removed": True,
    "response_added": False,
    "response_property_removed": True,
    "response_property_added": False,
}
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_JSON = "application/json"


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``target`` names what changed inside the operation, for example
    ``parameters.query.limit``, ``requestBody.address.city``,
    ``responses.200`` or ``responses.200.items[].id``; it is ``None`` for
    path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """The gate verdict: ``True`` when any change breaks clients."""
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


def _parameters(document: Mapping, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(location, name)`` to its resolved declaration."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve(document, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
        result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    """Map each method of path ``item`` to its operation object."""
    operations: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in item:
            operations[method] = _mapping(item[method], f"{label}: operation {method}")
    return operations


def _json_schema(document: Mapping, holder: object, label: str) -> object:
    """Return the ``application/json`` schema of a request body or response."""
    holder = _mapping(_resolve(document, holder, label), label)
    content = _mapping(holder.get("content"), f"{label}: 'content'")
    return _mapping(content.get(_JSON), f"{label}: {_JSON}").get("schema")


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.target or "",
        _KIND_ORDER[change.kind],
    )


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, path: str, method: str | None, target: str | None, message: str) -> None:
        self.changes.append(ApiChange(kind, CHANGE_KINDS[kind], path, method, target, message))

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in old_paths.keys() - new_paths.keys():
            self.add("path_removed", path, None, None, f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.add("path_added", path, None, None, f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            old_item = _mapping(old_paths[path], f"base path item {path!r}")
            new_item = _mapping(new_paths[path], f"candidate path item {path!r}")
            self.compare_path(path, old_item, new_item)

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        old_operations = _operations(old_item, f"base {path}")
        new_operations = _operations(new_item, f"candidate {path}")
        old_shared = _parameters(self.base, old_item.get("parameters"), f"base {path}")
        new_shared = _parameters(self.candidate, new_item.get("parameters"), f"candidate {path}")
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method not in new_operations:
                if method in old_operations:
                    self.add("operation_removed", path, method, None, f"operation {route} was removed")
                continue
            if method not in old_operations:
                self.add("operation_added", path, method, None, f"operation {route} was added")
                continue
            old_operation, new_operation = old_operations[method], new_operations[method]
            old_parameters = {
                **old_shared,
                **_parameters(self.base, old_operation.get("parameters"), f"base {route}"),
            }
            new_parameters = {
                **new_shared,
                **_parameters(self.candidate, new_operation.get("parameters"), f"candidate {route}"),
            }
            self.compare_parameters(path, method, old_parameters, new_parameters)
            self.compare_request_body(path, method, old_operation, new_operation)
            self.compare_responses(path, method, old_operation, new_operation)

    def compare_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (location, name), parameter in new_parameters.items():
            target = f"parameters.{location}.{name}"
            old_parameter = old_parameters.get((location, name))
            if old_parameter is None:
                if _is_required(parameter):
                    self.add(
                        "required_parameter_added", path, method, target,
                        f"operation {route} now requires {location} parameter {name!r}",
                    )
                else:
                    self.add(
                        "optional_parameter_added", path, method, target,
                        f"operation {route} accepts new optional {location} parameter {name!r}",
                    )
                continue
            if _is_required(parameter) and not _is_required(old_parameter):
                self.add(
                    "parameter_became_required", path, method, target,
                    f"operation {route} now requires {location} parameter {name!r}",
                )
            self.compare_schema(
                path, method, target, old_parameter.get("schema"), parameter.get("schema"),
                request=True,
            )

    def compare_request_body(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_schema = _json_schema(self.base, old_operation.get("requestBody"), f"base {route} requestBody")
        new_schema = _json_schema(
            self.candidate, new_operation.get("requestBody"), f"candidate {route} requestBody"
        )
        self.compare_schema(path, method, "requestBody", old_schema, new_schema, request=True)

    def compare_responses(
        self, path: str, method: str, old_operation: Mapping, new_operation: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = {
            str(code): response
            for code, response in _mapping(old_operation.get("responses"), f"base {route} responses").items()
        }
        new_responses = {
            str(code): response
            for code, response in _mapping(
                new_operation.get("responses"), f"candidate {route} responses"
            ).items()
        }
        for code in old_responses.keys() - new_responses.keys():
            self.add(
                "response_removed", path, method, f"responses.{code}",
                f"operation {route} no longer returns status {code}",
            )
        for code in new_responses.keys() - old_responses.keys():
            self.add(
                "response_added", path, method, f"responses.{code}",
                f"operation {route} may now return status {code}",
            )
        for code in old_responses.keys() & new_responses.keys():
            label = f"{route} response {code}"
            self.compare_schema(
                path, method, f"responses.{code}",
                _json_schema(self.base, old_responses[code], f"base {label}"),
                _json_schema(self.candidate, new_responses[code], f"candidate {label}"),
                request=False,
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        target: str,
        old_schema: object,
        new_schema: object,
        *,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        """Report changes between two schemas seen at ``target``.

        ``request`` selects the client-to-server rules (new required fields
        and narrowed enums break) over the server-to-client ones (removed
        properties break).
        """
        route = f"{method.upper()} {path}"
        old_schema = _resolve(self.base, old_schema, f"base {route} {target}")
        new_schema = _resolve(self.candidate, new_schema, f"candidate {route} {target}")
        if not isinstance(old_schema, Mapping) or not isinstance(new_schema, Mapping):
            return
        pair = (id(old_schema), id(new_schema))
        if pair in seen:
            return
        seen = seen | {pair}

        if request:
            self.compare_enum(path, method, target, old_schema.get("enum"), new_schema.get("enum"))
        old_properties = _mapping(old_schema.get("properties"), f"base {route} {target} properties")
        new_properties = _mapping(new_schema.get("properties"), f"candidate {route} {target} properties")
        if request:
            old_required = set(old_schema.get("required") or ())
            new_required = set(new_schema.get("required") or ())
            for name in new_properties.keys() - old_properties.keys():
                field = f"{target}.{name}"
                if name in new_required:
                    self.add(
                        "required_request_field_added", path, method, field,
                        f"operation {route} now requires request field {field}",
                    )
                else:
                    self.add(
                        "optional_request_field_added", path, method, field,
                        f"operation {route} accepts new optional request field {field}",
                    )
            for name in (new_properties.keys() & old_properties.keys()) & (new_required - old_required):
                field = f"{target}.{name}"
                self.add(
                    "request_field_became_required", path, method, field,
                    f"operation {route} now requires request field {field}",
                )
        else:
            for name in old_properties.keys() - new_properties.keys():
                field = f"{target}.{name}"
                self.add(
                    "response_property_removed", path, method, field,
                    f"operation {route} no longer returns property {field}",
                )
            for name in new_properties.keys() - old_properties.keys():
                field = f"{target}.{name}"
                self.add(
                    "response_property_added", path, method, field,
                    f"operation {route} now returns property {field}",
                )

        for name in old_properties.keys() & new_properties.keys():
            self.compare_schema(
                path, method, f"{target}.{name}", old_properties[name], new_properties[name],
                request=request, seen=seen,
            )
        if "items" in old_schema and "items" in new_schema:
            self.compare_schema(
                path, method, f"{target}[]", old_schema["items"], new_schema["items"],
                request=request, seen=seen,
            )

    def compare_enum(
        self, path: str, method: str, target: str, old_enum: object, new_enum: object
    ) -> None:
        route = f"{method.upper()} {path}"
        if not isinstance(new_enum, list):
            return
        if not isinstance(old_enum, list):
            self.add(
                "enum_narrowed", path, method, target,
                f"operation {route} now restricts {target} to {new_enum!r}",
            )
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self.add(
                "enum_narrowed", path, method, target,
                f"operation {route} no longer accepts {removed!r} for {target}",
            )
        if added:
            self.add(
                "enum_widened", path, method, target,
                f"operation {route} now accepts {added!r} for {target}",
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads`
            returns.
        candidate: The proposed document.

    Returns:
        The sorted changes; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths``, a path item, an operation, a parameter,
            a body or a schema is malformed, or a ``$ref`` is not local or
            cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiff(tuple(sorted(differ.changes, key=_sort_key)))
