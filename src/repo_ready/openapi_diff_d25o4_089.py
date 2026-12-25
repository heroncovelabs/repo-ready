"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` compares a ``base`` document
with a ``candidate`` across a subset of OpenAPI 3.x:

* ``paths`` and their HTTP methods;
* operation parameters (path-level ones overridden by the operation's own,
  identified by location and name);
* ``requestBody`` schema fields, per media type present in both documents;
* ``responses`` status codes and their schema properties, per media type
  present in both documents.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved;
a recursive schema is compared once per pair of references.

Change kinds and their classification (see :data:`CHANGE_KINDS`):

=============================  ============  ===================================
kind                           breaking      meaning
=============================  ============  ===================================
``path_removed``               yes           a path no longer exists
``operation_removed``          yes           a method of a kept path was removed
``parameter_required``         yes           a parameter is new and required, or
                                             was optional and is now required
``request_field_required``     yes           a request field is new and required,
                                             or was optional and is now required
``enum_narrowed``              yes           an enum lost at least one value
``response_status_removed``    yes           a response status code was removed
``response_property_removed``  yes           a response property was removed
``path_added``                 no            a new path
``operation_added``            no            a new method on a kept path
``parameter_added``            no            a new optional parameter
``parameter_removed``          no            a parameter is no longer declared
``request_field_added``        no            a new optional request field
``request_field_removed``      no            a request field is no longer declared
``enum_widened``               no            an enum gained values
``response_status_added``      no            a new response status code
``response_property_added``    no            a new response property
=============================  ============  ===================================

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

#: Every change kind :func:`diff_openapi` reports.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_required",
    "parameter_added",
    "parameter_removed",
    "request_field_required",
    "request_field_added",
    "request_field_removed",
    "enum_narrowed",
    "enum_widened",
    "response_status_removed",
    "response_status_added",
    "response_property_removed",
    "response_property_added",
)

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_required",
        "request_field_required",
        "enum_narrowed",
        "response_status_removed",
        "response_property_removed",
    }
)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names what changed inside the operation, for example
    ``parameter query limit``, ``request application/json body.address.city``
    or ``response 200 application/json body.items[].id``; it is empty for
    path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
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

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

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


def _resolve(document: Mapping, node: object) -> tuple[object, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref_seen: str | None = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        ref_seen = ref
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node, ref_seen


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, kind: str, path: str, method: str | None, location: str, message: str) -> None:
        self.changes.append(
            ApiChange(kind, kind in BREAKING_KINDS, path, method, location, message)
        )

    def run(self) -> OpenApiDiff:
        old_paths = _mapping(self.base.get("paths"), "base 'paths'")
        new_paths = _mapping(self.candidate.get("paths"), "candidate 'paths'")
        for path in old_paths.keys() - new_paths.keys():
            self.add("path_removed", path, None, "", f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.add("path_added", path, None, "", f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            self.compare_path(
                path,
                _mapping(old_paths[path], f"base path {path!r}"),
                _mapping(new_paths[path], f"candidate path {path!r}"),
            )
        return OpenApiDiff(tuple(sorted(self.changes, key=_sort_key)))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        old_methods = {method for method in HTTP_METHODS if method in old_item}
        new_methods = {method for method in HTTP_METHODS if method in new_item}
        for method in old_methods - new_methods:
            self.add("operation_removed", path, method, "", f"{method.upper()} {path} was removed")
        for method in new_methods - old_methods:
            self.add("operation_added", path, method, "", f"{method.upper()} {path} was added")
        for method in old_methods & new_methods:
            label = f"{method.upper()} {path}"
            old_op = _mapping(old_item[method], f"base {label}")
            new_op = _mapping(new_item[method], f"candidate {label}")
            self.compare_parameters(
                path,
                method,
                self.parameters(self.base, old_item, old_op, f"base {label}"),
                self.parameters(self.candidate, new_item, new_op, f"candidate {label}"),
            )
            self.compare_request(path, method, old_op, new_op)
            self.compare_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Map each effective parameter's ``(location, name)`` to its definition."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in declared:
                parameter, _ = _resolve(document, entry)
                parameter = _mapping(parameter, f"{label}: parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameter {location} {name}"
            if key not in new:
                self.add("parameter_removed", path, method, where,
                         f"{route} no longer declares {location} parameter {name!r}")
                continue
            now_required = _is_required(new[key])
            if key not in old or (now_required and not _is_required(old[key])):
                if now_required:
                    self.add("parameter_required", path, method, where,
                             f"{route} now requires {location} parameter {name!r}")
                else:
                    self.add("parameter_added", path, method, where,
                             f"{route} accepts new optional {location} parameter {name!r}")
            if key in old:
                self.compare_schema(path, method, where, "request",
                                    old[key].get("schema"), new[key].get("schema"), set())

    def compare_request(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body, _ = _resolve(self.base, old_op.get("requestBody"))
        new_body, _ = _resolve(self.candidate, new_op.get("requestBody"))
        self.compare_content(path, method, "request", "request",
                             _mapping(old_body, "base requestBody"),
                             _mapping(new_body, "candidate requestBody"))

    def compare_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old = _mapping(old_op.get("responses"), f"base {route} responses")
        new = _mapping(new_op.get("responses"), f"candidate {route} responses")
        old_codes = {str(code): response for code, response in old.items()}
        new_codes = {str(code): response for code, response in new.items()}
        for code in old_codes.keys() - new_codes.keys():
            self.add("response_status_removed", path, method, f"response {code}",
                     f"{route} no longer returns status {code}")
        for code in new_codes.keys() - old_codes.keys():
            self.add("response_status_added", path, method, f"response {code}",
                     f"{route} may now return status {code}")
        for code in old_codes.keys() & new_codes.keys():
            old_response, _ = _resolve(self.base, old_codes[code])
            new_response, _ = _resolve(self.candidate, new_codes[code])
            self.compare_content(path, method, f"response {code}", "response",
                                 _mapping(old_response, f"base {route} {code}"),
                                 _mapping(new_response, f"candidate {route} {code}"))

    def compare_content(
        self, path: str, method: str, prefix: str, direction: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"), f"base {prefix} content")
        new_content = _mapping(new.get("content"), f"candidate {prefix} content")
        for media_type in old_content.keys() & new_content.keys():
            self.compare_schema(
                path, method, f"{prefix} {media_type} body", direction,
                _mapping(old_content[media_type], media_type).get("schema"),
                _mapping(new_content[media_type], media_type).get("schema"),
                set(),
            )

    def compare_schema(
        self,
        path: str,
        method: str,
        where: str,
        direction: str,
        old_node: object,
        new_node: object,
        visited: set[tuple[str | None, str | None]],
    ) -> None:
        old, old_ref = _resolve(self.base, old_node)
        new, new_ref = _resolve(self.candidate, new_node)
        if old_ref is not None or new_ref is not None:
            if (old_ref, new_ref) in visited:
                return
            visited = visited | {(old_ref, new_ref)}
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        route = f"{method.upper()} {path}"

        if isinstance(old.get("enum"), list) and isinstance(new.get("enum"), list):
            dropped = [value for value in old["enum"] if value not in new["enum"]]
            gained = [value for value in new["enum"] if value not in old["enum"]]
            if dropped:
                self.add("enum_narrowed", path, method, where,
                         f"{route} {where} no longer allows {dropped!r}")
            if gained:
                self.add("enum_widened", path, method, where,
                         f"{route} {where} now also allows {gained!r}")

        old_props = _mapping(old.get("properties"), f"base {where} properties")
        new_props = _mapping(new.get("properties"), f"candidate {where} properties")
        if direction == "request":
            old_required = set(old.get("required") or ())
            new_required = set(new.get("required") or ())
            for name in new_required - old_required:
                self.add("request_field_required", path, method, f"{where}.{name}",
                         f"{route} now requires request field {where}.{name}")
            for name in new_props.keys() - old_props.keys() - new_required:
                self.add("request_field_added", path, method, f"{where}.{name}",
                         f"{route} accepts new optional request field {where}.{name}")
            for name in old_props.keys() - new_props.keys():
                self.add("request_field_removed", path, method, f"{where}.{name}",
                         f"{route} no longer declares request field {where}.{name}")
        else:
            for name in old_props.keys() - new_props.keys():
                self.add("response_property_removed", path, method, f"{where}.{name}",
                         f"{route} {where} no longer returns property {name!r}")
            for name in new_props.keys() - old_props.keys():
                self.add("response_property_added", path, method, f"{where}.{name}",
                         f"{route} {where} now returns property {name!r}")
        for name in old_props.keys() & new_props.keys():
            self.compare_schema(path, method, f"{where}.{name}", direction,
                                old_props[name], new_props[name], visited)

        if "items" in old and "items" in new:
            self.compare_schema(path, method, f"{where}[]", direction,
                                old["items"], new["items"], visited)


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
        change.message,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as returned by :func:`json.loads`.
        candidate: The proposed document.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When ``paths``, a path item, an operation, a parameter,
            a request body, a response or a schema's ``properties`` is
            malformed, or a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
