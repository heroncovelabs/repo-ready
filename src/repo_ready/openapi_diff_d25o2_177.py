"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec --
paths, HTTP methods, parameters, JSON request body schemas and response
status codes with their schemas -- and returns a :class:`DiffResult` holding
one :class:`ChangeRecord` per difference plus a ``has_breaking_changes``
verdict suitable for a CI gate.

Breaking changes:

* a removed path, operation or response status code;
* a parameter that is newly required (added as required, or made required);
* a request body that became required;
* a request schema field that is newly required;
* an enum that lost values (narrowed), anywhere in a schema;
* a schema ``type`` that changed;
* a property removed from a response schema.

Non-breaking changes are everything additive: new paths, operations and
status codes, new optional parameters and request fields, new response
properties, widened enums, and requirements that were relaxed.

Schemas are compared recursively through ``properties`` and array
``items``.  Local ``$ref`` pointers such as ``#/components/schemas/User``
are resolved; a reference cycle stops the descent at the repeated pointer.

Records are sorted by path, method, location, then kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffResult",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names where in the operation the change is, for
    example ``request.body.address.zip`` or ``responses.200.id``; it is
    ``""`` for path and operation changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffResult:
    """All changes between two documents, sorted, and the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(
            ChangeRecord(self.path, self.method, location, kind, breaking, message)
        )

    # -- document structure -------------------------------------------------

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add("", "path_removed", True, f"path {path} was removed")
            elif path not in old_paths:
                self.add("", "path_added", False, f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes)))

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if new_op is None:
                self.add("", "operation_removed", True, f"operation {route} was removed")
            elif old_op is None:
                self.add("", "operation_added", False, f"operation {route} was added")
            else:
                old_op, new_op = _mapping(old_op), _mapping(new_op)
                self.diff_parameters(
                    _parameters(self.base, old_item, old_op),
                    _parameters(self.candidate, new_item, new_op),
                )
                self.diff_request_body(old_op, new_op)
                self.diff_responses(old_op, new_op)

    def diff_parameters(self, old: dict, new: dict) -> None:
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameters.{location}.{name}"
            if key not in new:
                self.add(where, "parameter_removed", False,
                         f"{location} parameter {name!r} was removed")
                continue
            new_required, new_schema = new[key]
            if key not in old:
                if new_required:
                    self.add(where, "required_parameter_added", True,
                             f"required {location} parameter {name!r} was added")
                else:
                    self.add(where, "optional_parameter_added", False,
                             f"optional {location} parameter {name!r} was added")
                continue
            old_required, old_schema = old[key]
            if new_required and not old_required:
                self.add(where, "parameter_became_required", True,
                         f"{location} parameter {name!r} is now required")
            elif old_required and not new_required:
                self.add(where, "parameter_became_optional", False,
                         f"{location} parameter {name!r} is now optional")
            self.diff_schema(old_schema, new_schema, where, request=True, seen=frozenset())

    def diff_request_body(self, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _resolve(self.base, old_op.get("requestBody"))
        new_body = _resolve(self.candidate, new_op.get("requestBody"))
        if old_body is None and new_body is None:
            return
        where = "request.body"
        if new_body is None:
            self.add(where, "request_body_removed", False, "request body was removed")
            return
        if old_body is None:
            required = new_body.get("required") is True
            self.add(where, "request_body_added", required,
                     f"{'required' if required else 'optional'} request body was added")
            return
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(where, "request_body_became_required", True, "request body is now required")
        self.diff_schema(_json_schema(old_body), _json_schema(new_body), where,
                         request=True, seen=frozenset())

    def diff_responses(self, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        for status in sorted(map(str, old_responses.keys() | new_responses.keys())):
            where = f"responses.{status}"
            old_response = _resolve(self.base, _lookup(old_responses, status))
            new_response = _resolve(self.candidate, _lookup(new_responses, status))
            if new_response is None:
                self.add(where, "response_removed", True, f"response {status} was removed")
            elif old_response is None:
                self.add(where, "response_added", False, f"response {status} was added")
            else:
                self.diff_schema(_json_schema(old_response), _json_schema(new_response),
                                 where, request=False, seen=frozenset())

    # -- schemas ------------------------------------------------------------

    def diff_schema(
        self, old: object, new: object, where: str, *, request: bool, seen: frozenset
    ) -> None:
        """Compare two schemas; ``request`` selects the direction of compatibility."""
        refs = {node["$ref"] for node in (old, new)
                if isinstance(node, Mapping) and isinstance(node.get("$ref"), str)}
        if refs & seen:
            return
        seen = seen | refs
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))
        if not old or not new:
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(where, "type_changed", True,
                     f"{where} type changed from {old_type!r} to {new_type!r}")
            return

        self.diff_enum(old.get("enum"), new.get("enum"), where)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(_strings(old.get("required")))
        new_required = set(_strings(new.get("required")))
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                self.add(field, "property_removed", not request,
                         f"{'request' if request else 'response'} property {field} was removed")
            elif name not in old_props:
                if request and name in new_required:
                    self.add(field, "required_property_added", True,
                             f"required request property {field} was added")
                else:
                    self.add(field, "optional_property_added", False,
                             f"property {field} was added")
            else:
                self.diff_schema(old_props[name], new_props[name], field,
                                 request=request, seen=seen)
        if request:
            for name in sorted((new_required - old_required) & old_props.keys() & new_props.keys()):
                self.add(f"{where}.{name}", "property_became_required", True,
                         f"request property {where}.{name} is now required")

        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], f"{where}[]",
                             request=request, seen=seen)

    def diff_enum(self, old: object, new: object, where: str) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(where, "enum_narrowed", True,
                     f"{where} enum no longer allows {sorted(map(repr, removed))}")
        if added:
            self.add(where, "enum_widened", False,
                     f"{where} enum now also allows {sorted(map(repr, added))}")


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _strings(node: object) -> list[str]:
    return [item for item in node if isinstance(item, str)] if isinstance(node, list) else []


def _lookup(responses: Mapping, status: str) -> object:
    """Find a response by status code whether the key is ``"200"`` or ``200``."""
    for key, value in responses.items():
        if str(key) == status:
            return value
    return None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node``; unresolvable ones give ``None``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return None
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                return None
            node = node[token]
    return node


def _json_schema(body: Mapping) -> object:
    """Return the schema of a request body or response's JSON content."""
    content = _mapping(body.get("content"))
    media = content.get("application/json")
    if media is None and content:
        media = content[sorted(content)[0]]
    return _mapping(media).get("schema")


def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
    """Map ``(location, name)`` to ``(required, schema)`` for an operation.

    Operation-level parameters override path-level ones; path parameters
    are always required.
    """
    result: dict[tuple[str, str], tuple[bool, object]] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared if isinstance(declared, list) else []:
            parameter = _mapping(_resolve(document, entry))
            name, location = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(location, str):
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (required, parameter.get("schema"))
    return result


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI document ``candidate`` against ``base``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffResult` with every change sorted by path, method,
        location and kind; ``has_breaking_changes`` is ``True`` when any of
        them would break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
