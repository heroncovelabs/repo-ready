"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a subset of the spec shared
by a ``base`` and a ``candidate`` document:

* ``paths`` and their HTTP methods;
* operation parameters (path-level ones overridden by the operation's own),
  identified by location (``in``) and name;
* the ``requestBody`` schema of each media type;
* ``responses`` status codes and the schema of each media type.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved; recursive schemas
are compared once per pair of nodes.

Breaking changes are those that can fail an existing client:

* a removed path, method, response status code or media type;
* a new required parameter, or an optional one that became required;
* a newly required request field, or a request body that became required;
* an enum that lost values in a parameter or request schema (narrowed), or
  gained values in a response schema (a client may not handle the new value);
* a removed response property;
* a changed schema ``type``.

Additions a client may ignore are non-breaking: new paths, methods, status
codes, optional parameters and optional request fields, new response
properties, removed request fields and widened request enums.

The result's changes are sorted by path, method, location, kind and message,
so it depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "DiffResult",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the changed element inside the operation, for example
    ``parameters.query.limit``, ``requestBody.application/json.address.zip``
    or ``responses.200.application/json.items[].id``; it is empty for path
    and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffResult:
    """Sorted changes between two documents and the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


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


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, path: str, method: str, location: str, kind: str, severity: str, message: str
    ) -> None:
        self.changes.append(ApiChange(path, method, location, kind, severity, message))

    def old(self, node: object, label: str) -> Mapping:
        return _mapping(_resolve(self.base, node), label)

    def new(self, node: object, label: str) -> Mapping:
        return _mapping(_resolve(self.candidate, node), label)

    def diff_paths(self) -> None:
        old_paths = self.old(self.base.get("paths"), "base paths")
        new_paths = self.new(self.candidate.get("paths"), "candidate paths")
        for path in old_paths.keys() - new_paths.keys():
            self.add(path, "", "", "path_removed", BREAKING, f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.add(path, "", "", "path_added", NON_BREAKING, f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            old_item = self.old(old_paths[path], f"base path {path}")
            new_item = self.new(new_paths[path], f"candidate path {path}")
            self.diff_methods(path, old_item, new_item)

    def diff_methods(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "method_removed", BREAKING, f"{route} was removed")
            elif method in new_item and method not in old_item:
                self.add(path, method, "", "method_added", NON_BREAKING, f"{route} was added")
            elif method in old_item:
                old_op = self.old(old_item[method], f"base {route}")
                new_op = self.new(new_item[method], f"candidate {route}")
                self.diff_parameters(path, method, old_item, old_op, new_item, new_op)
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    def parameters(
        self, document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry), "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"parameter needs string 'name' and 'in': {parameter!r}")
                result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_item: Mapping,
        old_op: Mapping,
        new_item: Mapping,
        new_op: Mapping,
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in old_params.keys() | new_params.keys():
            location, name = key
            where = f"parameters.{location}.{name}"
            label = f"{location} parameter {name!r}"
            if key not in new_params:
                self.add(path, method, where, "parameter_removed", NON_BREAKING,
                         f"{label} was removed")
                continue
            required = location == "path" or new_params[key].get("required") is True
            if key not in old_params:
                if required:
                    self.add(path, method, where, "required_parameter_added", BREAKING,
                             f"required {label} was added")
                else:
                    self.add(path, method, where, "optional_parameter_added", NON_BREAKING,
                             f"optional {label} was added")
                continue
            was_required = location == "path" or old_params[key].get("required") is True
            if required and not was_required:
                self.add(path, method, where, "parameter_became_required", BREAKING,
                         f"{label} became required")
            self.diff_schema(path, method, where, _REQUEST,
                             old_params[key].get("schema"), new_params[key].get("schema"))

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = self.old(old_op.get("requestBody"), "base requestBody")
        new_body = self.new(new_op.get("requestBody"), "candidate requestBody")
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(path, method, "requestBody", "request_body_became_required", BREAKING,
                     "request body became required")
        self.diff_content(path, method, "requestBody", _REQUEST, old_body, new_body)

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = self.old(old_op.get("responses"), "base responses")
        new_responses = self.new(new_op.get("responses"), "candidate responses")
        old_codes = {str(code): code for code in old_responses}
        new_codes = {str(code): code for code in new_responses}
        for code in old_codes.keys() - new_codes.keys():
            self.add(path, method, f"responses.{code}", "response_removed", BREAKING,
                     f"response {code} was removed")
        for code in new_codes.keys() - old_codes.keys():
            self.add(path, method, f"responses.{code}", "response_added", NON_BREAKING,
                     f"response {code} was added")
        for code in old_codes.keys() & new_codes.keys():
            old_response = self.old(old_responses[old_codes[code]], f"base response {code}")
            new_response = self.new(new_responses[new_codes[code]], f"candidate response {code}")
            self.diff_content(path, method, f"responses.{code}", _RESPONSE,
                              old_response, new_response)

    def diff_content(
        self, path: str, method: str, where: str, side: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"), f"base {where} content")
        new_content = _mapping(new.get("content"), f"candidate {where} content")
        for media_type in old_content.keys() - new_content.keys():
            self.add(path, method, f"{where}.{media_type}", "media_type_removed", BREAKING,
                     f"{where} media type {media_type} was removed")
        for media_type in old_content.keys() & new_content.keys():
            old_media = _mapping(old_content[media_type], f"base {where} {media_type}")
            new_media = _mapping(new_content[media_type], f"candidate {where} {media_type}")
            self.diff_schema(path, method, f"{where}.{media_type}", side,
                             old_media.get("schema"), new_media.get("schema"))

    def diff_schema(
        self,
        path: str,
        method: str,
        where: str,
        side: str,
        old_node: object,
        new_node: object,
        visiting: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = self.old(old_node, f"base schema {where}")
        new = self.new(new_node, f"candidate schema {where}")
        pair = (id(old), id(new))
        if pair in visiting:
            return
        visiting = visiting | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, where, "type_changed", BREAKING,
                     f"{where} type changed from {old_type!r} to {new_type!r}")
            return

        self.diff_enum(path, method, where, side, old.get("enum"), new.get("enum"))

        old_props = _mapping(old.get("properties"), f"base {where} properties")
        new_props = _mapping(new.get("properties"), f"candidate {where} properties")
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in old_props.keys() - new_props.keys():
            field = f"{where}.{name}"
            if side == _RESPONSE:
                self.add(path, method, field, "response_field_removed", BREAKING,
                         f"response field {field} was removed")
            else:
                self.add(path, method, field, "request_field_removed", NON_BREAKING,
                         f"request field {field} was removed")
        if side == _REQUEST:
            for name in new_required - old_required:
                self.add(path, method, f"{where}.{name}", "required_field_added", BREAKING,
                         f"request field {where}.{name} is now required")
        for name in new_props.keys() - old_props.keys():
            field = f"{where}.{name}"
            if side == _RESPONSE:
                self.add(path, method, field, "response_field_added", NON_BREAKING,
                         f"response field {field} was added")
            elif name not in new_required:
                self.add(path, method, field, "optional_field_added", NON_BREAKING,
                         f"optional request field {field} was added")
        for name in old_props.keys() & new_props.keys():
            self.diff_schema(path, method, f"{where}.{name}", side,
                             old_props[name], new_props[name], visiting)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{where}[]", side,
                             old["items"], new["items"], visiting)

    def diff_enum(
        self, path: str, method: str, where: str, side: str, old: object, new: object
    ) -> None:
        if old is None or new is None:
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            severity = BREAKING if side == _REQUEST else NON_BREAKING
            self.add(path, method, where, "enum_narrowed", severity,
                     f"{where} enum no longer allows {', '.join(sorted(map(repr, removed)))}")
        if added:
            severity = BREAKING if side == _RESPONSE else NON_BREAKING
            self.add(path, method, where, "enum_widened", severity,
                     f"{where} enum now allows {', '.join(sorted(map(repr, added)))}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the classified changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current (published) document, as parsed JSON or YAML.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose changes are sorted and whose
        ``has_breaking_changes`` is ``True`` when any change is breaking.

    Raises:
        ValueError: When a document, path item, operation, parameter or
            schema is malformed, or a ``$ref`` is not local or unresolvable.
    """
    differ = _Differ(_mapping(base, "base"), _mapping(candidate, "candidate"))
    differ.diff_paths()
    return DiffResult(tuple(sorted(set(differ.changes))))
