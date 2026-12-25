"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`diff_openapi` walks a subset of the
specification -- paths, HTTP methods, parameters, request body schemas and
response status codes with their schemas -- and returns a :class:`DiffReport`
holding one :class:`Change` per difference, each marked ``breaking`` or
``non-breaking``.

Breaking changes:

* a removed path (``endpoint_removed``) or HTTP method (``method_removed``);
* a new required parameter, or an optional parameter that became required;
* a request body that became required;
* a new required request field, or an optional one that became required;
* a removed response status code or response property;
* a narrowed enum (values removed, or an enum added to an unrestricted
  schema) and a changed ``type``, in request and response schemas alike.

Additions -- paths, methods, optional parameters, optional request fields,
response status codes, response properties and enum values -- are
non-breaking, as are removed parameters and request fields.

Schemas are compared recursively through ``properties`` and array ``items``.
Local ``$ref`` pointers (``#/components/...``) are resolved, and recursive
schemas are walked only once per pair of nodes.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location,
kind and message, so the report depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
    "DiffReport",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    such as ``parameters.query.limit``, ``requestBody.application/json.name``
    or ``responses.200.application/json.items[].id``; it is ``""`` for
    path- and method-level changes.
    """

    severity: str
    kind: str
    path: str
    method: str
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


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


def _sort_key(change: Change) -> tuple:
    method_order = _METHOD_ORDER.get(change.method, -1)
    return (change.path, method_order, change.location, change.kind, change.message)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(
        self, severity: str, kind: str, path: str, method: str, location: str, message: str
    ) -> None:
        self.changes.append(Change(severity, kind, path, method, location, message))

    def run(self) -> list[Change]:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add(BREAKING, "endpoint_removed", path, "", "", f"path {path} was removed")
            elif path not in base_paths:
                self.add(NON_BREAKING, "endpoint_added", path, "", "", f"path {path} was added")
            else:
                self.diff_path_item(path, base_paths[path], candidate_paths[path])
        return sorted(self.changes, key=_sort_key)

    def diff_path_item(self, path: str, old_item: object, new_item: object) -> None:
        old_item = _mapping(_resolve(self.base, old_item))
        new_item = _mapping(_resolve(self.candidate, new_item))
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.add(BREAKING, "method_removed", path, method, "", f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.add(NON_BREAKING, "method_added", path, method, "", f"{route} was added")
            elif old_op is not None:
                old_params = self.parameters(self.base, old_item, _mapping(old_op))
                new_params = self.parameters(self.candidate, new_item, _mapping(new_op))
                self.diff_parameters(path, method, old_params, new_params)
                self.diff_request_body(path, method, old_op, new_op)
                self.diff_responses(path, method, old_op, new_op)

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the operation's effective parameter objects."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    result[(location, name)] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_params: dict[tuple[str, str], Mapping],
        new_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old_params.keys() | new_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                self.add(NON_BREAKING, "parameter_removed", path, method, location,
                         f"{label} was removed")
                continue
            new_required = _parameter_required(new)
            if old is None:
                if new_required:
                    self.add(BREAKING, "required_parameter_added", path, method, location,
                             f"required {label} was added")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", path, method, location,
                             f"optional {label} was added")
                continue
            if new_required and not _parameter_required(old):
                self.add(BREAKING, "parameter_became_required", path, method, location,
                         f"{label} became required")
            self.diff_schema(path, method, location, old.get("schema"), new.get("schema"),
                             request=True)

    def diff_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", path, method, "requestBody",
                     "request body became required")
        self.diff_content(path, method, "requestBody", old_body, new_body, request=True)

    def diff_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(code): body for code, body in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): body for code, body in _mapping(new_op.get("responses")).items()}
        for status in sorted(old_responses.keys() | new_responses.keys()):
            location = f"responses.{status}"
            if status not in new_responses:
                self.add(BREAKING, "response_status_removed", path, method, location,
                         f"response status {status} was removed")
            elif status not in old_responses:
                self.add(NON_BREAKING, "response_status_added", path, method, location,
                         f"response status {status} was added")
            else:
                old = _mapping(_resolve(self.base, old_responses[status]))
                new = _mapping(_resolve(self.candidate, new_responses[status]))
                self.diff_content(path, method, location, old, new, request=False)

    def diff_content(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, request: bool
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                path,
                method,
                f"{location}.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                request=request,
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old: object,
        new: object,
        request: bool,
        seen: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old)
        new = _resolve(self.candidate, new)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(BREAKING, "type_changed", path, method, location,
                     f"type changed from {old_type!r} to {new_type!r}")
        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"))

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if request:
                self.diff_request_field(path, method, field, name,
                                        name in old_props, name in new_props,
                                        name in old_required, name in new_required)
            elif name not in new_props:
                self.add(BREAKING, "response_property_removed", path, method, field,
                         f"response property {name!r} was removed")
            elif name not in old_props:
                self.add(NON_BREAKING, "response_property_added", path, method, field,
                         f"response property {name!r} was added")
            if name in old_props and name in new_props:
                self.diff_schema(path, method, field, old_props[name], new_props[name],
                                 request, seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}[]", old["items"], new["items"],
                             request, seen)

    def diff_request_field(
        self,
        path: str,
        method: str,
        field: str,
        name: str,
        in_old: bool,
        in_new: bool,
        was_required: bool,
        is_required: bool,
    ) -> None:
        if not in_new:
            self.add(NON_BREAKING, "request_field_removed", path, method, field,
                     f"request field {name!r} was removed")
        elif not in_old and is_required:
            self.add(BREAKING, "required_request_field_added", path, method, field,
                     f"required request field {name!r} was added")
        elif not in_old:
            self.add(NON_BREAKING, "optional_request_field_added", path, method, field,
                     f"optional request field {name!r} was added")
        elif is_required and not was_required:
            self.add(BREAKING, "request_field_became_required", path, method, field,
                     f"request field {name!r} became required")

    def diff_enum(
        self, path: str, method: str, location: str, old: object, new: object
    ) -> None:
        if not isinstance(new, list):
            if isinstance(old, list):
                self.add(NON_BREAKING, "enum_widened", path, method, location,
                         "enum restriction was removed")
            return
        if not isinstance(old, list):
            self.add(BREAKING, "enum_narrowed", path, method, location,
                     f"enum restricted to {new!r}")
            return
        removed = [value for value in old if value not in new]
        added = [value for value in new if value not in old]
        if removed:
            self.add(BREAKING, "enum_narrowed", path, method, location,
                     f"enum values removed: {removed!r}")
        if added:
            self.add(NON_BREAKING, "enum_widened", path, method, location,
                     f"enum values added: {added!r}")


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The currently published document.
        candidate: The proposed replacement.

    Returns:
        A :class:`DiffReport` with every change sorted deterministically;
        its ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, is circular or cannot be
            resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return DiffReport(tuple(_Differ(base, candidate).run()))
