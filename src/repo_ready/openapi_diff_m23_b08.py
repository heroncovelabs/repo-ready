"""Compare two OpenAPI 3.x documents and classify each difference.

Pure standard library.  :func:`compare_openapi` walks a subset of the
specification -- paths, HTTP methods, parameters, JSON request bodies and
responses -- in a ``base`` and a ``candidate`` document and returns a
:class:`DiffResult` holding one :class:`Change` per difference.

A change is *breaking* when a client written against ``base`` may fail
against ``candidate``:

* a path, an operation, a response status code or a media type was removed;
* a parameter, request body or request field is newly required;
* an enum lost values (or gained an ``enum`` restriction);
* a schema ``type`` changed;
* a response property was removed or is no longer required.

Additions -- new paths, operations, status codes, optional parameters,
optional request fields and response properties -- and relaxations such as
widened enums are non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``;
local ``$ref`` pointers (``#/components/...``) are resolved and recursive
schemas are visited once.  Sections a document omits, or that are not
objects, are treated as empty.

``location`` names where in the operation a change happened, for example
``parameters[query][limit]``, ``requestBody[application/json].address.city``
or ``responses[200][application/json].items[].id``.  Changes are sorted by
path, method in :data:`HTTP_METHODS` order, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "Change", "DiffResult", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes; ``location`` is empty for path and operation changes.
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
class DiffResult:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _required(schema: Mapping) -> set[str]:
    required = schema.get("required")
    return {name for name in required if isinstance(name, str)} if isinstance(required, list) else set()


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
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.location, change.kind)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []
        self._path = ""
        self._method: str | None = None

    def _add(self, kind: str, breaking: bool, location: str, message: str) -> None:
        self.changes.append(Change(kind, breaking, self._path, self._method, location, message))

    def run(self) -> DiffResult:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self._path, self._method = path, None
            if path not in new_paths:
                self._add("path_removed", True, "", f"path {path} was removed")
            elif path not in old_paths:
                self._add("path_added", False, "", f"path {path} was added")
            else:
                self._diff_path(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return DiffResult(tuple(sorted(self.changes, key=_sort_key)))

    def _diff_path(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self._method = method
            route = f"{method.upper()} {self._path}"
            if method in old_item and method not in new_item:
                self._add("operation_removed", True, "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self._add("operation_added", False, "", f"operation {route} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self._diff_parameters(
                    self._parameters(self.base, old_item, old_op),
                    self._parameters(self.candidate, new_item, new_op),
                )
                self._diff_request_body(old_op.get("requestBody"), new_op.get("requestBody"))
                self._diff_responses(_mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def _parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple, Mapping]:
        """Map ``(in, name)`` to each effective parameter; operation-level wins."""
        result: dict[tuple, Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared if isinstance(declared, list) else []:
                parameter = _mapping(_resolve(document, entry))
                name, location = parameter.get("name"), parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    result[(location, name)] = parameter
        return result

    def _diff_parameters(self, old: dict[tuple, Mapping], new: dict[tuple, Mapping]) -> None:
        for key in sorted(old.keys() | new.keys()):
            location, name = key
            where = f"parameters[{location}][{name}]"
            label = f"{location} parameter {name!r}"
            if key not in new:
                self._add("parameter_removed", False, where, f"{label} was removed")
                continue
            required = location == "path" or new[key].get("required") is True
            if key not in old:
                if required:
                    self._add("required_parameter_added", True, where, f"required {label} was added")
                else:
                    self._add("optional_parameter_added", False, where, f"optional {label} was added")
                continue
            was_required = location == "path" or old[key].get("required") is True
            if required and not was_required:
                self._add("parameter_became_required", True, where, f"{label} became required")
            self._diff_schema(where, old[key].get("schema"), new[key].get("schema"), True, set())

    def _diff_request_body(self, old_body: object, new_body: object) -> None:
        old = _resolve(self.base, old_body)
        new = _resolve(self.candidate, new_body)
        where = "requestBody"
        if old is None and new is None:
            return
        required = _mapping(new).get("required") is True
        if old is None:
            if required:
                self._add("request_body_added", True, where, "required request body was added")
            else:
                self._add("request_body_added", False, where, "optional request body was added")
            return
        if new is None:
            self._add("request_body_removed", False, where, "request body was removed")
            return
        if required and _mapping(old).get("required") is not True:
            self._add("request_body_became_required", True, where, "request body became required")
        self._diff_content(where, _mapping(old), _mapping(new), True)

    def _diff_responses(self, old: Mapping, new: Mapping) -> None:
        # Status codes may be written as integers by YAML loaders.
        old = {str(code): response for code, response in old.items()}
        new = {str(code): response for code, response in new.items()}
        for code in sorted(old.keys() | new.keys()):
            where = f"responses[{code}]"
            old_response, new_response = old.get(code), new.get(code)
            if new_response is None:
                self._add("response_removed", True, where, f"response {code} was removed")
            elif old_response is None:
                self._add("response_added", False, where, f"response {code} was added")
            else:
                self._diff_content(
                    where,
                    _mapping(_resolve(self.base, old_response)),
                    _mapping(_resolve(self.candidate, new_response)),
                    False,
                )

    def _diff_content(self, where: str, old: Mapping, new: Mapping, request: bool) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(old_content.keys() | new_content.keys()):
            at = f"{where}[{media}]"
            if media not in new_content:
                self._add("media_type_removed", True, at, f"media type {media} was removed")
            elif media not in old_content:
                self._add("media_type_added", False, at, f"media type {media} was added")
            else:
                self._diff_schema(
                    at,
                    _mapping(old_content[media]).get("schema"),
                    _mapping(new_content[media]).get("schema"),
                    request,
                    set(),
                )

    def _diff_schema(
        self, where: str, old_node: object, new_node: object, request: bool, seen: set
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        if (id(old), id(new)) in seen:
            return
        seen = seen | {(id(old), id(new))}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self._add("type_changed", True, where, f"type changed from {old_type!r} to {new_type!r}")
            return
        self._diff_enum(where, old.get("enum"), new.get("enum"))

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        for name in sorted(old_props.keys() | new_props.keys()):
            at = f"{where}.{name}"
            if request:
                self._diff_request_field(at, name, old_props, new_props, old_required, new_required)
            else:
                self._diff_response_property(at, name, old_props, new_props, old_required, new_required)
            if name in old_props and name in new_props:
                self._diff_schema(at, old_props[name], new_props[name], request, seen)

        if "items" in old and "items" in new:
            self._diff_schema(f"{where}[]", old["items"], new["items"], request, seen)

    def _diff_enum(self, where: str, old_enum: object, new_enum: object) -> None:
        if not isinstance(new_enum, list):
            return
        if not isinstance(old_enum, list):
            self._add("enum_narrowed", True, where, f"enum restriction {new_enum!r} was added")
            return
        removed = [value for value in old_enum if value not in new_enum]
        added = [value for value in new_enum if value not in old_enum]
        if removed:
            self._add("enum_narrowed", True, where, f"enum values {removed!r} were removed")
        if added:
            self._add("enum_widened", False, where, f"enum values {added!r} were added")

    def _diff_request_field(
        self, at: str, name: str, old: Mapping, new: Mapping, old_required: set, new_required: set
    ) -> None:
        if name not in new:
            self._add("request_field_removed", False, at, f"request field {name!r} was removed")
        elif name not in old:
            if name in new_required:
                self._add("required_request_field_added", True, at, f"required request field {name!r} was added")
            else:
                self._add("optional_request_field_added", False, at, f"optional request field {name!r} was added")
        elif name in new_required and name not in old_required:
            self._add("request_field_became_required", True, at, f"request field {name!r} became required")

    def _diff_response_property(
        self, at: str, name: str, old: Mapping, new: Mapping, old_required: set, new_required: set
    ) -> None:
        if name not in new:
            self._add("response_property_removed", True, at, f"response property {name!r} was removed")
        elif name not in old:
            self._add("response_property_added", False, at, f"response property {name!r} was added")
        elif name in old_required and name not in new_required:
            self._add(
                "response_property_became_optional", True, at, f"response property {name!r} is no longer required"
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return the classified changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping such as :func:`json.loads` returns.
        candidate: The proposed document.

    Returns:
        A :class:`DiffResult` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return _Differ(base, candidate).run()
