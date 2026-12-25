"""Compare two OpenAPI 3.x documents and classify their changes.

Pure standard library.  :func:`compare_openapi` walks a subset of the spec:
paths, HTTP methods, parameters, JSON-like request body schemas and response
status codes with their schemas.  Every difference becomes a
:class:`ChangeRecord` whose ``severity`` is ``"breaking"`` or
``"non_breaking"``:

Breaking
    A removed path, method or response status code; a parameter, request
    body or request field that is newly required (added as required, or
    optional before); an enum that lost values; a removed response property.
Non-breaking
    An added path, method or response status code; an added optional
    parameter or request field; an enum that gained values; an added
    response property; a removed request field.

Schemas are compared recursively through ``properties`` and array
``items``, so nested objects are diffed field by field.  Local ``$ref``
pointers (``#/components/...``) are resolved; recursion stops at a ``$ref``
already visited on the current branch, so self-referencing schemas terminate.

Records are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level
    changes.  ``location`` names the changed element within the operation,
    e.g. ``"parameters.query.limit"``, ``"requestBody.application/json.address.zip"``
    or ``"responses.200.application/json.items[].id"``; it is ``""`` for
    path and method changes.
    """

    severity: str
    kind: str
    path: str
    method: str | None
    location: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.severity == NON_BREAKING)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, severity: str, kind: str, path: str, method: str | None,
            location: str, message: str) -> None:
        self.changes.append(ChangeRecord(severity, kind, path, method, location, message))

    def run(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() - new_paths.keys()):
            self.add(BREAKING, "path_removed", path, None, "", f"path {path} was removed")
        for path in sorted(new_paths.keys() - old_paths.keys()):
            self.add(NON_BREAKING, "path_added", path, None, "", f"path {path} was added")
        for path in sorted(old_paths.keys() & new_paths.keys()):
            self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            route = f"{method.upper()} {path}"
            if old_op is not None and new_op is None:
                self.add(BREAKING, "method_removed", path, method, "", f"{route} was removed")
            elif old_op is None and new_op is not None:
                self.add(NON_BREAKING, "method_added", path, method, "", f"{route} was added")
            elif old_op is not None:
                op = (path, method)
                self.diff_parameters(
                    op,
                    _parameters(self.base, old_item, _mapping(old_op)),
                    _parameters(self.candidate, new_item, _mapping(new_op)),
                )
                self.diff_request_body(
                    op,
                    _mapping(_resolve(self.base, _mapping(old_op).get("requestBody"))),
                    _mapping(_resolve(self.candidate, _mapping(new_op).get("requestBody"))),
                )
                self.diff_responses(
                    op,
                    _mapping(_mapping(old_op).get("responses")),
                    _mapping(_mapping(new_op).get("responses")),
                )

    def diff_parameters(self, op: tuple[str, str], old: dict[tuple[str, str], bool],
                        new: dict[tuple[str, str], bool]) -> None:
        for (where, name), required in new.items():
            location = f"parameters.{where}.{name}"
            label = f"{where} parameter {name!r}"
            if (where, name) not in old:
                if required:
                    self.add(BREAKING, "required_parameter_added", *op, location,
                             f"new required {label}")
                else:
                    self.add(NON_BREAKING, "optional_parameter_added", *op, location,
                             f"new optional {label}")
            elif required and not old[(where, name)]:
                self.add(BREAKING, "parameter_became_required", *op, location,
                         f"{label} is now required")

    def diff_request_body(self, op: tuple[str, str], old: Mapping, new: Mapping) -> None:
        if new.get("required") is True and old.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", *op, "requestBody",
                     "request body is now required")
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                op, f"requestBody.{media}", request=True,
                old=_mapping(old_content[media]).get("schema"),
                new=_mapping(new_content[media]).get("schema"),
                seen=frozenset(),
            )

    def diff_responses(self, op: tuple[str, str], old: Mapping, new: Mapping) -> None:
        old_codes = {str(code): value for code, value in old.items()}
        new_codes = {str(code): value for code, value in new.items()}
        for code in sorted(old_codes.keys() - new_codes.keys()):
            self.add(BREAKING, "response_status_removed", *op, f"responses.{code}",
                     f"response status {code} was removed")
        for code in sorted(new_codes.keys() - old_codes.keys()):
            self.add(NON_BREAKING, "response_status_added", *op, f"responses.{code}",
                     f"response status {code} was added")
        for code in sorted(old_codes.keys() & new_codes.keys()):
            old_content = _mapping(_mapping(_resolve(self.base, old_codes[code])).get("content"))
            new_content = _mapping(
                _mapping(_resolve(self.candidate, new_codes[code])).get("content")
            )
            for media in sorted(old_content.keys() & new_content.keys()):
                self.diff_schema(
                    op, f"responses.{code}.{media}", request=False,
                    old=_mapping(old_content[media]).get("schema"),
                    new=_mapping(new_content[media]).get("schema"),
                    seen=frozenset(),
                )

    def diff_schema(self, op: tuple[str, str], location: str, *, request: bool,
                    old: object, new: object, seen: frozenset[str]) -> None:
        refs = {node["$ref"] for node in (old, new)
                if isinstance(node, Mapping) and isinstance(node.get("$ref"), str)}
        if refs & seen:
            return
        seen = seen | refs
        old_schema = _mapping(_resolve(self.base, old))
        new_schema = _mapping(_resolve(self.candidate, new))

        old_enum, new_enum = old_schema.get("enum"), new_schema.get("enum")
        if isinstance(old_enum, list) and isinstance(new_enum, list):
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self.add(BREAKING, "enum_narrowed", *op, location,
                         f"enum at {location} no longer allows {removed!r}")
            if added:
                self.add(NON_BREAKING, "enum_widened", *op, location,
                         f"enum at {location} now also allows {added!r}")

        old_props = _mapping(old_schema.get("properties"))
        new_props = _mapping(new_schema.get("properties"))
        old_required = set(old_schema.get("required") or ())
        new_required = set(new_schema.get("required") or ())
        for name in sorted(old_props.keys() - new_props.keys()):
            field = f"{location}.{name}"
            if request:
                self.add(NON_BREAKING, "request_field_removed", *op, field,
                         f"request field {field} was removed")
            else:
                self.add(BREAKING, "response_property_removed", *op, field,
                         f"response property {field} was removed")
        for name in sorted(new_props.keys() - old_props.keys()):
            field = f"{location}.{name}"
            if not request:
                self.add(NON_BREAKING, "response_property_added", *op, field,
                         f"response property {field} was added")
            elif name in new_required:
                self.add(BREAKING, "required_request_field_added", *op, field,
                         f"new required request field {field}")
            else:
                self.add(NON_BREAKING, "optional_request_field_added", *op, field,
                         f"new optional request field {field}")
        for name in sorted(old_props.keys() & new_props.keys()):
            field = f"{location}.{name}"
            if request and name in new_required and name not in old_required:
                self.add(BREAKING, "request_field_became_required", *op, field,
                         f"request field {field} is now required")
            self.diff_schema(op, field, request=request, old=old_props[name],
                             new=new_props[name], seen=seen)

        if "items" in old_schema and "items" in new_schema:
            self.diff_schema(op, f"{location}[]", request=request, old=old_schema["items"],
                             new=new_schema["items"], seen=seen)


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


def _parameters(document: Mapping, item: Mapping,
                operation: Mapping) -> dict[tuple[str, str], bool]:
    """Map each effective parameter's ``(in, name)`` to whether it is required.

    Operation-level parameters override path-level ones; path parameters are
    always required.
    """
    result: dict[tuple[str, str], bool] = {}
    for declared in (item.get("parameters"), operation.get("parameters")):
        for entry in declared or ():
            parameter = _mapping(_resolve(document, entry))
            name, where = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(where, str):
                result[(where, name)] = where == "path" or parameter.get("required") is True
    return result


def _sort_key(change: ChangeRecord) -> tuple:
    method = -1 if change.method is None else _METHOD_ORDER[change.method]
    return (change.path, method, change.location, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare OpenAPI 3.x documents ``base`` and ``candidate``.

    Args:
        base: The current published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        A :class:`DiffReport` with every change sorted by path, method,
        location and kind; its ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, cannot be resolved or is
            circular.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.run()
    return DiffReport(tuple(sorted(differ.changes, key=_sort_key)))
