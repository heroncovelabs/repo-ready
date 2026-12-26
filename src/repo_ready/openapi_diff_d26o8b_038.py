"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of the
spec in a ``base`` and a ``candidate`` document (mappings, as returned by
:func:`json.loads`) and returns a :class:`DiffResult`:

* **paths and HTTP methods** - a removed operation is breaking
  (``endpoint_removed``), an added one is not (``endpoint_added``).
* **parameters** (path-level merged with operation-level, keyed by ``in`` and
  ``name``) - a new required parameter or an optional one that became
  required is breaking; a new optional parameter is not.  Parameter schemas
  are compared like request schemas.
* **request body schemas** (per media type present in both documents) - a
  new required field or a field that became required is breaking; a new
  optional field is not.
* **response status codes** - a removed status code is breaking, an added
  one is not.  Response schemas (per shared media type) report removed
  properties as breaking and added properties as non-breaking.

Schemas are compared recursively through ``properties`` and array ``items``,
so nested fields are reported with a dotted location such as
``requestBody.application/json.address.city`` (``[]`` marks array items).
Changing a schema ``type`` is breaking.  Enums are compared by direction:
removing values clients may send (request side) is breaking
``enum_narrowed``, while adding values clients may receive (response side) is
breaking ``enum_widened``; the opposite changes are non-breaking.

Local ``$ref`` pointers (``#/...``) are resolved; other references raise
:class:`ValueError`.  Changes are sorted by path, method, location and kind,
so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "Change",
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
class Change:
    """One difference between the base and candidate documents.

    ``location`` is empty for endpoint-level changes and otherwise names the
    parameter, request field, response status or response property involved.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class DiffResult:
    """All changes found, sorted, plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return DiffResult(changes=tuple(sorted(differ.changes)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> Mapping:
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported: {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref chain at {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolvable $ref {ref!r}")
            node = node[token]
    return _mapping(node)


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, path: str, method: str, location: str, kind: str, severity: str, message: str) -> None:
        self.changes.append(Change(path, method, location, kind, severity, message))

    def diff_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            old_item = _resolve(self.base, old_paths.get(path))
            new_item = _resolve(self.candidate, new_paths.get(path))
            for method in HTTP_METHODS:
                in_old, in_new = method in old_item, method in new_item
                endpoint = f"{method.upper()} {path}"
                if in_old and not in_new:
                    self.add(path, method, "", "endpoint_removed", BREAKING, f"{endpoint} was removed")
                elif in_new and not in_old:
                    self.add(path, method, "", "endpoint_added", NON_BREAKING, f"{endpoint} was added")
                elif in_old and in_new:
                    self.diff_operation(path, method, old_item, new_item)

    def diff_operation(self, path: str, method: str, old_item: Mapping, new_item: Mapping) -> None:
        old_op = _mapping(old_item[method])
        new_op = _mapping(new_item[method])
        self.diff_parameters(
            path,
            method,
            self.parameters(self.base, old_item, old_op),
            self.parameters(self.candidate, new_item, new_op),
        )
        self.diff_content(
            path,
            method,
            "requestBody",
            _resolve(self.base, old_op.get("requestBody")),
            _resolve(self.candidate, new_op.get("requestBody")),
            _REQUEST,
        )
        self.diff_responses(path, method, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    @staticmethod
    def parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (path_item.get("parameters"), operation.get("parameters")):
            for raw in source if isinstance(source, list) else ():
                parameter = _resolve(document, raw)
                merged[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return merged

    def diff_parameters(
        self,
        path: str,
        method: str,
        old: dict[tuple[str, str], Mapping],
        new: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(old.keys() | new.keys()):
            before, after = old.get(key), new.get(key)
            if after is None:
                continue  # Dropping a parameter does not break existing callers.
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if before is None:
                if _is_required(after):
                    self.add(path, method, location, "required_parameter_added", BREAKING, f"required {label} was added")
                else:
                    self.add(path, method, location, "optional_parameter_added", NON_BREAKING, f"optional {label} was added")
                continue
            if _is_required(after) and not _is_required(before):
                self.add(path, method, location, "parameter_became_required", BREAKING, f"{label} became required")
            self.diff_schema(path, method, location, before.get("schema"), after.get("schema"), _REQUEST, frozenset())

    def diff_responses(self, path: str, method: str, old: Mapping, new: Mapping) -> None:
        old_by_status = {str(status): response for status, response in old.items()}
        new_by_status = {str(status): response for status, response in new.items()}
        for status in sorted(old_by_status.keys() | new_by_status.keys()):
            location = f"responses.{status}"
            if status not in new_by_status:
                self.add(path, method, location, "response_status_removed", BREAKING, f"response {status} was removed")
            elif status not in old_by_status:
                self.add(path, method, location, "response_status_added", NON_BREAKING, f"response {status} was added")
            else:
                self.diff_content(
                    path,
                    method,
                    location,
                    _resolve(self.base, old_by_status[status]),
                    _resolve(self.candidate, new_by_status[status]),
                    _RESPONSE,
                )

    def diff_content(self, path: str, method: str, location: str, old: Mapping, new: Mapping, direction: str) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                path,
                method,
                f"{location}.{media_type}",
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                direction,
                frozenset(),
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_raw: object,
        new_raw: object,
        direction: str,
        seen: frozenset[tuple[int, int]],
    ) -> None:
        old = _resolve(self.base, old_raw)
        new = _resolve(self.candidate, new_raw)
        pair = (id(old), id(new))
        if pair in seen:
            return  # Recursive schema already compared on this branch.
        seen = seen | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(path, method, location, "type_changed", BREAKING, f"type changed from {old_type!r} to {new_type!r}")
        self.diff_enum(path, method, location, old.get("enum"), new.get("enum"), direction)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{location}.{name}"
            if name not in new_props:
                if direction == _RESPONSE:
                    self.add(path, method, field, "response_property_removed", BREAKING, f"response property {name!r} was removed")
                continue  # Clients may keep sending a dropped request field.
            if name not in old_props:
                if direction == _RESPONSE:
                    self.add(path, method, field, "response_property_added", NON_BREAKING, f"response property {name!r} was added")
                elif name in new_required:
                    self.add(path, method, field, "required_request_field_added", BREAKING, f"required request field {name!r} was added")
                else:
                    self.add(path, method, field, "optional_request_field_added", NON_BREAKING, f"optional request field {name!r} was added")
                continue
            if direction == _REQUEST and name in new_required and name not in old_required:
                self.add(path, method, field, "request_field_became_required", BREAKING, f"request field {name!r} became required")
            self.diff_schema(path, method, field, old_props[name], new_props[name], direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(path, method, f"{location}[]", old["items"], new["items"], direction, seen)

    def diff_enum(self, path: str, method: str, location: str, old: object, new: object, direction: str) -> None:
        if not isinstance(old, list) or not isinstance(new, list):
            return
        removed = sorted(repr(value) for value in old if value not in new)
        added = sorted(repr(value) for value in new if value not in old)
        if removed:
            severity = BREAKING if direction == _REQUEST else NON_BREAKING
            self.add(path, method, location, "enum_narrowed", severity, f"enum values removed: {', '.join(removed)}")
        if added:
            severity = BREAKING if direction == _RESPONSE else NON_BREAKING
            self.add(path, method, location, "enum_widened", severity, f"enum values added: {', '.join(added)}")
