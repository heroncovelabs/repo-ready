"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base
and a candidate document and returns a :class:`DiffReport` holding one
:class:`ChangeRecord` per difference in this subset of the spec:

* paths and HTTP methods (removed is breaking, added is not);
* parameters, keyed by location (``in``) and name (a new required parameter
  or an optional one becoming required is breaking, a new optional one is
  not);
* request body schemas, per media type (a new required field, a field
  becoming required, a narrowed enum or a changed type is breaking; a new
  optional field or a widened enum is not);
* response status codes and their schemas, per media type (a removed status
  code, a removed property, a property becoming optional, a changed type or
  any enum change is breaking; a new status code or property is not).

Schemas are compared recursively through ``properties`` and array
``items``, and local ``$ref`` pointers (``#/components/...``) are resolved
against each document.  Records are sorted by path, method, location and
kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "DiffReport", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a path-level
    change.  ``location`` points inside the operation, for example
    ``requestBody[application/json].user.address.zip`` or
    ``parameters.query.limit``; it is ``""`` for path and method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare ``base`` with ``candidate`` and return the sorted changes."""
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    return DiffReport(tuple(sorted(differ.changes)))


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emit(
        self, path: str, method: str, location: str, kind: str, breaking: bool, message: str
    ) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def resolve(self, node: object, document: Mapping) -> Mapping:
        """Follow local ``$ref`` pointers; unresolvable or cyclic refs give ``{}``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/") or ref in seen:
                return {}
            seen.add(ref)
            node = document
            for part in ref[2:].split("/"):
                node = _mapping(node).get(part.replace("~1", "/").replace("~0", "~"))
        return _mapping(node)

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"))
        candidate_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.emit(path, "", "", "path_removed", True, f"path {path} was removed")
            elif path not in base_paths:
                self.emit(path, "", "", "path_added", False, f"path {path} was added")
            else:
                self.diff_path_item(
                    path,
                    self.resolve(base_paths[path], self.base),
                    self.resolve(candidate_paths[path], self.candidate),
                )

    def diff_path_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base, in_candidate = method in base_item, method in candidate_item
            name = f"{method.upper()} {path}"
            if in_base and not in_candidate:
                self.emit(path, method, "", "method_removed", True, f"{name} was removed")
            elif in_candidate and not in_base:
                self.emit(path, method, "", "method_added", False, f"{name} was added")
            elif in_base:
                base_op = self.resolve(base_item[method], self.base)
                candidate_op = self.resolve(candidate_item[method], self.candidate)
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(base_item, base_op, self.base),
                    self.parameters(candidate_item, candidate_op, self.candidate),
                )
                self.diff_request_body(path, method, base_op, candidate_op)
                self.diff_responses(path, method, base_op, candidate_op)

    def parameters(
        self, item: Mapping, operation: Mapping, document: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter = self.resolve(raw, document)
            if "name" in parameter and "in" in parameter:
                merged[(str(parameter["in"]), str(parameter["name"]))] = parameter
        return merged

    def diff_parameters(
        self,
        path: str,
        method: str,
        base_params: dict[tuple[str, str], Mapping],
        candidate_params: dict[tuple[str, str], Mapping],
    ) -> None:
        for key in sorted(base_params.keys() | candidate_params.keys()):
            location = f"parameters.{key[0]}.{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in candidate_params:
                self.emit(path, method, location, "parameter_removed", False, f"{label} was removed")
                continue
            now_required = _parameter_required(candidate_params[key])
            if key not in base_params:
                if now_required:
                    kind, breaking = "required_parameter_added", True
                else:
                    kind, breaking = "optional_parameter_added", False
                self.emit(path, method, location, kind, breaking, f"{label} was added")
                continue
            if now_required and not _parameter_required(base_params[key]):
                self.emit(
                    path, method, location, "parameter_became_required", True,
                    f"{label} became required",
                )
            self.diff_schema(
                path, method, location,
                base_params[key].get("schema"), candidate_params[key].get("schema"),
                _REQUEST, set(),
            )

    def diff_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_body = self.resolve(base_op.get("requestBody"), self.base)
        candidate_body = self.resolve(candidate_op.get("requestBody"), self.candidate)
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.emit(
                path, method, "requestBody", "request_body_became_required", True,
                "request body became required",
            )
        self.diff_content(path, method, "requestBody", base_body, candidate_body, _REQUEST)

    def diff_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base_responses = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
        candidate_responses = {
            str(k): v for k, v in _mapping(candidate_op.get("responses")).items()
        }
        for status in sorted(base_responses.keys() | candidate_responses.keys()):
            location = f"responses.{status}"
            if status not in candidate_responses:
                self.emit(
                    path, method, location, "response_removed", True,
                    f"response {status} was removed",
                )
            elif status not in base_responses:
                self.emit(
                    path, method, location, "response_added", False,
                    f"response {status} was added",
                )
            else:
                self.diff_content(
                    path, method, location,
                    self.resolve(base_responses[status], self.base),
                    self.resolve(candidate_responses[status], self.candidate),
                    _RESPONSE,
                )

    def diff_content(
        self,
        path: str,
        method: str,
        location: str,
        base_holder: Mapping,
        candidate_holder: Mapping,
        direction: str,
    ) -> None:
        base_content = _mapping(base_holder.get("content"))
        candidate_content = _mapping(candidate_holder.get("content"))
        for media_type in sorted(base_content):
            media_location = f"{location}[{media_type}]"
            if media_type not in candidate_content:
                self.emit(
                    path, method, media_location, f"{direction}_media_type_removed", True,
                    f"{direction} media type {media_type} was removed",
                )
                continue
            self.diff_schema(
                path, method, media_location,
                _mapping(base_content[media_type]).get("schema"),
                _mapping(candidate_content[media_type]).get("schema"),
                direction, set(),
            )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: object,
        candidate_schema: object,
        direction: str,
        visiting: set[tuple[int, int]],
    ) -> None:
        base_schema = self.resolve(base_schema, self.base)
        candidate_schema = self.resolve(candidate_schema, self.candidate)
        # Recursive schemas resolve to the same objects; stop when a pair repeats.
        pair = (id(base_schema), id(candidate_schema))
        if pair in visiting:
            return
        visiting = visiting | {pair}

        base_type, candidate_type = base_schema.get("type"), candidate_schema.get("type")
        if base_type is not None and candidate_type is not None and base_type != candidate_type:
            self.emit(
                path, method, location, "type_changed", True,
                f"type changed from {base_type!r} to {candidate_type!r}",
            )
            return
        self.diff_enum(path, method, location, base_schema, candidate_schema, direction)

        base_props = _mapping(base_schema.get("properties"))
        candidate_props = _mapping(candidate_schema.get("properties"))
        base_required = set(base_schema.get("required") or ())
        candidate_required = set(candidate_schema.get("required") or ())
        for name in sorted(base_props.keys() | candidate_props.keys()):
            field = f"{location}.{name}"
            if name not in candidate_props:
                self.emit(
                    path, method, field, "property_removed", direction == _RESPONSE,
                    f"{direction} property {name!r} was removed",
                )
            elif name not in base_props:
                if direction == _REQUEST and name in candidate_required:
                    kind, breaking = "required_property_added", True
                else:
                    kind, breaking = "optional_property_added", False
                self.emit(
                    path, method, field, kind, breaking,
                    f"{direction} property {name!r} was added",
                )
            else:
                if direction == _REQUEST and name in candidate_required - base_required:
                    self.emit(
                        path, method, field, "property_became_required", True,
                        f"request property {name!r} became required",
                    )
                if direction == _RESPONSE and name in base_required - candidate_required:
                    self.emit(
                        path, method, field, "property_became_optional", True,
                        f"response property {name!r} is no longer guaranteed",
                    )
                self.diff_schema(
                    path, method, field, base_props[name], candidate_props[name],
                    direction, visiting,
                )

        if "items" in base_schema and "items" in candidate_schema:
            self.diff_schema(
                path, method, f"{location}[]", base_schema["items"], candidate_schema["items"],
                direction, visiting,
            )

    def diff_enum(
        self,
        path: str,
        method: str,
        location: str,
        base_schema: Mapping,
        candidate_schema: Mapping,
        direction: str,
    ) -> None:
        base_enum, candidate_enum = base_schema.get("enum"), candidate_schema.get("enum")
        if not isinstance(base_enum, list) or not isinstance(candidate_enum, list):
            return
        removed = [value for value in base_enum if value not in candidate_enum]
        added = [value for value in candidate_enum if value not in base_enum]
        if removed:
            self.emit(
                path, method, location, "enum_narrowed", True,
                f"enum values removed: {removed!r}",
            )
        if added:
            # New values are safe to send, but clients may not handle them in responses.
            self.emit(
                path, method, location, "enum_widened", direction == _RESPONSE,
                f"enum values added: {added!r}",
            )


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True
