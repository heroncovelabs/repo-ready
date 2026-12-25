"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi_specs` walks the ``paths`` of a
base and a candidate document and returns an :class:`OpenApiDiffReport` with
one :class:`ChangeRecord` per difference in:

- paths and HTTP methods (operations);
- parameters (``in`` and ``name``), including their ``required`` flag and
  ``schema``;
- request bodies, their media types and the schema of each media type;
- response status codes, their media types and the schema of each media type.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are resolved on both sides.

Direction matters.  Schemas under a request (request bodies and parameters)
are inputs the client sends; schemas under a response are outputs the client
reads.  The rules:

Breaking (``breaking=True``)
    ``path_removed``, ``operation_removed``, ``response_status_removed``,
    ``response_media_type_removed``, ``request_media_type_removed``,
    ``required_parameter_added``, ``parameter_required``,
    ``request_body_required``, ``request_field_added_required``,
    ``request_field_required``, ``response_field_removed``, ``type_changed``,
    ``enum_added`` (a constraint on a value that had none) and
    ``enum_narrowed`` (values removed from an enum).
Non-breaking (``breaking=False``)
    ``path_added``, ``operation_added``, ``response_status_added``,
    ``media_type_added``, ``parameter_added``, ``parameter_optional``,
    ``parameter_removed``, ``request_body_added``, ``request_body_removed``,
    ``request_body_optional``, ``request_field_added``,
    ``request_field_optional``, ``request_field_removed``,
    ``response_field_added``, ``enum_widened`` (values added to an enum) and
    ``enum_removed`` (the enum constraint dropped).

A request enum that gains a value is non-breaking; a response enum that loses
a value is breaking, as is any enum added where there was none.

Changes are sorted by path, then method in :data:`HTTP_METHODS` order, then
location, field, kind and message, so the report depends only on the
documents' contents.  :attr:`OpenApiDiffReport.has_breaking_changes` is the
gate verdict: true when any record is breaking.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi_specs",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is ``None`` for path-level records.  ``location`` is ``None``
    for path and operation records, otherwise ``parameter:<in>``,
    ``request_body`` or ``response:<status>``.  ``field`` is the parameter
    name or the dotted property path inside the schema (``""`` for the root
    schema and for records without one).
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    field: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted change records and the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...] = ()

    @property
    def has_breaking_changes(self) -> bool:
        """True when at least one record is breaking."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        """The breaking records, in report order."""
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(node: object, label: str) -> Mapping:
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` in ``document``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _join(prefix: str, name: str) -> str:
    return name if not prefix else f"{prefix}.{name}"


def _enum_text(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


class _Comparator:
    """Walks two documents and collects change records."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.records: list[ChangeRecord] = []
        self._active: set[tuple[int, int]] = set()

    def record(
        self,
        kind: str,
        breaking: bool,
        path: str,
        method: str | None,
        location: str | None,
        field_name: str,
        message: str,
    ) -> None:
        self.records.append(
            ChangeRecord(kind, breaking, path, method, location, field_name, message)
        )

    # Paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = self._paths(self.base, "base")
        candidate_paths = self._paths(self.candidate, "candidate")
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self.record("path_removed", True, path, None, None, "",
                            f"path {path} was removed")
            elif path not in base_paths:
                self.record("path_added", False, path, None, None, "",
                            f"path {path} was added")
            else:
                self._compare_item(path, base_paths[path], candidate_paths[path])

    def _paths(self, document: Mapping, label: str) -> Mapping:
        paths = document.get("paths")
        if paths is None:
            return {}
        paths = _mapping(paths, f"{label}: 'paths'")
        for path, item in paths.items():
            _mapping(item, f"{label}: path item {path!r}")
        return paths

    def _compare_item(self, path: str, base_item: Mapping, candidate_item: Mapping) -> None:
        base_shared = self._parameters(self.base, base_item.get("parameters"), path)
        candidate_shared = self._parameters(self.candidate, candidate_item.get("parameters"), path)
        for method in HTTP_METHODS:
            base_op = base_item.get(method)
            candidate_op = candidate_item.get(method)
            if base_op is None and candidate_op is None:
                continue
            if candidate_op is None:
                self.record("operation_removed", True, path, method, None, "",
                            f"operation {method.upper()} {path} was removed")
                continue
            if base_op is None:
                self.record("operation_added", False, path, method, None, "",
                            f"operation {method.upper()} {path} was added")
                continue
            base_op = _mapping(base_op, f"base {path} {method}")
            candidate_op = _mapping(candidate_op, f"candidate {path} {method}")
            base_params = self._effective_parameters(
                self.base, base_shared, base_op, f"base {path} {method}")
            candidate_params = self._effective_parameters(
                self.candidate, candidate_shared, candidate_op, f"candidate {path} {method}")
            self._compare_parameters(path, method, base_params, candidate_params)
            self._compare_request_body(path, method, base_op, candidate_op)
            self._compare_responses(path, method, base_op, candidate_op)

    def _parameters(self, document: Mapping, declared: object, label: str) -> dict:
        """Map ``(location, name)`` to the resolved parameter object."""
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"{label}: 'parameters' must be an array")
        result: dict[tuple[str, str], Mapping] = {}
        for entry in declared:
            parameter = _mapping(_resolve(document, entry, label), f"{label}: parameter")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
            result[(location, name)] = parameter
        return result

    def _effective_parameters(
        self, document: Mapping, shared: dict, operation: Mapping, label: str
    ) -> dict:
        own = self._parameters(document, operation.get("parameters"), label)
        return {**shared, **own}

    # Parameters -----------------------------------------------------------

    def _compare_parameters(self, path: str, method: str, base: dict, candidate: dict) -> None:
        for key in sorted(set(base) | set(candidate)):
            location_name, name = key
            location = f"parameter:{location_name}"
            if key not in candidate:
                self.record("parameter_removed", False, path, method, location, name,
                            f"{location_name} parameter {name!r} was removed")
                continue
            new_param = candidate[key]
            new_required = self._param_required(key, new_param)
            if key not in base:
                if new_required:
                    self.record("required_parameter_added", True, path, method, location, name,
                                f"operation {method.upper()} {path} now requires "
                                f"{location_name} parameter {name!r}")
                else:
                    self.record("parameter_added", False, path, method, location, name,
                                f"{location_name} parameter {name!r} was added")
                continue
            old_param = base[key]
            old_required = self._param_required(key, old_param)
            if new_required and not old_required:
                self.record("parameter_required", True, path, method, location, name,
                            f"{location_name} parameter {name!r} became required")
            elif old_required and not new_required:
                self.record("parameter_optional", False, path, method, location, name,
                            f"{location_name} parameter {name!r} became optional")
            if self._schema_present(old_param, new_param):
                self._compare_schema(
                    old_param["schema"], new_param["schema"],
                    "request", path, method, location, name,
                )

    @staticmethod
    def _param_required(key: tuple[str, str], parameter: Mapping) -> bool:
        return key[0] == "path" or parameter.get("required") is True

    @staticmethod
    def _schema_present(old_param: Mapping, new_param: Mapping) -> bool:
        return isinstance(old_param.get("schema"), Mapping) and isinstance(
            new_param.get("schema"), Mapping)

    # Request bodies and media types ---------------------------------------

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        location = "request_body"
        base_body = self._body(self.base, base_op, f"base {path} {method}")
        candidate_body = self._body(self.candidate, candidate_op, f"candidate {path} {method}")
        if base_body is None and candidate_body is None:
            return
        if base_body is None:
            if candidate_body.get("required") is True:
                self.record("request_body_required", True, path, method, location, "",
                            f"operation {method.upper()} {path} now requires a request body")
            else:
                self.record("request_body_added", False, path, method, location, "",
                            f"operation {method.upper()} {path} added a request body")
            return
        if candidate_body is None:
            self.record("request_body_removed", False, path, method, location, "",
                        f"operation {method.upper()} {path} removed its request body")
            return
        old_required = base_body.get("required") is True
        new_required = candidate_body.get("required") is True
        if new_required and not old_required:
            self.record("request_body_required", True, path, method, location, "",
                        f"operation {method.upper()} {path} now requires a request body")
        elif old_required and not new_required:
            self.record("request_body_optional", False, path, method, location, "",
                        f"operation {method.upper()} {path} made the request body optional")
        self._compare_content(
            path, method, location, self._content(base_body, "base"),
            self._content(candidate_body, "candidate"), "request",
        )

    def _body(self, document: Mapping, operation: Mapping, label: str) -> Mapping | None:
        body = operation.get("requestBody")
        if body is None:
            return None
        return _mapping(_resolve(document, body, label), f"{label}: requestBody")

    def _content(self, owner: Mapping, label: str) -> Mapping:
        content = owner.get("content")
        if content is None:
            return {}
        return _mapping(content, f"{label}: 'content'")

    def _compare_content(
        self, path: str, method: str, location: str,
        base: Mapping, candidate: Mapping, direction: str,
    ) -> None:
        for media_type in sorted(set(base) | set(candidate)):
            if media_type not in candidate:
                self.record(f"{direction}_media_type_removed", True, path, method, location, "",
                            f"{location} media type {media_type} was removed")
                continue
            if media_type not in base:
                self.record("media_type_added", False, path, method, location, "",
                            f"{location} media type {media_type} was added")
                continue
            old_media = _mapping(base[media_type], f"base {path} {method} {media_type}")
            new_media = _mapping(candidate[media_type], f"candidate {path} {method} {media_type}")
            if self._schema_present(old_media, new_media):
                self._compare_schema(
                    old_media["schema"], new_media["schema"], direction,
                    path, method, location, "",
                )

    # Responses ------------------------------------------------------------

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping, candidate_op: Mapping
    ) -> None:
        base = self._responses(self.base, base_op, f"base {path} {method}")
        candidate = self._responses(self.candidate, candidate_op, f"candidate {path} {method}")
        for status in sorted(set(base) | set(candidate)):
            location = f"response:{status}"
            if status not in candidate:
                self.record("response_status_removed", True, path, method, location, "",
                            f"operation {method.upper()} {path} no longer returns {status}")
                continue
            if status not in base:
                self.record("response_status_added", False, path, method, location, "",
                            f"operation {method.upper()} {path} now returns {status}")
                continue
            self._compare_content(
                path, method, location,
                self._content(base[status], f"base {path} {method} {status}"),
                self._content(candidate[status], f"candidate {path} {method} {status}"),
                "response",
            )

    def _responses(self, document: Mapping, operation: Mapping, label: str) -> dict:
        responses = operation.get("responses")
        if responses is None:
            return {}
        responses = _mapping(responses, f"{label}: 'responses'")
        result = {}
        for status, response in responses.items():
            result[str(status)] = _mapping(
                _resolve(document, response, f"{label} {status}"), f"{label} {status}")
        return result

    # Schemas --------------------------------------------------------------

    def _compare_schema(
        self, old: object, new: object, direction: str,
        path: str, method: str, location: str, field_name: str,
    ) -> None:
        old = _mapping(_resolve(self.base, old, f"base {path} {method}"), "base schema")
        new = _mapping(_resolve(self.candidate, new, f"candidate {path} {method}"),
                       "candidate schema")
        key = (id(old), id(new))
        if key in self._active:  # recursive schema already being compared
            return
        self._active.add(key)
        try:
            self._compare_schema_body(old, new, direction, path, method, location, field_name)
        finally:
            self._active.discard(key)

    def _compare_schema_body(
        self, old: Mapping, new: Mapping, direction: str,
        path: str, method: str, location: str, field_name: str,
    ) -> None:
        where = f"{location} {field_name}".rstrip() if field_name else location
        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.record("type_changed", True, path, method, location, field_name,
                        f"{where} type changed from {old_type} to {new_type}")
            return

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is not None:
            self.record("enum_added", True, path, method, location, field_name,
                        f"{where} now restricted to enum [{_enum_text(new_enum)}]")
        elif old_enum is not None and new_enum is None:
            self.record("enum_removed", False, path, method, location, field_name,
                        f"{where} no longer restricted to an enum")
        elif old_enum is not None and new_enum is not None:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self.record("enum_narrowed", True, path, method, location, field_name,
                            f"{where} enum lost values [{_enum_text(removed)}]")
            if added:
                self.record("enum_widened", False, path, method, location, field_name,
                            f"{where} enum gained values [{_enum_text(added)}]")

        old_props = _mapping(old.get("properties") or {}, "base schema 'properties'")
        new_props = _mapping(new.get("properties") or {}, "candidate schema 'properties'")
        old_required = set(old.get("required") or [])
        new_required = set(new.get("required") or [])
        for name in sorted(set(old_props) | set(new_props)):
            child = _join(field_name, name)
            if name not in new_props:
                if direction == "response":
                    self.record("response_field_removed", True, path, method, location, child,
                                f"{location} property {child} was removed")
                else:
                    self.record("request_field_removed", False, path, method, location, child,
                                f"{location} field {child} was removed")
            elif name not in old_props:
                if direction == "response":
                    self.record("response_field_added", False, path, method, location, child,
                                f"{location} property {child} was added")
                elif name in new_required:
                    self.record("request_field_added_required", True, path, method, location,
                                child, f"{location} field {child} was added as required")
                else:
                    self.record("request_field_added", False, path, method, location, child,
                                f"{location} optional field {child} was added")
            else:
                if direction == "request":
                    if name in new_required and name not in old_required:
                        self.record("request_field_required", True, path, method, location,
                                    child, f"{location} field {child} became required")
                    elif name in old_required and name not in new_required:
                        self.record("request_field_optional", False, path, method, location,
                                    child, f"{location} field {child} became optional")
                self._compare_schema(
                    old_props[name], new_props[name], direction,
                    path, method, location, child,
                )

        if old.get("items") is not None and new.get("items") is not None:
            self._compare_schema(
                old["items"], new["items"], direction, path, method, location,
                _join(field_name, "items"),
            )


def _sort_key(change: ChangeRecord) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location or "",
        change.field,
        change.kind,
        change.message,
    )


def compare_openapi_specs(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, a mapping as returned by :func:`json.loads`.
        candidate: The new document, a mapping of the same kind.

    Returns:
        An :class:`OpenApiDiffReport` with every difference, sorted
        deterministically.  ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section of a document is malformed or a ``$ref``
            is not local or cannot be resolved.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a JSON object, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a JSON object, got {type(candidate).__name__}")
    comparator = _Comparator(base, candidate)
    comparator.compare_paths()
    return OpenApiDiffReport(tuple(sorted(comparator.records, key=_sort_key)))
