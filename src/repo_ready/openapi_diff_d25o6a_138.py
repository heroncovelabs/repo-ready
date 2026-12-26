"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents as mappings (as returned by :func:`json.loads`) and compares, per
path and HTTP method:

- paths and operations (endpoints);
- parameters, keyed by ``(in, name)``, with path-level ``parameters``
  overridden by the operation's own;
- the request body and its media types;
- response status codes and their media types;
- schemas, recursively through ``properties`` and ``items``.

Local ``$ref`` pointers (``#/components/...``) are resolved on both sides.
Recursive schemas are compared once per pair of schema nodes.  Composition
keywords (``allOf``, ``oneOf``, ``anyOf``) are not expanded.

Every difference is one :class:`ChangeRecord` with a ``kind`` and a
``breaking`` flag.  Breaking kinds:

- ``path_removed``, ``operation_removed``, ``response_status_removed``
- ``parameter_removed``, ``required_parameter_added``,
  ``parameter_became_required``
- ``request_body_added`` (only when the new body is required),
  ``request_body_became_required``, ``media_type_removed``
- ``field_removed`` / ``property_removed`` (request / response schema),
  ``required_field_added``, ``field_became_required``,
  ``property_became_optional``
- ``type_changed``
- ``enum_added`` (an enum on a value that had none), ``enum_narrowed``
  (a value removed from an enum); enums are narrowing on requests and
  responses alike

Non-breaking kinds:

- ``path_added``, ``operation_added``, ``response_status_added``
- ``parameter_added`` (optional), ``parameter_became_optional``
- ``request_body_removed``, ``request_body_became_optional``,
  ``request_body_added`` (optional body)
- ``media_type_added``
- ``field_added`` (optional request field), ``field_became_optional``,
  ``property_added`` (response property, required or not),
  ``property_became_required`` (response property)
- ``enum_value_added``, ``enum_removed``

Changes are sorted by path, method, location, subject, kind and message, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["ChangeRecord", "HTTP_METHODS", "OpenApiDiff", "compare_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the part of the operation the change is in, such as
    ``parameter:query``, ``request_body``, ``response:200``.  ``subject`` is
    the parameter name, status code, media type or dotted schema field path
    (``address.zip``, ``items[].id``); it is empty when there is none.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _as_mapping(value: object, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object, got {type(value).__name__}")
    return value


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: list[str] = []
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.append(ref)
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], tuple[Mapping, bool]]:
    """Map ``(in, name)`` to ``(parameter, required)``; path parameters are always required."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], tuple[Mapping, bool]] = {}
    for entry in declared:
        parameter = _as_mapping(_resolve(root, entry, label), f"{label}: parameter")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        required = location == "path" or parameter.get("required") is True
        result[(location, name)] = (parameter, required)
    return result


def _format_values(values: list) -> str:
    return ", ".join(sorted(json.dumps(value, sort_keys=True) for value in values))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._roots = {"base": base, "candidate": candidate}
        self.changes: list[ChangeRecord] = []
        self._path = ""
        self._method: str | None = None

    # -- recording -------------------------------------------------------
    def _emit(self, kind: str, breaking: bool, location: str, subject: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(kind, breaking, self._path, self._method, location, subject, message)
        )

    # -- document walk ---------------------------------------------------
    def run(self) -> list[ChangeRecord]:
        base_paths = self._paths("base")
        cand_paths = self._paths("candidate")
        for path in sorted(set(base_paths) | set(cand_paths)):
            self._path, self._method = path, None
            if path not in cand_paths:
                self._emit("path_removed", True, "path", "", f"path {path} was removed")
                continue
            if path not in base_paths:
                self._emit("path_added", False, "path", "", f"path {path} was added")
                continue
            base_item = base_paths[path]
            cand_item = cand_paths[path]
            base_methods = {m for m in HTTP_METHODS if base_item.get(m) is not None}
            cand_methods = {m for m in HTTP_METHODS if cand_item.get(m) is not None}
            for method in sorted(base_methods | cand_methods):
                self._path, self._method = path, method
                route = f"{method.upper()} {path}"
                if method not in cand_methods:
                    self._emit("operation_removed", True, "operation", "", f"operation {route} was removed")
                elif method not in base_methods:
                    self._emit("operation_added", False, "operation", "", f"operation {route} was added")
                else:
                    self._diff_operation(
                        _as_mapping(base_item[method], f"base {route}"),
                        _as_mapping(cand_item[method], f"candidate {route}"),
                        base_item,
                        cand_item,
                    )
        return self.changes

    def _paths(self, side: str) -> Mapping:
        document = self._roots[side]
        paths = document.get("paths")
        if paths is None:
            return {}
        paths = _as_mapping(paths, f"{side}: 'paths'")
        for path, item in paths.items():
            _as_mapping(item, f"{side}: path item {path!r}")
        return paths

    def _diff_operation(self, base_op: Mapping, cand_op: Mapping, base_item: Mapping, cand_item: Mapping) -> None:
        self._diff_parameters(base_op, cand_op, base_item, cand_item)
        self._diff_request_body(base_op, cand_op)
        self._diff_responses(base_op, cand_op)

    def _diff_parameters(self, base_op: Mapping, cand_op: Mapping, base_item: Mapping, cand_item: Mapping) -> None:
        route = f"{self._method} {self._path}"
        base_params = {
            **_parameters(self._roots["base"], base_item.get("parameters"), f"base {route}"),
            **_parameters(self._roots["base"], base_op.get("parameters"), f"base {route}"),
        }
        cand_params = {
            **_parameters(self._roots["candidate"], cand_item.get("parameters"), f"candidate {route}"),
            **_parameters(self._roots["candidate"], cand_op.get("parameters"), f"candidate {route}"),
        }
        for key in sorted(set(base_params) | set(cand_params)):
            location_in, name = key
            location = f"parameter:{location_in}"
            if key not in cand_params:
                self._emit("parameter_removed", True, location, name, f"parameter {name} ({location_in}) was removed")
                continue
            if key not in base_params:
                _, required = cand_params[key]
                if required:
                    self._emit(
                        "required_parameter_added", True, location, name,
                        f"required parameter {name} ({location_in}) was added",
                    )
                else:
                    self._emit("parameter_added", False, location, name, f"parameter {name} ({location_in}) was added")
                continue
            (base_param, was), (cand_param, is_) = base_params[key], cand_params[key]
            if not was and is_:
                self._emit(
                    "parameter_became_required", True, location, name,
                    f"parameter {name} ({location_in}) became required",
                )
            elif was and not is_:
                self._emit(
                    "parameter_became_optional", False, location, name,
                    f"parameter {name} ({location_in}) became optional",
                )
            if "schema" in base_param and "schema" in cand_param:
                self._diff_schema(
                    base_param["schema"], cand_param["schema"], _REQUEST, location, name, frozenset(),
                )

    def _diff_request_body(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_body = self._body("base", base_op)
        cand_body = self._body("candidate", cand_op)
        if base_body is None and cand_body is None:
            return
        location = "request_body"
        if base_body is None:
            required = cand_body.get("required") is True
            self._emit(
                "request_body_added", required, location, "",
                "required request body was added" if required else "optional request body was added",
            )
            return
        if cand_body is None:
            self._emit("request_body_removed", False, location, "", "request body was removed")
            return
        if base_body.get("required") is not True and cand_body.get("required") is True:
            self._emit("request_body_became_required", True, location, "", "request body became required")
        elif base_body.get("required") is True and cand_body.get("required") is not True:
            self._emit("request_body_became_optional", False, location, "", "request body became optional")
        self._diff_content(base_body, cand_body, _REQUEST, location)

    def _body(self, side: str, operation: Mapping) -> Mapping | None:
        if operation.get("requestBody") is None:
            return None
        return _as_mapping(
            _resolve(self._roots[side], operation["requestBody"], f"{side} requestBody"),
            f"{side} requestBody",
        )

    def _diff_responses(self, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = self._responses("base", base_op)
        cand_responses = self._responses("candidate", cand_op)
        for status in sorted(set(base_responses) | set(cand_responses)):
            location = f"response:{status}"
            if status not in cand_responses:
                self._emit("response_status_removed", True, location, status, f"response {status} was removed")
            elif status not in base_responses:
                self._emit("response_status_added", False, location, status, f"response {status} was added")
            else:
                self._diff_content(base_responses[status], cand_responses[status], _RESPONSE, location)

    def _responses(self, side: str, operation: Mapping) -> dict[str, Mapping]:
        declared = operation.get("responses")
        if declared is None:
            return {}
        declared = _as_mapping(declared, f"{side}: 'responses'")
        return {
            str(status): _as_mapping(
                _resolve(self._roots[side], response, f"{side} response {status}"),
                f"{side} response {status}",
            )
            for status, response in declared.items()
        }

    def _diff_content(self, base: Mapping, cand: Mapping, side: str, location: str) -> None:
        """Compare the ``content`` media types of a request body or response."""
        base_content = _as_mapping(base.get("content") or {}, f"base {location}: 'content'")
        cand_content = _as_mapping(cand.get("content") or {}, f"candidate {location}: 'content'")
        for media in sorted(set(base_content) | set(cand_content)):
            if media not in cand_content:
                self._emit(
                    "media_type_removed", True, location, media,
                    f"{media} was removed from {location}",
                )
            elif media not in base_content:
                self._emit(
                    "media_type_added", False, location, media,
                    f"{media} was added to {location}",
                )
            else:
                base_media = _as_mapping(base_content[media], f"base {location} {media}")
                cand_media = _as_mapping(cand_content[media], f"candidate {location} {media}")
                if "schema" in base_media and "schema" in cand_media:
                    self._diff_schema(base_media["schema"], cand_media["schema"], side, location, "", frozenset())

    # -- schemas ---------------------------------------------------------
    def _diff_schema(
        self,
        base_node: object,
        cand_node: object,
        side: str,
        location: str,
        subject: str,
        guard: frozenset,
    ) -> None:
        base = _as_mapping(_resolve(self._roots["base"], base_node, "base schema"), "base schema")
        cand = _as_mapping(_resolve(self._roots["candidate"], cand_node, "candidate schema"), "candidate schema")
        key = (id(base), id(cand))
        if key in guard:
            return
        guard = guard | {key}

        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._emit(
                "type_changed", True, location, subject,
                f"{self._label(subject)} changed type from {base_type} to {cand_type}",
            )

        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if base_enum is None and cand_enum is not None:
            self._emit(
                "enum_added", True, location, subject,
                f"{self._label(subject)} gained an enum: {_format_values(cand_enum)}",
            )
        elif base_enum is not None and cand_enum is None:
            self._emit("enum_removed", False, location, subject, f"{self._label(subject)} lost its enum")
        elif base_enum is not None and cand_enum is not None:
            removed = [value for value in base_enum if value not in cand_enum]
            added = [value for value in cand_enum if value not in base_enum]
            if removed:
                self._emit(
                    "enum_narrowed", True, location, subject,
                    f"{self._label(subject)} enum lost values: {_format_values(removed)}",
                )
            if added:
                self._emit(
                    "enum_value_added", False, location, subject,
                    f"{self._label(subject)} enum gained values: {_format_values(added)}",
                )

        if "items" in base and "items" in cand:
            self._diff_schema(base["items"], cand["items"], side, location, f"{subject}[]", guard)

        base_props = _as_mapping(base.get("properties") or {}, f"base schema {subject!r}: 'properties'")
        cand_props = _as_mapping(cand.get("properties") or {}, f"candidate schema {subject!r}: 'properties'")
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        noun = "field" if side == _REQUEST else "property"

        for name in sorted(base_props):
            field = f"{subject}.{name}" if subject else name
            if name not in cand_props:
                self._emit(
                    f"{noun}_removed", True, location, field,
                    f"{noun} {field} was removed",
                )
                continue
            was, is_ = name in base_required, name in cand_required
            if side == _REQUEST:
                if not was and is_:
                    self._emit("field_became_required", True, location, field, f"field {field} became required")
                elif was and not is_:
                    self._emit("field_became_optional", False, location, field, f"field {field} became optional")
            else:
                if was and not is_:
                    self._emit(
                        "property_became_optional", True, location, field,
                        f"property {field} became optional",
                    )
                elif not was and is_:
                    self._emit(
                        "property_became_required", False, location, field,
                        f"property {field} became required",
                    )
            self._diff_schema(base_props[name], cand_props[name], side, location, field, guard)

        for name in sorted(cand_props):
            if name in base_props:
                continue
            field = f"{subject}.{name}" if subject else name
            if side == _REQUEST and name in cand_required:
                self._emit(
                    "required_field_added", True, location, field,
                    f"required field {field} was added",
                )
            else:
                self._emit(f"{noun}_added", False, location, field, f"{noun} {field} was added")

    @staticmethod
    def _label(subject: str) -> str:
        return f"schema {subject}" if subject else "schema"


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str, str]:
    return (change.path, change.method or "", change.location, change.subject, change.kind, change.message)


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping.
        candidate: The new document, as a mapping.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When the ``paths``, a path item, an operation, a parameter,
            a response or a ``$ref`` is malformed or cannot be resolved.
    """
    if not isinstance(base, Mapping):
        raise TypeError(f"base must be a mapping, got {type(base).__name__}")
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    changes = sorted(_Differ(base, candidate).run(), key=_sort_key)
    return OpenApiDiff(changes=tuple(changes))
