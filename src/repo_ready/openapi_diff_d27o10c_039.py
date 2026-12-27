"""Compare two OpenAPI 3.x documents and classify breaking API changes.

Pure standard library.  :func:`compare_openapi` walks the subset of an
OpenAPI document that clients depend on: ``paths``, HTTP methods, parameters
(by ``in`` and ``name``), request bodies, response status codes, and the
JSON schemas of those bodies, parameters and responses (``type``, ``enum``,
``properties``, ``required`` and ``items``, recursively).  Local ``$ref``
pointers are resolved.  Keywords outside that subset (``allOf``, ``oneOf``,
``additionalProperties`` and so on) are ignored.

Every difference becomes one :class:`ChangeRecord`.  The request side is the
input a client sends; the response side is the output a client reads.

Breaking changes:

* ``path_removed``, ``operation_removed``, ``response_removed``
* ``parameter_added_required``, ``parameter_became_required``
* ``request_body_added_required``, ``request_body_became_required``
* ``field_added_required``, ``field_became_required``
* ``response_property_removed``, ``response_property_became_optional``
* ``media_type_removed``
* ``type_changed``
* ``enum_narrowed`` (a value was removed), ``enum_added`` (an enum was
  added where there was none), on the request and the response side alike

Non-breaking changes:

* ``path_added``, ``operation_added``, ``response_added``
* ``parameter_added``, ``parameter_removed``, ``parameter_became_optional``
* ``request_body_added``, ``request_body_removed``, ``request_body_became_optional``
* ``field_added``, ``field_removed``, ``field_became_optional``
* ``response_property_added``, ``response_property_became_required``
* ``media_type_added``
* ``enum_widened`` (a value was added), ``enum_removed`` (the enum was dropped)

Changes are returned sorted by path, method, target, kind and detail, so
the result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "DiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``path`` is the API path.  ``method`` is the lower-case HTTP method, or
    ``None`` for path-level changes.  ``target`` names the element changed,
    such as ``parameter:query:limit``, ``requestBody[application/json].user.zip``
    or ``response:200``; it is empty for path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method or "", self.target, self.kind, self.detail)


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _mapping(value: object, label: str) -> Mapping:
    """Return ``value`` as a mapping; a missing value is an empty mapping."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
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


def _enum_key(value: object) -> str:
    # JSON text keeps 1 and True, and "1" and 1, apart.
    return json.dumps(value, sort_keys=True, default=str)


def _enum_values(schema: Mapping, label: str) -> list:
    values = schema["enum"]
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    return values


def _required_names(schema: Mapping, label: str) -> set[str]:
    return {name for name in _sequence(schema.get("required"), f"{label}: 'required'")
            if isinstance(name, str)}


class _Comparison:
    """Walks both documents and collects the change records."""

    def __init__(self, before: Mapping, after: Mapping) -> None:
        self.before = before
        self.after = after
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method: str | None = None

    def _add(self, kind: str, breaking: bool, target: str, detail: str) -> None:
        self.changes.append(
            ChangeRecord(kind, breaking, self.path, self.method, target, detail)
        )

    # Paths and operations -------------------------------------------------

    def compare(self) -> None:
        old_paths = _mapping(self.before.get("paths"), "before: 'paths'")
        new_paths = _mapping(self.after.get("paths"), "after: 'paths'")
        for label, paths in (("before", old_paths), ("after", new_paths)):
            for path, item in paths.items():
                _mapping(item, f"{label} {path}")
        for path in old_paths:
            if path not in new_paths:
                self.path, self.method = path, None
                self._add("path_removed", True, "", f"path {path} was removed")
        for path in new_paths:
            if path not in old_paths:
                self.path, self.method = path, None
                self._add("path_added", False, "", f"path {path} was added")
        for path in old_paths:
            if path in new_paths:
                self._compare_item(path, old_paths[path], new_paths[path])

    def _compare_item(self, path: str, old_item: object, new_item: object) -> None:
        old_item = _mapping(old_item, f"before {path}")
        new_item = _mapping(new_item, f"after {path}")
        self.path = path
        old_ops = {m: old_item[m] for m in HTTP_METHODS if m in old_item}
        new_ops = {m: new_item[m] for m in HTTP_METHODS if m in new_item}
        for method in HTTP_METHODS:
            self.path, self.method = path, method
            if method in old_ops and method not in new_ops:
                self._add("operation_removed", True, "",
                          f"operation {method.upper()} {path} was removed")
            elif method in new_ops and method not in old_ops:
                self._add("operation_added", False, "",
                          f"operation {method.upper()} {path} was added")
        for method in HTTP_METHODS:
            if method in old_ops and method in new_ops:
                self.path, self.method = path, method
                self._compare_operation(
                    _mapping(old_ops[method], f"before {path} {method}"),
                    _mapping(new_ops[method], f"after {path} {method}"),
                    old_item, new_item,
                )

    def _compare_operation(self, old_op: Mapping, new_op: Mapping,
                           old_item: Mapping, new_item: Mapping) -> None:
        self._compare_parameters(old_op, new_op, old_item, new_item)
        self._compare_request_body(old_op, new_op)
        self._compare_responses(old_op, new_op)

    # Parameters -----------------------------------------------------------

    def _parameters(self, document: Mapping, item: Mapping, op: Mapping,
                    label: str) -> dict[tuple[str, str], Mapping]:
        """Map ``(in, name)`` to the effective parameter; operation overrides path level."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item, op):
            for entry in _sequence(source.get("parameters"), f"{label}: 'parameters'"):
                parameter = _mapping(_resolve(document, entry, label), f"{label} parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                merged[(location, name)] = parameter
        return merged

    def _compare_parameters(self, old_op: Mapping, new_op: Mapping,
                            old_item: Mapping, new_item: Mapping) -> None:
        old_params = self._parameters(self.before, old_item, old_op, "before")
        new_params = self._parameters(self.after, new_item, new_op, "after")
        for key in old_params:
            if key not in new_params:
                self._add("parameter_removed", False, _param_target(key),
                          f"parameter {key[1]} ({key[0]}) was removed")
        for key, new in new_params.items():
            if key not in old_params:
                if _is_required(key, new):
                    self._add("parameter_added_required", True, _param_target(key),
                              f"required parameter {key[1]} ({key[0]}) was added")
                else:
                    self._add("parameter_added", False, _param_target(key),
                              f"optional parameter {key[1]} ({key[0]}) was added")
        for key, old in old_params.items():
            if key not in new_params:
                continue
            new = new_params[key]
            target = _param_target(key)
            was, now = _is_required(key, old), _is_required(key, new)
            if not was and now:
                self._add("parameter_became_required", True, target,
                          f"parameter {key[1]} ({key[0]}) became required")
            elif was and not now:
                self._add("parameter_became_optional", False, target,
                          f"parameter {key[1]} ({key[0]}) became optional")
            old_schema, new_schema = old.get("schema"), new.get("schema")
            if old_schema is not None and new_schema is not None:
                self._compare_schema(old_schema, new_schema, "request", target, set())

    # Request bodies -------------------------------------------------------

    def _compare_request_body(self, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _resolve(self.before, old_op.get("requestBody"), "before requestBody")
        new_body = _resolve(self.after, new_op.get("requestBody"), "after requestBody")
        target = "requestBody"
        if old_body is None and new_body is None:
            return
        if old_body is None:
            new_body = _mapping(new_body, "after requestBody")
            if new_body.get("required") is True:
                self._add("request_body_added_required", True, target, "required request body was added")
            else:
                self._add("request_body_added", False, target, "optional request body was added")
            return
        if new_body is None:
            self._add("request_body_removed", False, target, "request body was removed")
            return
        old_body = _mapping(old_body, "before requestBody")
        new_body = _mapping(new_body, "after requestBody")
        was, now = old_body.get("required") is True, new_body.get("required") is True
        if not was and now:
            self._add("request_body_became_required", True, target, "request body became required")
        elif was and not now:
            self._add("request_body_became_optional", False, target, "request body became optional")
        self._compare_content(old_body, new_body, "request", target)

    def _compare_content(self, old_node: Mapping, new_node: Mapping,
                         side: str, target: str) -> None:
        old_content = _mapping(old_node.get("content"), f"before {target}: 'content'")
        new_content = _mapping(new_node.get("content"), f"after {target}: 'content'")
        for media in old_content:
            if media not in new_content:
                self._add("media_type_removed", True, f"{target}[{media}]",
                          f"media type {media} was removed from {target}")
        for media in new_content:
            if media not in old_content:
                self._add("media_type_added", False, f"{target}[{media}]",
                          f"media type {media} was added to {target}")
        for media in old_content:
            if media in new_content:
                old_media = _mapping(old_content[media], f"before {target}[{media}]")
                new_media = _mapping(new_content[media], f"after {target}[{media}]")
                old_schema, new_schema = old_media.get("schema"), new_media.get("schema")
                if old_schema is not None and new_schema is not None:
                    self._compare_schema(old_schema, new_schema, side,
                                         f"{target}[{media}]", set())

    # Responses ------------------------------------------------------------

    def _responses(self, document: Mapping, op: Mapping, label: str) -> dict[str, Mapping]:
        responses = _mapping(op.get("responses"), f"{label}: 'responses'")
        return {
            str(code): _mapping(_resolve(document, response, label), f"{label} response")
            for code, response in responses.items()
        }

    def _compare_responses(self, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = self._responses(self.before, old_op, "before")
        new_responses = self._responses(self.after, new_op, "after")
        for code in old_responses:
            if code not in new_responses:
                self._add("response_removed", True, f"response:{code}",
                          f"response {code} was removed")
        for code in new_responses:
            if code not in old_responses:
                self._add("response_added", False, f"response:{code}",
                          f"response {code} was added")
        for code in old_responses:
            if code in new_responses:
                self._compare_content(old_responses[code], new_responses[code],
                                      "response", f"response:{code}")

    # Schemas --------------------------------------------------------------

    def _compare_schema(self, old: object, new: object, side: str,
                        target: str, stack: set[tuple[int, int]]) -> None:
        """Compare two schemas; ``side`` is ``request`` or ``response``."""
        old = _resolve(self.before, old, f"before {target}")
        new = _resolve(self.after, new, f"after {target}")
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in stack:  # recursive schema already being compared
            return
        stack.add(pair)
        try:
            self._compare_schema_body(old, new, side, target, stack)
        finally:
            stack.discard(pair)

    def _compare_schema_body(self, old: Mapping, new: Mapping, side: str,
                             target: str, stack: set[tuple[int, int]]) -> None:
        if "type" in old and "type" in new and old["type"] != new["type"]:
            self._add("type_changed", True, target, f"type {old['type']} -> {new['type']}")
        self._compare_enum(old, new, target)

        old_props = _mapping(old.get("properties"), f"before {target}: 'properties'")
        new_props = _mapping(new.get("properties"), f"after {target}: 'properties'")
        old_required = _required_names(old, f"before {target}")
        new_required = _required_names(new, f"after {target}")
        for name in old_props:
            field = f"{target}.{name}"
            if name not in new_props:
                if side == "request":
                    self._add("field_removed", False, field, f"field {name} was removed")
                else:
                    self._add("response_property_removed", True, field,
                              f"response property {name} was removed")
                continue
            self._compare_schema(old_props[name], new_props[name], side, field, stack)
            was, now = name in old_required, name in new_required
            if side == "request":
                if not was and now:
                    self._add("field_became_required", True, field, f"field {name} became required")
                elif was and not now:
                    self._add("field_became_optional", False, field, f"field {name} became optional")
            else:
                if was and not now:
                    self._add("response_property_became_optional", True, field,
                              f"response property {name} became optional")
                elif not was and now:
                    self._add("response_property_became_required", False, field,
                              f"response property {name} became required")
        for name in new_props:
            if name in old_props:
                continue
            field = f"{target}.{name}"
            if side == "request":
                if name in new_required:
                    self._add("field_added_required", True, field,
                              f"required field {name} was added")
                else:
                    self._add("field_added", False, field, f"optional field {name} was added")
            else:
                self._add("response_property_added", False, field,
                          f"response property {name} was added")

        old_items, new_items = old.get("items"), new.get("items")
        if old_items is not None and new_items is not None:
            self._compare_schema(old_items, new_items, side, f"{target}[]", stack)

    def _compare_enum(self, old: Mapping, new: Mapping, target: str) -> None:
        if "enum" not in old and "enum" not in new:
            return
        if "enum" not in old:
            self._add("enum_added", True, target,
                      f"enum {_describe(_enum_values(new, target))} was added")
            return
        if "enum" not in new:
            self._add("enum_removed", False, target, "enum was removed")
            return
        old_values = _enum_values(old, f"before {target}")
        new_values = _enum_values(new, f"after {target}")
        old_keys = {_enum_key(v) for v in old_values}
        new_keys = {_enum_key(v) for v in new_values}
        removed = [v for v in old_values if _enum_key(v) not in new_keys]
        added = [v for v in new_values if _enum_key(v) not in old_keys]
        if removed:
            self._add("enum_narrowed", True, target,
                      f"enum values {_describe(removed)} were removed")
        if added:
            self._add("enum_widened", False, target,
                      f"enum values {_describe(added)} were added")


def _param_target(key: tuple[str, str]) -> str:
    return f"parameter:{key[0]}:{key[1]}"


def _is_required(key: tuple[str, str], parameter: Mapping) -> bool:
    return key[0] == "path" or parameter.get("required") is True


def _describe(values: list) -> str:
    return json.dumps(values, sort_keys=True, default=str)


def compare_openapi(before: object, after: object) -> DiffReport:
    """Compare OpenAPI document ``before`` with ``after``.

    Args:
        before: The base document, as a mapping (for example from ``json.loads``).
        after: The candidate document, as a mapping.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted and whose
        ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a section of a document is malformed or a ``$ref``
            is not local, cannot be resolved, or is circular.
    """
    if not isinstance(before, Mapping):
        raise TypeError(f"before must be a mapping, got {type(before).__name__}")
    if not isinstance(after, Mapping):
        raise TypeError(f"after must be a mapping, got {type(after).__name__}")
    comparison = _Comparison(before, after)
    comparison.compare()
    ordered = sorted(comparison.changes, key=lambda change: change.sort_key)
    return DiffReport(changes=tuple(ordered))
