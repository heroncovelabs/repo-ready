"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApiSpecs` walks the ``paths`` of a
base document and a candidate document and returns a :class:`SpecDiffReport`:
every change as a :class:`SpecChange` plus the gate verdict
``has_breaking_changes``.

Breaking kinds (see :data:`CHANGE_KINDS`):

``path_removed`` / ``operation_removed``
    A path or HTTP method the base declares and the candidate does not.
``parameter_required_added``
    A parameter the candidate requires that the base did not (new required
    parameter, or an optional one that became required).
``request_body_required_added``
    The request body became required.
``request_field_required_added``
    A request schema field the candidate requires that the base did not.
``response_removed``
    A response status code the base declares and the candidate does not.
``response_field_removed``
    A response schema property the base declares and the candidate does not.
``type_changed``
    A schema ``type`` changed between base and candidate.
``enum_narrowed``
    A schema ``enum`` lost values.

Non-breaking kinds: ``path_added``, ``operation_added``, ``parameter_added``,
``parameter_removed``, ``response_added``, ``request_field_added``,
``request_field_removed``, ``response_field_added`` and ``enum_widened``.

Schemas are compared recursively through ``properties`` and ``items``, with
local ``$ref`` pointers resolved in the document that owns them.  Recursive
schemas are compared once per pair of schema nodes.  ``allOf``, ``oneOf``
and ``anyOf`` are not expanded.  Parameter schemas are not compared, only
the parameter's presence and ``required`` flag.

Request bodies and responses use their ``application/json`` schema.

Output is sorted by path, method, kind, subject and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "SpecChange",
    "SpecDiffReport",
    "compareOpenApiSpecs",
]

#: Change kinds mapped to whether they are breaking.  Order is documentation order.
_BREAKING_BY_KIND: dict[str, bool] = {
    "path_removed": True,
    "operation_removed": True,
    "parameter_required_added": True,
    "request_body_required_added": True,
    "request_field_required_added": True,
    "response_removed": True,
    "response_field_removed": True,
    "type_changed": True,
    "enum_narrowed": True,
    "path_added": False,
    "operation_added": False,
    "parameter_added": False,
    "parameter_removed": False,
    "response_added": False,
    "request_field_added": False,
    "request_field_removed": False,
    "response_field_added": False,
    "enum_widened": False,
}

#: Every change kind the comparator can report.
CHANGE_KINDS = tuple(_BREAKING_BY_KIND)

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class SpecChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``subject`` names what changed: ``location:name`` for parameters, a status
    code for responses, a dotted schema path such as ``body.address.zip`` for
    schema fields, and ``None`` otherwise.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    subject: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SpecDiffReport:
    """All changes between two documents, with the breaking-change gate verdict."""

    changes: tuple[SpecChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _mapping(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(document: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` within ``document``."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


class _Differ:
    """Accumulates changes between a base and a candidate document."""

    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self._docs = {"before": base, "after": candidate}
        self._changes: list[SpecChange] = []

    def _add(
        self,
        kind: str,
        path: str,
        method: str | None,
        subject: str | None,
        message: str,
    ) -> None:
        self._changes.append(
            SpecChange(kind, _BREAKING_BY_KIND[kind], path, method, subject, message)
        )

    def _node(self, side: str, node: object) -> object:
        return _resolve(self._docs[side], node, side)

    def run(self) -> list[SpecChange]:
        base_paths = _mapping(self._docs["before"].get("paths"), "before 'paths'")
        cand_paths = _mapping(self._docs["after"].get("paths"), "after 'paths'")
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", path, None, None, f"path {path} was removed")
                continue
            if path not in base_paths:
                self._add("path_added", path, None, None, f"path {path} was added")
                continue
            self._compare_path(path, base_paths[path], cand_paths[path])
        return self._changes

    def _compare_path(self, path: str, base_item: object, cand_item: object) -> None:
        base_item = _mapping(self._node("before", base_item), f"before {path}")
        cand_item = _mapping(self._node("after", cand_item), f"after {path}")
        for method in HTTP_METHODS:
            base_op = base_item.get(method)
            cand_op = cand_item.get(method)
            route = f"{method.upper()} {path}"
            if base_op is None and cand_op is None:
                continue
            if cand_op is None:
                self._add("operation_removed", path, method, None, f"operation {route} was removed")
                continue
            if base_op is None:
                self._add("operation_added", path, method, None, f"operation {route} was added")
                continue
            self._compare_operation(
                path, method, base_item, cand_item,
                _mapping(base_op, f"before {route}"), _mapping(cand_op, f"after {route}"),
            )

    def _parameters(self, side: str, item: Mapping, operation: Mapping, label: str) -> dict:
        """Map each ``(location, name)`` to whether the parameter is required."""
        result: dict[tuple[str, str], bool] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if source is None:
                continue
            if not isinstance(source, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in source:
                parameter = self._node(side, entry)
                if not isinstance(parameter, Mapping):
                    raise ValueError(f"{label}: parameter must be an object")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        cand_item: Mapping,
        base_op: Mapping,
        cand_op: Mapping,
    ) -> None:
        route = f"{method.upper()} {path}"
        base_params = self._parameters("before", base_item, base_op, f"before {route}")
        cand_params = self._parameters("after", cand_item, cand_op, f"after {route}")
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            subject = f"{location}:{name}"
            if key not in cand_params:
                self._add("parameter_removed", path, method, subject,
                          f"operation {route} no longer has {location} parameter {name!r}")
            elif key not in base_params:
                if cand_params[key]:
                    self._add("parameter_required_added", path, method, subject,
                              f"operation {route} now requires {location} parameter {name!r}")
                else:
                    self._add("parameter_added", path, method, subject,
                              f"operation {route} added optional {location} parameter {name!r}")
            elif cand_params[key] and not base_params[key]:
                self._add("parameter_required_added", path, method, subject,
                          f"operation {route} now requires {location} parameter {name!r}")

        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    def _json_schema(self, side: str, owner: Mapping, label: str) -> object:
        """Return the ``application/json`` schema node of a body-like object, or ``None``."""
        content = _mapping(self._node(side, owner.get("content")), label)
        media = self._node(side, content.get("application/json"))
        if not isinstance(media, Mapping):
            return None
        return media.get("schema")

    def _compare_request_body(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        base_body = _mapping(self._node("before", base_op.get("requestBody")), f"before {route}")
        cand_body = _mapping(self._node("after", cand_op.get("requestBody")), f"after {route}")
        if cand_body.get("required") is True and base_body.get("required") is not True:
            if cand_body:
                self._add("request_body_required_added", path, method, "body",
                          f"operation {route} now requires a request body")
        base_schema = self._json_schema("before", base_body, f"before {route} requestBody")
        cand_schema = self._json_schema("after", cand_body, f"after {route} requestBody")
        if base_schema is not None and cand_schema is not None:
            self._compare_schemas(path, method, "request", base_schema, cand_schema, "body", frozenset())

    def _compare_responses(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        base_responses = {
            str(code): response
            for code, response in _mapping(base_op.get("responses"), f"before {route} responses").items()
        }
        cand_responses = {
            str(code): response
            for code, response in _mapping(cand_op.get("responses"), f"after {route} responses").items()
        }
        for code in sorted(set(base_responses) | set(cand_responses)):
            if code not in cand_responses:
                self._add("response_removed", path, method, code,
                          f"operation {route} no longer declares response {code}")
                continue
            if code not in base_responses:
                self._add("response_added", path, method, code,
                          f"operation {route} now declares response {code}")
                continue
            base_schema = self._json_schema(
                "before", _mapping(self._node("before", base_responses[code]), f"before {route}"),
                f"before {route} response {code}",
            )
            cand_schema = self._json_schema(
                "after", _mapping(self._node("after", cand_responses[code]), f"after {route}"),
                f"after {route} response {code}",
            )
            if base_schema is not None and cand_schema is not None:
                self._compare_schemas(
                    path, method, "response", base_schema, cand_schema, f"{code}.body", frozenset()
                )

    def _compare_schemas(
        self,
        path: str,
        method: str,
        role: str,
        base_node: object,
        cand_node: object,
        field: str,
        active: frozenset,
    ) -> None:
        """Compare two schema nodes.  ``role`` is ``request`` or ``response``."""
        base = self._node("before", base_node)
        cand = self._node("after", cand_node)
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        pair = (id(base), id(cand))
        if pair in active:
            return
        active = active | {pair}
        route = f"{method.upper()} {path}"

        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._add("type_changed", path, method, field,
                      f"operation {route} {field} type changed from {base_type} to {cand_type}")

        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if isinstance(base_enum, list) and isinstance(cand_enum, list):
            removed = [value for value in base_enum if value not in cand_enum]
            added = [value for value in cand_enum if value not in base_enum]
            if removed:
                self._add("enum_narrowed", path, method, field,
                          f"operation {route} {field} enum removed values {json.dumps(removed)}")
            if added:
                self._add("enum_widened", path, method, field,
                          f"operation {route} {field} enum added values {json.dumps(added)}")

        base_props = _mapping(self._node("before", base.get("properties")), f"before {route} {field}")
        cand_props = _mapping(self._node("after", cand.get("properties")), f"after {route} {field}")
        base_required = set(base.get("required") or [])
        cand_required = set(cand.get("required") or [])
        for name in sorted(set(base_props) | set(cand_props)):
            child = f"{field}.{name}"
            if name not in cand_props:
                if role == "response":
                    self._add("response_field_removed", path, method, child,
                              f"operation {route} no longer returns {child}")
                else:
                    self._add("request_field_removed", path, method, child,
                              f"operation {route} no longer accepts {child}")
                continue
            if name not in base_props:
                if role == "request":
                    if name in cand_required:
                        self._add("request_field_required_added", path, method, child,
                                  f"operation {route} now requires request field {child}")
                    else:
                        self._add("request_field_added", path, method, child,
                                  f"operation {route} accepts new optional field {child}")
                else:
                    self._add("response_field_added", path, method, child,
                              f"operation {route} now returns {child}")
                continue
            if role == "request" and name in cand_required and name not in base_required:
                self._add("request_field_required_added", path, method, child,
                          f"operation {route} now requires request field {child}")
            self._compare_schemas(
                path, method, role, base_props[name], cand_props[name], child, active
            )

        if isinstance(base.get("items"), Mapping) and isinstance(cand.get("items"), Mapping):
            self._compare_schemas(
                path, method, role, base["items"], cand["items"], f"{field}[]", active
            )


def compareOpenApiSpecs(before: object, after: object) -> SpecDiffReport:
    """Compare OpenAPI document ``before`` with ``after``.

    Args:
        before: The base document, as a mapping or JSON text.
        after: The candidate document, as a mapping or JSON text.

    Returns:
        A :class:`SpecDiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, a section is malformed,
            or a ``$ref`` is not local or cannot be resolved.
    """
    base_doc = _load(before, "before")
    cand_doc = _load(after, "after")
    changes = _Differ(base_doc, cand_doc).run()
    ordered = sorted(
        changes,
        key=lambda c: (c.path, c.method or "", c.kind, c.subject or "", c.message),
    )
    return SpecDiffReport(tuple(ordered))
