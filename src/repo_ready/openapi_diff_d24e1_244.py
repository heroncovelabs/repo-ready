"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compareOpenApi` walks the ``paths`` of an older
and a newer document side by side and returns an :class:`OpenApiDiffReport`
holding one :class:`OpenApiChange` per difference, sorted deterministically,
plus a ``has_breaking_changes`` gate verdict.

Covered areas:

* paths and HTTP methods;
* parameters, keyed by ``(in, name)``, including path-level parameters that
  operations inherit;
* request bodies and the schema fields of their media types;
* response status codes and the schema properties of their media types;
* enums of parameters and of schema fields.

Breaking kinds (see :data:`BREAKING_KINDS`): ``path_removed``,
``operation_removed``, ``parameter_required_added``, ``request_body_required_added``,
``request_field_required_added``, ``response_removed``, ``response_field_removed``
and ``enum_narrowed``.  The remaining kinds are non-breaking.

Schemas are compared recursively through ``properties`` and ``items``.  Local
``$ref`` pointers (``#/...``) are resolved, and a pair of schemas already
being compared is not descended into again, so recursive schemas terminate.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "CHANGE_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compareOpenApi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Every change kind, in the order changes of one operation are reported.
CHANGE_KINDS = (
    "path_removed",
    "path_added",
    "operation_removed",
    "operation_added",
    "parameter_removed",
    "parameter_added",
    "parameter_required_added",
    "parameter_made_optional",
    "request_body_removed",
    "request_body_added",
    "request_body_required_added",
    "response_removed",
    "response_added",
    "request_field_required_added",
    "request_field_added",
    "request_field_removed",
    "response_field_removed",
    "response_field_added",
    "enum_narrowed",
    "enum_widened",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

#: Kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "parameter_required_added",
        "request_body_required_added",
        "response_removed",
        "request_field_required_added",
        "response_field_removed",
        "enum_narrowed",
    }
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``subject`` names what changed inside the operation (for example
    ``query:limit``, ``requestBody.address.zip`` or ``response 404 [application/json].id``),
    ``None`` for changes to a whole path or operation.  ``breaking`` is
    ``kind in BREAKING_KINDS``.
    """

    kind: str
    path: str
    method: str | None
    subject: str | None
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted changes plus the gate verdict.

    ``has_breaking_changes`` is ``True`` when any change is breaking.
    """

    changes: tuple[OpenApiChange, ...]
    has_breaking_changes: bool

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


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.subject or "",
        _KIND_ORDER[change.kind],
        change.message,
    )


class _Differ:
    def __init__(self, old: Mapping, new: Mapping) -> None:
        self.old = old
        self.new = new
        self.changes: list[OpenApiChange] = []

    def add(
        self,
        kind: str,
        path: str,
        method: str | None,
        subject: str | None,
        message: str,
    ) -> None:
        self.changes.append(
            OpenApiChange(kind, path, method, subject, kind in BREAKING_KINDS, message)
        )

    def resolve(self, document: Mapping, node: object, label: str) -> object:
        """Follow local ``$ref`` pointers from ``node`` inside ``document``."""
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

    def compare(self) -> None:
        old_paths = _mapping(self.old.get("paths"), "before 'paths'")
        new_paths = _mapping(self.new.get("paths"), "after 'paths'")
        for label, document, paths in (("before", self.old, old_paths), ("after", self.new, new_paths)):
            for path, node in paths.items():
                self.validate_path(document, path, node, label)
        for path, old_item in old_paths.items():
            if path not in new_paths:
                self.add("path_removed", path, None, None, f"path {path} was removed")
                continue
            self.compare_path(path, old_item, new_paths[path])
        for path in new_paths:
            if path not in old_paths:
                self.add("path_added", path, None, None, f"path {path} was added")

    def validate_path(self, document: Mapping, path: str, node: object, label: str) -> None:
        """Check one path item, its operations, parameters and responses."""
        item = self.item(document, node, f"{label} {path}")
        for method, op_node in item.items():
            if method not in _METHOD_ORDER:
                continue
            route = f"{label} {method.upper()} {path}"
            op = self.operation(document, op_node, route)
            self.parameters(document, item.get("parameters"), op.get("parameters"), route)
            for response in _mapping(op.get("responses"), f"{route} responses").values():
                self.operation(document, response, route)

    def compare_path(self, path: str, old_item: object, new_item: object) -> None:
        old_item = self.item(self.old, old_item, f"before {path}")
        new_item = self.item(self.new, new_item, f"after {path}")
        old_ops = {m: op for m, op in old_item.items() if m in _METHOD_ORDER}
        new_ops = {m: op for m, op in new_item.items() if m in _METHOD_ORDER}
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_ops and method not in new_ops:
                self.add("operation_removed", path, method, None, f"operation {route} was removed")
            elif method in new_ops and method not in old_ops:
                self.add("operation_added", path, method, None, f"operation {route} was added")
            elif method in old_ops:
                old_op = self.operation(self.old, old_ops[method], f"before {route}")
                new_op = self.operation(self.new, new_ops[method], f"after {route}")
                self.compare_operation(
                    path,
                    method,
                    old_item.get("parameters"),
                    old_op,
                    new_item.get("parameters"),
                    new_op,
                )

    def item(self, document: Mapping, node: object, label: str) -> Mapping:
        resolved = self.resolve(document, node, label)
        if not isinstance(resolved, Mapping):
            raise ValueError(f"{label}: path item must be an object")
        return resolved

    def operation(self, document: Mapping, node: object, label: str) -> Mapping:
        resolved = self.resolve(document, node, label)
        if not isinstance(resolved, Mapping):
            raise ValueError(f"{label}: operation must be an object")
        return resolved

    def parameters(
        self, document: Mapping, shared: object, own: object, label: str
    ) -> dict[tuple[str, str], tuple[bool, object]]:
        """Map ``(in, name)`` to ``(required, schema)`` for one operation."""
        result: dict[tuple[str, str], tuple[bool, object]] = {}
        for declared in (shared, own):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in declared:
                parameter = self.resolve(document, entry, label)
                if not isinstance(parameter, Mapping):
                    raise ValueError(f"{label}: parameter must be an object")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (required, parameter.get("schema"))
        return result

    def compare_operation(
        self,
        path: str,
        method: str,
        old_shared: object,
        old_op: Mapping,
        new_shared: object,
        new_op: Mapping,
    ) -> None:
        route = f"{method.upper()} {path}"
        old_params = self.parameters(self.old, old_shared, old_op.get("parameters"), f"before {route}")
        new_params = self.parameters(self.new, new_shared, new_op.get("parameters"), f"after {route}")
        for key in sorted(old_params):
            subject = f"{key[0]}:{key[1]}"
            if key not in new_params:
                self.add("parameter_removed", path, method, subject, f"{route} parameter {subject} was removed")
                continue
            old_required, old_schema = old_params[key]
            new_required, new_schema = new_params[key]
            if not old_required and new_required:
                self.add(
                    "parameter_required_added", path, method, subject,
                    f"{route} parameter {subject} became required",
                )
            elif old_required and not new_required:
                self.add(
                    "parameter_made_optional", path, method, subject,
                    f"{route} parameter {subject} became optional",
                )
            self.compare_enum(
                path, method, subject,
                self.resolve(self.old, old_schema, f"before {route}"),
                self.resolve(self.new, new_schema, f"after {route}"),
            )
        for key in sorted(new_params):
            if key not in old_params:
                subject = f"{key[0]}:{key[1]}"
                if new_params[key][0]:
                    self.add(
                        "parameter_required_added", path, method, subject,
                        f"{route} required parameter {subject} was added",
                    )
                else:
                    self.add(
                        "parameter_added", path, method, subject,
                        f"{route} optional parameter {subject} was added",
                    )
        self.compare_request_body(path, method, old_op.get("requestBody"), new_op.get("requestBody"))
        self.compare_responses(path, method, old_op.get("responses"), new_op.get("responses"))

    def compare_request_body(
        self, path: str, method: str, old_node: object, new_node: object
    ) -> None:
        route = f"{method.upper()} {path}"
        old_body = self.resolve(self.old, old_node, f"before {route} requestBody")
        new_body = self.resolve(self.new, new_node, f"after {route} requestBody")
        if old_body is None and new_body is None:
            return
        if old_body is None:
            new_body = _mapping(new_body, f"after {route} requestBody")
            if new_body.get("required") is True:
                self.add("request_body_required_added", path, method, "requestBody",
                         f"{route} request body was added as required")
            else:
                self.add("request_body_added", path, method, "requestBody",
                         f"{route} request body was added")
            return
        if new_body is None:
            self.add("request_body_removed", path, method, "requestBody",
                     f"{route} request body was removed")
            return
        old_body = _mapping(old_body, f"before {route} requestBody")
        new_body = _mapping(new_body, f"after {route} requestBody")
        if old_body.get("required") is not True and new_body.get("required") is True:
            self.add("request_body_required_added", path, method, "requestBody",
                     f"{route} request body became required")
        self.compare_content(path, method, "request", "requestBody", old_body, new_body)

    def compare_responses(
        self, path: str, method: str, old_node: object, new_node: object
    ) -> None:
        route = f"{method.upper()} {path}"
        old_responses = _mapping(old_node, f"before {route} responses")
        new_responses = _mapping(new_node, f"after {route} responses")
        for code in old_responses:
            if code not in new_responses:
                self.add("response_removed", path, method, f"response {code}",
                         f"{route} response {code} was removed")
        for code in new_responses:
            if code not in old_responses:
                self.add("response_added", path, method, f"response {code}",
                         f"{route} response {code} was added")
            else:
                old_resp = self.operation(self.old, old_responses[code], f"before {route} {code}")
                new_resp = self.operation(self.new, new_responses[code], f"after {route} {code}")
                self.compare_content(path, method, "response", f"response {code}", old_resp, new_resp)

    def compare_content(
        self, path: str, method: str, side: str, subject: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(old.get("content"), f"before {subject} content")
        new_content = _mapping(new.get("content"), f"after {subject} content")
        for media in old_content:
            if media not in new_content:
                continue
            old_media = _mapping(old_content[media], f"before {subject} {media}")
            new_media = _mapping(new_content[media], f"after {subject} {media}")
            if "schema" not in old_media or "schema" not in new_media:
                continue
            self.compare_schema(
                path, method, side, f"{subject} [{media}]",
                old_media["schema"], new_media["schema"], frozenset(),
            )

    def compare_enum(
        self, path: str, method: str | None, subject: str, old: object, new: object
    ) -> None:
        old_enum = old.get("enum") if isinstance(old, Mapping) else None
        new_enum = new.get("enum") if isinstance(new, Mapping) else None
        if old_enum is None and new_enum is None:
            return
        for label, values in (("before", old_enum), ("after", new_enum)):
            if values is not None and not isinstance(values, list):
                raise ValueError(f"{label} {subject}: 'enum' must be an array")
        if new_enum is not None and old_enum is None:
            self.add("enum_narrowed", path, method, subject,
                     f"{subject} enum was introduced")
            return
        if old_enum is not None and new_enum is None:
            self.add("enum_widened", path, method, subject,
                     f"{subject} enum was dropped")
            return
        old_keys = {_canonical(v) for v in old_enum}
        new_keys = {_canonical(v) for v in new_enum}
        if old_keys - new_keys:
            self.add("enum_narrowed", path, method, subject,
                     f"{subject} enum lost values {sorted(old_keys - new_keys)}")
        if new_keys - old_keys:
            self.add("enum_widened", path, method, subject,
                     f"{subject} enum gained values {sorted(new_keys - old_keys)}")

    def compare_schema(
        self,
        path: str,
        method: str,
        side: str,
        subject: str,
        old_node: object,
        new_node: object,
        seen: frozenset,
    ) -> None:
        old = self.resolve(self.old, old_node, f"before {subject}")
        new = self.resolve(self.new, new_node, f"after {subject}")
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in seen:
            return
        seen = seen | {pair}
        self.compare_enum(path, method, subject, old, new)

        old_props = _mapping(old.get("properties"), f"before {subject} properties")
        new_props = _mapping(new.get("properties"), f"after {subject} properties")
        old_required = set(old.get("required") or []) if isinstance(old.get("required"), list) else set()
        new_required = set(new.get("required") or []) if isinstance(new.get("required"), list) else set()

        for name, old_prop in old_props.items():
            field = f"{subject}.{name}"
            if name not in new_props:
                if side == "response":
                    self.add("response_field_removed", path, method, field,
                             f"{field} was removed from the response")
                else:
                    self.add("request_field_removed", path, method, field,
                             f"{field} was removed from the request")
                continue
            if side == "request" and name in new_required and name not in old_required:
                self.add("request_field_required_added", path, method, field,
                         f"{field} became required")
            self.compare_schema(path, method, side, field, old_prop, new_props[name], seen)

        for name in new_props:
            if name in old_props:
                continue
            field = f"{subject}.{name}"
            if side == "response":
                self.add("response_field_added", path, method, field,
                         f"{field} was added to the response")
            elif name in new_required:
                self.add("request_field_required_added", path, method, field,
                         f"{field} was added as required")
            else:
                self.add("request_field_added", path, method, field,
                         f"optional {field} was added to the request")

        if "items" in old and "items" in new:
            self.compare_schema(path, method, side, f"{subject}[]",
                                old["items"], new["items"], seen)


def compareOpenApi(before: object, after: object) -> OpenApiDiffReport:
    """Compare OpenAPI document ``before`` with ``after``.

    Args:
        before: The previous document, as a mapping or JSON text.
        after: The new document, as a mapping or JSON text.

    Returns:
        An :class:`OpenApiDiffReport` whose ``changes`` are sorted by path,
        method, subject and kind, and whose ``has_breaking_changes`` is
        ``True`` when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a part of it is
            malformed, or a ``$ref`` is not local or cannot be resolved.
    """
    old_document = _load(before, "before")
    new_document = _load(after, "after")
    differ = _Differ(old_document, new_document)
    differ.compare()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiffReport(
        changes=changes,
        has_breaking_changes=any(change.breaking for change in changes),
    )
