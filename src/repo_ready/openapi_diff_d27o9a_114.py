"""Compare two OpenAPI 3.x documents and classify API changes as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
``base`` and a ``candidate`` document and returns an
:class:`OpenApiComparison` holding one :class:`OpenApiChange` per difference
it understands:

* paths and HTTP methods (operations) that are added or removed;
* parameters (matched by ``(in, name)``): added, removed, newly required or
  made optional, and their schemas;
* request bodies and their media types: added, removed, newly required or
  made optional, and their schemas;
* request schema fields: added, removed, newly required or made optional,
  and their types and enums;
* response status codes and their media types, and response schema
  properties: added or removed, and their types and enums.

Nested object properties and array ``items`` are compared recursively.

Breaking versus non-breaking follows the client's point of view:

* Removing an endpoint, method, response status, response media type or
  response property is breaking.
* Requiring a request field or parameter that was optional or absent is
  breaking, and so is adding a required request body.
* A changed type is breaking on either side.
* An enum that narrows the accepted or returned values is breaking on
  either side.  An enum that widens them is not, and neither is a value
  set that was removed altogether.  A schema without ``enum`` accepts any
  value of its type.
* Additions that clients may ignore are non-breaking: new paths, methods,
  parameters, optional request fields, response statuses and response
  properties.  Removing a request field or parameter is non-breaking, and so
  is making a required request field optional.

Each document is a mapping, as returned by :func:`json.loads`, or the JSON
text itself.  Only local ``$ref`` pointers are resolved.  ``allOf``,
``oneOf`` and ``anyOf`` are not expanded, so only the schema objects written
directly in the document are compared.

:func:`compare_openapi` returns the changes sorted by path, method (in
:data:`HTTP_METHODS` order, with path-level changes first), subject, kind and
message, so the output depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiComparison",
    "compare_openapi",
]

#: Every change kind and whether it breaks existing clients.
BREAKING_KINDS: dict[str, bool] = {
    "path_added": False,
    "path_removed": True,
    "operation_added": False,
    "operation_removed": True,
    "parameter_added": False,
    "parameter_removed": False,
    "parameter_required_added": True,
    "parameter_made_optional": False,
    "request_body_added": False,
    "request_body_removed": False,
    "request_body_required_added": True,
    "request_body_made_optional": False,
    "request_media_type_added": False,
    "request_media_type_removed": True,
    "request_type_changed": True,
    "request_enum_narrowed": True,
    "request_enum_widened": False,
    "request_field_added": False,
    "request_field_removed": False,
    "request_field_required_added": True,
    "request_field_made_optional": False,
    "response_status_added": False,
    "response_status_removed": True,
    "response_media_type_added": False,
    "response_media_type_removed": True,
    "response_type_changed": True,
    "response_enum_narrowed": True,
    "response_enum_widened": False,
    "response_property_added": False,
    "response_property_removed": True,
}

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between two OpenAPI documents.

    ``kind`` is a key of :data:`BREAKING_KINDS` and ``breaking`` is that
    key's value.  ``method`` is the lower-case HTTP method, or ``None`` for
    path-level changes.  ``subject`` names what changed, such as
    ``"parameter query:limit"``, ``"request body.user.id"`` or
    ``"response 200 application/json.items[].name"``; it is empty for
    path and operation changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiComparison:
    """The sorted changes between two documents and the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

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
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return node


def _mapping(document: Mapping, node: object, label: str) -> Mapping:
    """Resolve ``node`` and require it to be an object; ``None`` becomes ``{}``."""
    resolved = _resolve(document, node, label)
    if resolved is None:
        return {}
    if not isinstance(resolved, Mapping):
        raise ValueError(f"{label} must be an object, got {resolved!r}")
    return resolved


def _names(node: object, label: str) -> list[str]:
    if node is None:
        return []
    if not isinstance(node, list) or not all(isinstance(item, str) for item in node):
        raise ValueError(f"{label} must be an array of strings")
    return node


def _enum(schema: Mapping, label: str) -> frozenset[str] | None:
    """Canonical values of ``enum``, or ``None`` when the schema has no enum."""
    values = schema.get("enum")
    if values is None:
        return None
    if not isinstance(values, list):
        raise ValueError(f"{label}: 'enum' must be an array")
    return frozenset(json.dumps(value, sort_keys=True) for value in values)


def _sort_key(change: OpenApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.subject,
        change.kind,
        change.message,
    )


class _Comparer:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[OpenApiChange] = []

    def add(self, kind: str, path: str, method: str | None, subject: str, message: str) -> None:
        self.changes.append(OpenApiChange(kind, BREAKING_KINDS[kind], path, method, subject, message))

    def compare_documents(self) -> None:
        base_paths = self._paths_of(self.base, "base")
        cand_paths = self._paths_of(self.candidate, "candidate")
        for path in base_paths:
            if path not in cand_paths:
                self.add("path_removed", path, None, "", f"path {path} was removed")
        for path in cand_paths:
            if path not in base_paths:
                self.add("path_added", path, None, "", f"path {path} was added")
        for path in base_paths:
            if path in cand_paths:
                self.compare_path(path, base_paths[path], cand_paths[path])

    def _paths_of(self, document: Mapping, label: str) -> Mapping:
        paths = document.get("paths")
        if paths is None:
            return {}
        if not isinstance(paths, Mapping):
            raise ValueError(f"{label}: 'paths' must be an object")
        return paths

    def compare_path(self, path: str, base_node: object, cand_node: object) -> None:
        base_item = _mapping(self.base, base_node, f"base {path}")
        cand_item = _mapping(self.candidate, cand_node, f"candidate {path}")
        for method in HTTP_METHODS:
            base_op = base_item.get(method)
            cand_op = cand_item.get(method)
            if base_op is None and cand_op is None:
                continue
            route = f"{method.upper()} {path}"
            if cand_op is None:
                self.add("operation_removed", path, method, "", f"operation {route} was removed")
            elif base_op is None:
                self.add("operation_added", path, method, "", f"operation {route} was added")
            else:
                self.compare_operation(path, method, base_item, base_op, cand_item, cand_op)

    def _operation_parameters(
        self, document: Mapping, item: Mapping, operation: object, label: str
    ) -> dict[tuple[str, str], Mapping]:
        """Effective parameters by ``(in, name)``: operation entries override path-level ones."""
        op = _mapping(document, operation, label)
        result: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), op.get("parameters")):
            if source is None:
                continue
            if not isinstance(source, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in source:
                parameter = _mapping(document, entry, label)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = parameter
        return result

    def compare_operation(
        self, path: str, method: str, base_item: Mapping, base_op: object,
        cand_item: Mapping, cand_op: object,
    ) -> None:
        label = f"{method.upper()} {path}"
        base_params = self._operation_parameters(self.base, base_item, base_op, f"base {label}")
        cand_params = self._operation_parameters(
            self.candidate, cand_item, cand_op, f"candidate {label}"
        )
        for key in sorted(base_params):
            location, name = key
            subject = f"parameter {location}:{name}"
            old = base_params[key]
            if key not in cand_params:
                self.add("parameter_removed", path, method, subject, f"{subject} was removed from {label}")
                continue
            new = cand_params[key]
            was_required = _is_required(old)
            now_required = _is_required(new)
            if not was_required and now_required:
                self.add(
                    "parameter_required_added", path, method, subject,
                    f"{subject} became required in {label}",
                )
            elif was_required and not now_required:
                self.add(
                    "parameter_made_optional", path, method, subject,
                    f"{subject} became optional in {label}",
                )
            self.compare_schema(
                "request", path, method, subject, old.get("schema"), new.get("schema"), frozenset()
            )
        for key in sorted(cand_params):
            if key in base_params:
                continue
            location, name = key
            subject = f"parameter {location}:{name}"
            if _is_required(cand_params[key]):
                self.add(
                    "parameter_required_added", path, method, subject,
                    f"required {subject} was added to {label}",
                )
            else:
                self.add("parameter_added", path, method, subject, f"{subject} was added to {label}")

        self.compare_request_body(path, method, base_op, cand_op)
        self.compare_responses(path, method, base_op, cand_op)

    def compare_request_body(self, path: str, method: str, base_op: object, cand_op: object) -> None:
        subject = "request body"
        old_node = _mapping(self.base, base_op, "base").get("requestBody")
        new_node = _mapping(self.candidate, cand_op, "candidate").get("requestBody")
        old = _mapping(self.base, old_node, "base requestBody")
        new = _mapping(self.candidate, new_node, "candidate requestBody")
        old_present = old_node is not None
        new_present = new_node is not None
        if not old_present and not new_present:
            return
        if not old_present:
            if _is_required(new):
                self.add("request_body_required_added", path, method, subject,
                         f"required request body was added to {method.upper()} {path}")
            else:
                self.add("request_body_added", path, method, subject,
                         f"request body was added to {method.upper()} {path}")
            return
        if not new_present:
            self.add("request_body_removed", path, method, subject,
                     f"request body was removed from {method.upper()} {path}")
            return
        if not _is_required(old) and _is_required(new):
            self.add("request_body_required_added", path, method, subject,
                     f"request body became required in {method.upper()} {path}")
        elif _is_required(old) and not _is_required(new):
            self.add("request_body_made_optional", path, method, subject,
                     f"request body became optional in {method.upper()} {path}")
        self.compare_content("request", path, method, subject, old, new)

    def compare_responses(self, path: str, method: str, base_op: object, cand_op: object) -> None:
        old = _mapping(self.base, _mapping(self.base, base_op, "base").get("responses"), "base responses")
        new = _mapping(self.candidate, _mapping(self.candidate, cand_op, "candidate").get("responses"),
                       "candidate responses")
        for status in sorted(old):
            subject = f"response {status}"
            if status not in new:
                self.add("response_status_removed", path, method, subject,
                         f"response {status} was removed from {method.upper()} {path}")
            else:
                self.compare_content(
                    "response", path, method, subject,
                    _mapping(self.base, old[status], f"base {subject}"),
                    _mapping(self.candidate, new[status], f"candidate {subject}"),
                )
        for status in sorted(new):
            if status not in old:
                self.add("response_status_added", path, method, f"response {status}",
                         f"response {status} was added to {method.upper()} {path}")

    def compare_content(
        self, side: str, path: str, method: str, subject: str, old: Mapping, new: Mapping
    ) -> None:
        old_content = _mapping(self.base, old.get("content"), f"base {subject} content")
        new_content = _mapping(self.candidate, new.get("content"), f"candidate {subject} content")
        for media in sorted(old_content):
            media_subject = f"{subject} {media}"
            if media not in new_content:
                self.add(f"{side}_media_type_removed", path, method, media_subject,
                         f"{media_subject} was removed from {method.upper()} {path}")
            else:
                self.compare_schema(
                    side, path, method, media_subject,
                    _mapping(self.base, old_content[media], f"base {media_subject}").get("schema"),
                    _mapping(self.candidate, new_content[media], f"candidate {media_subject}").get("schema"),
                    frozenset(),
                )
        for media in sorted(new_content):
            if media not in old_content:
                self.add(f"{side}_media_type_added", path, method, f"{subject} {media}",
                         f"{subject} {media} was added to {method.upper()} {path}")

    def compare_schema(
        self,
        side: str,
        path: str,
        method: str | None,
        subject: str,
        base_node: object,
        cand_node: object,
        stack: frozenset[tuple[int, int]],
    ) -> None:
        """Compare two schemas; ``side`` is ``"request"`` or ``"response"``."""
        if base_node is None and cand_node is None:
            return
        label = f"{path} {subject}"
        old = _mapping(self.base, base_node, f"base {label}")
        new = _mapping(self.candidate, cand_node, f"candidate {label}")
        key = (id(old), id(new))
        if key in stack:
            return  # Recursive schema already being compared.
        stack = stack | {key}
        route = f"{method.upper()} {path}" if method else path

        if old.get("type") != new.get("type"):
            self.add(f"{side}_type_changed", path, method, subject,
                     f"type of {subject} changed from {old.get('type')!r} to {new.get('type')!r} in {route}")

        old_enum = _enum(old, f"base {label}")
        new_enum = _enum(new, f"candidate {label}")
        if old_enum != new_enum:
            if old_enum is None or (new_enum is not None and old_enum - new_enum):
                self.add(f"{side}_enum_narrowed", path, method, subject,
                         f"enum of {subject} was narrowed in {route}")
            if new_enum is None or (old_enum is not None and new_enum - old_enum):
                self.add(f"{side}_enum_widened", path, method, subject,
                         f"enum of {subject} was widened in {route}")

        old_props = _mapping(self.base, old.get("properties"), f"base {label} properties")
        new_props = _mapping(self.candidate, new.get("properties"), f"candidate {label} properties")
        old_required = set(_names(old.get("required"), f"base {label} required"))
        new_required = set(_names(new.get("required"), f"candidate {label} required"))
        for name in sorted(old_props):
            field = f"{subject}.{name}"
            if name not in new_props:
                if side == "request":
                    self.add("request_field_removed", path, method, field,
                             f"request field {field} was removed from {route}")
                else:
                    self.add("response_property_removed", path, method, field,
                             f"response property {field} was removed from {route}")
                continue
            if side == "request":
                if name not in old_required and name in new_required:
                    self.add("request_field_required_added", path, method, field,
                             f"request field {field} became required in {route}")
                elif name in old_required and name not in new_required:
                    self.add("request_field_made_optional", path, method, field,
                             f"request field {field} became optional in {route}")
            self.compare_schema(side, path, method, field,
                                old_props[name], new_props[name], stack)
        for name in sorted(new_props):
            if name in old_props:
                continue
            field = f"{subject}.{name}"
            if side == "request":
                if name in new_required:
                    self.add("request_field_required_added", path, method, field,
                             f"required request field {field} was added to {route}")
                else:
                    self.add("request_field_added", path, method, field,
                             f"request field {field} was added to {route}")
            else:
                self.add("response_property_added", path, method, field,
                         f"response property {field} was added to {route}")

        if "items" in old or "items" in new:
            self.compare_schema(side, path, method, f"{subject}[]",
                                old.get("items"), new.get("items"), stack)


def _is_required(parameter_or_body: Mapping) -> bool:
    """Whether a parameter or request body is required; path parameters always are."""
    return parameter_or_body.get("in") == "path" or parameter_or_body.get("required") is True


def compare_openapi(base: object, candidate: object) -> OpenApiComparison:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The previous document, as a mapping or JSON text.
        candidate: The new document, as a mapping or JSON text.

    Returns:
        An :class:`OpenApiComparison` with every change sorted deterministically
        and ``has_breaking_changes`` as the gate verdict.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a part of it that the
            comparison reads is malformed, or a ``$ref`` is not local or cannot
            be resolved.
    """
    base_document = _load(base, "base")
    candidate_document = _load(candidate, "candidate")
    comparer = _Comparer(base_document, candidate_document)
    comparer.compare_documents()
    changes = tuple(sorted(comparer.changes, key=_sort_key))
    return OpenApiComparison(changes)
