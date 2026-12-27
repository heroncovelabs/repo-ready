"""Compare two OpenAPI 3.x documents (a supported subset) and classify changes.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents, as mappings or JSON text, and returns a :class:`DiffReport` with
one :class:`ApiChange` per difference and a ``has_breaking_changes`` verdict.

Compared
--------
* ``paths``: added and removed paths, and per path the HTTP methods
  (:data:`HTTP_METHODS`) that were added or removed.
* ``parameters``: path-level parameters overridden by operation-level ones,
  identified by ``(in, name)``.  A parameter is required when ``required`` is
  ``true`` or it is a path parameter.  Its ``schema`` is compared for ``type``
  and ``enum``.
* ``requestBody``: presence, ``required`` flag, and the schema of each media
  type present on both sides.
* ``responses``: status codes, and the schema of each media type present on
  both sides.
* Schemas: ``type``, ``enum``, object ``properties`` with ``required`` lists
  (recursively), and array ``items`` (recursively).  Local ``$ref`` pointers
  are resolved; recursive schemas are compared once per pair of nodes, so
  cycles terminate.  Other keywords (``allOf``, ``oneOf``, ``format``, ...)
  are ignored.

Direction
---------
Request-side inputs (parameters, request body, request schema fields) and
response-side outputs (response schema properties) break clients in opposite
ways, so the same schema edit can be breaking in one place and harmless in
another.  The table below gives each kind and direction its verdict.

=====================  ==========  ===========================================
kind                   breaking    when
=====================  ==========  ===========================================
``path_removed``       yes         a path disappears
``path_added``         no          a path appears
``operation_removed``  yes         a method disappears from a kept path
``operation_added``    no          a method appears on a kept path
``status_removed``     yes         a response status code disappears
``status_added``       no          a response status code appears
``required_added``     request     a new required parameter, body or field
``required_added``     no          the same on the response side
``optional_added``     no          a new optional parameter, body or field
``became_required``    request     an input becomes required
``became_required``    no          an output becomes required
``became_optional``    response    an output stops being guaranteed
``became_optional``    no          an input becomes optional
``removed``            response    a response property disappears
``removed``            no          a parameter, body or request field disappears
``type_changed``       yes         both sides declare a type and they differ
``enum_narrowed``      yes         enum values removed, or an enum introduced
``enum_widened``       no          enum values added, or the enum removed
=====================  ==========  ===========================================

Changes are sorted by path, method, target, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ApiChange",
    "DiffReport",
    "HTTP_METHODS",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` names what changed inside the operation, such as
    ``parameter:query:limit``, ``requestBody[application/json].owner.name``
    or ``response:404[application/json]``; it is empty for path and method
    changes.  ``breaking`` is the verdict for this change alone.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str
    message: str

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method or "", self.target, self.kind, self.message)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """All changes between two documents, sorted, with the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _is_breaking(direction: str | None, kind: str) -> bool:
    """Return the verdict for ``kind`` seen on the ``direction`` side."""
    if kind in ("path_removed", "operation_removed", "status_removed",
                "type_changed", "enum_narrowed"):
        return True
    if kind in ("path_added", "operation_added", "status_added", "optional_added",
                "enum_widened"):
        return False
    if kind in ("required_added", "became_required"):
        return direction == _REQUEST
    if kind == "became_optional":
        return direction == _RESPONSE
    if kind == "removed":
        return direction == _RESPONSE
    raise ValueError(f"unknown change kind {kind!r}")


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _mapping_or_empty(value: object, label: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _enum_keys(values: list) -> set[str]:
    return {json.dumps(value, sort_keys=True) for value in values}


class _Comparator:
    def __init__(self, old_root: Mapping, new_root: Mapping) -> None:
        self.old_root = old_root
        self.new_root = new_root
        self.changes: list[ApiChange] = []

    # -- helpers -----------------------------------------------------------

    def _resolve(self, root: Mapping, node: object, label: str) -> object:
        """Follow local ``$ref`` pointers from ``node``."""
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{label}: circular $ref {ref!r}")
            seen.add(ref)
            node = root
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(node, Mapping) or token not in node:
                    raise ValueError(f"{label}: unresolved $ref {ref!r}")
                node = node[token]
        return node

    def _record(
        self,
        kind: str,
        direction: str | None,
        path: str,
        method: str | None,
        target: str,
        message: str,
    ) -> None:
        self.changes.append(
            ApiChange(kind, _is_breaking(direction, kind), path, method, target, message)
        )

    # -- paths and operations ---------------------------------------------

    def _operations(self, root: Mapping, item: Mapping, label: str) -> dict[str, dict]:
        """Return each method of a path item with its effective parameters, body and responses."""
        shared = self._parameters(root, item.get("parameters"), label)
        operations: dict[str, dict] = {}
        for method in HTTP_METHODS:
            operation = item.get(method)
            if operation is None:
                continue
            if not isinstance(operation, Mapping):
                raise ValueError(f"{label}: operation {method} must be an object")
            op_label = f"{label} {method}"
            own = self._parameters(root, operation.get("parameters"), op_label)
            body = self._request_body(root, operation.get("requestBody"), op_label)
            responses = self._responses(root, operation.get("responses"), op_label)
            operations[method] = {"parameters": {**shared, **own}, "body": body, "responses": responses}
        return operations

    def _parameters(self, root: Mapping, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
        if declared is None:
            return {}
        if not isinstance(declared, list):
            raise ValueError(f"{label}: 'parameters' must be an array")
        result: dict[tuple[str, str], Mapping] = {}
        for entry in declared:
            parameter = self._resolve(root, entry, label)
            if not isinstance(parameter, Mapping):
                raise ValueError(f"{label}: parameter must be an object, got {parameter!r}")
            name, location = parameter.get("name"), parameter.get("in")
            if not isinstance(name, str) or not isinstance(location, str):
                raise ValueError(f"{label}: parameter needs string 'name' and 'in': {parameter!r}")
            result[(location, name)] = parameter
        return result

    def _request_body(self, root: Mapping, node: object, label: str) -> dict | None:
        if node is None:
            return None
        body = self._resolve(root, node, label)
        if not isinstance(body, Mapping):
            raise ValueError(f"{label}: requestBody must be an object")
        return {
            "required": body.get("required") is True,
            "schemas": self._media_schemas(root, body.get("content"), f"{label} requestBody"),
        }

    def _responses(self, root: Mapping, declared: object, label: str) -> dict[str, dict[str, object]]:
        responses = _mapping_or_empty(declared, f"{label}: 'responses'")
        result: dict[str, dict[str, object]] = {}
        for status, node in responses.items():
            response = self._resolve(root, node, f"{label} response {status}")
            if not isinstance(response, Mapping):
                raise ValueError(f"{label}: response {status} must be an object")
            result[str(status)] = self._media_schemas(root, response.get("content"), f"{label} response {status}")
        return result

    def _media_schemas(self, root: Mapping, content: object, label: str) -> dict[str, object]:
        schemas: dict[str, object] = {}
        for media_type, media in _mapping_or_empty(content, f"{label}: 'content'").items():
            if isinstance(media, Mapping) and media.get("schema") is not None:
                schemas[str(media_type)] = media["schema"]
        return schemas

    def compare_paths(self, old_paths: Mapping, new_paths: Mapping) -> None:
        for path in sorted(set(old_paths) | set(new_paths)):
            if path not in new_paths:
                self._record("path_removed", None, path, None, "", f"path {path} was removed")
                continue
            if path not in old_paths:
                self._record("path_added", None, path, None, "", f"path {path} was added")
                continue
            old_item = old_paths[path]
            new_item = new_paths[path]
            if not isinstance(old_item, Mapping) or not isinstance(new_item, Mapping):
                raise ValueError(f"path item {path!r} must be an object")
            old_ops = self._operations(self.old_root, old_item, f"before {path}")
            new_ops = self._operations(self.new_root, new_item, f"after {path}")
            for method in sorted(set(old_ops) | set(new_ops)):
                route = f"{method.upper()} {path}"
                if method not in new_ops:
                    self._record("operation_removed", None, path, method, "", f"operation {route} was removed")
                elif method not in old_ops:
                    self._record("operation_added", None, path, method, "", f"operation {route} was added")
                else:
                    self.compare_operation(path, method, old_ops[method], new_ops[method])

    def compare_operation(self, path: str, method: str, old_op: dict, new_op: dict) -> None:
        self._compare_parameters(path, method, old_op["parameters"], new_op["parameters"])
        self._compare_body(path, method, old_op["body"], new_op["body"])
        self._compare_responses(path, method, old_op["responses"], new_op["responses"])

    # -- parameters --------------------------------------------------------

    def _compare_parameters(self, path, method, old_params, new_params) -> None:
        for key in sorted(set(old_params) | set(new_params)):
            location, name = key
            target = f"parameter:{location}:{name}"
            if key not in new_params:
                self._record("removed", _REQUEST, path, method, target,
                             f"parameter {name} ({location}) was removed")
                continue
            new_param = new_params[key]
            if key not in old_params:
                if _is_required(new_param, location):
                    self._record("required_added", _REQUEST, path, method, target,
                                 f"required parameter {name} ({location}) was added")
                else:
                    self._record("optional_added", _REQUEST, path, method, target,
                                 f"optional parameter {name} ({location}) was added")
                continue
            old_param = old_params[key]
            old_required = _is_required(old_param, location)
            new_required = _is_required(new_param, location)
            if not old_required and new_required:
                self._record("became_required", _REQUEST, path, method, target,
                             f"parameter {name} ({location}) became required")
            elif old_required and not new_required:
                self._record("became_optional", _REQUEST, path, method, target,
                             f"parameter {name} ({location}) became optional")
            self._compare_schema(
                _REQUEST, path, method, target,
                old_param.get("schema"), new_param.get("schema"),
                f"parameter {name} ({location})", frozenset(),
            )

    # -- request body ------------------------------------------------------

    def _compare_body(self, path, method, old_body, new_body) -> None:
        target = "requestBody"
        if old_body is None and new_body is None:
            return
        if old_body is None:
            if new_body["required"]:
                self._record("required_added", _REQUEST, path, method, target,
                             "required request body was added")
            else:
                self._record("optional_added", _REQUEST, path, method, target,
                             "optional request body was added")
            return
        if new_body is None:
            self._record("removed", _REQUEST, path, method, target, "request body was removed")
            return
        if not old_body["required"] and new_body["required"]:
            self._record("became_required", _REQUEST, path, method, target, "request body became required")
        elif old_body["required"] and not new_body["required"]:
            self._record("became_optional", _REQUEST, path, method, target, "request body became optional")
        self._compare_media(_REQUEST, path, method, target, old_body["schemas"], new_body["schemas"])

    # -- responses ---------------------------------------------------------

    def _compare_responses(self, path, method, old_responses, new_responses) -> None:
        for status in sorted(set(old_responses) | set(new_responses)):
            target = f"response:{status}"
            if status not in new_responses:
                self._record("status_removed", None, path, method, target,
                             f"response {status} was removed")
                continue
            if status not in old_responses:
                self._record("status_added", None, path, method, target,
                             f"response {status} was added")
                continue
            self._compare_media(_RESPONSE, path, method, target,
                                old_responses[status], new_responses[status])

    def _compare_media(self, direction, path, method, target, old_schemas, new_schemas) -> None:
        for media_type in sorted(set(old_schemas) & set(new_schemas)):
            self._compare_schema(
                direction, path, method, f"{target}[{media_type}]",
                old_schemas[media_type], new_schemas[media_type],
                f"{target} {media_type}", frozenset(),
            )

    # -- schemas -----------------------------------------------------------

    def _compare_schema(self, direction, path, method, target, old_node, new_node,
                        label, stack: frozenset) -> None:
        if old_node is None or new_node is None:
            return
        old = self._resolve(self.old_root, old_node, f"before {label}")
        new = self._resolve(self.new_root, new_node, f"after {label}")
        if not isinstance(old, Mapping) or not isinstance(new, Mapping):
            return
        pair = (id(old), id(new))
        if pair in stack:
            return
        stack = stack | {pair}

        old_type, new_type = old.get("type"), new.get("type")
        if isinstance(old_type, str) and isinstance(new_type, str) and old_type != new_type:
            self._record("type_changed", direction, path, method, target,
                         f"type of {label} changed from {old_type} to {new_type}")
        self._compare_enum(direction, path, method, target, label, old, new)

        if any(key in old or key in new for key in ("properties", "required")):
            self._compare_properties(direction, path, method, target, label, old, new, stack)

        old_items, new_items = old.get("items"), new.get("items")
        if isinstance(old_items, Mapping) and isinstance(new_items, Mapping):
            self._compare_schema(direction, path, method, f"{target}[]", old_items, new_items,
                                 f"{label} items", stack)

    def _compare_enum(self, direction, path, method, target, label, old, new) -> None:
        old_values = old.get("enum") if isinstance(old.get("enum"), list) else None
        new_values = new.get("enum") if isinstance(new.get("enum"), list) else None
        if old_values is None and new_values is None:
            return
        if old_values is None:
            self._record("enum_narrowed", direction, path, method, target,
                         f"enum introduced on {label}")
            return
        if new_values is None:
            self._record("enum_widened", direction, path, method, target,
                         f"enum removed from {label}")
            return
        old_keys, new_keys = _enum_keys(old_values), _enum_keys(new_values)
        if old_keys - new_keys:
            self._record("enum_narrowed", direction, path, method, target,
                         f"enum on {label} lost {len(old_keys - new_keys)} value(s)")
        if new_keys - old_keys:
            self._record("enum_widened", direction, path, method, target,
                         f"enum on {label} gained {len(new_keys - old_keys)} value(s)")

    def _compare_properties(self, direction, path, method, target, label, old, new, stack) -> None:
        old_props = _mapping_or_empty(old.get("properties"), f"before {label} 'properties'")
        new_props = _mapping_or_empty(new.get("properties"), f"after {label} 'properties'")
        old_required = _required_names(old, label)
        new_required = _required_names(new, label)
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{target}.{name}" if target else name
            field_label = f"{label} field {name}"
            if name not in new_props:
                self._record("removed", direction, path, method, field,
                             f"{field_label} was removed")
                continue
            if name not in old_props:
                kind = "required_added" if name in new_required else "optional_added"
                self._record(kind, direction, path, method, field, f"{field_label} was added ({kind})")
                continue
            if name not in old_required and name in new_required:
                self._record("became_required", direction, path, method, field,
                             f"{field_label} became required")
            elif name in old_required and name not in new_required:
                self._record("became_optional", direction, path, method, field,
                             f"{field_label} became optional")
            self._compare_schema(direction, path, method, field,
                                 old_props[name], new_props[name], field_label, stack)


def _is_required(parameter: Mapping, location: str) -> bool:
    return location == "path" or parameter.get("required") is True


def _required_names(schema: Mapping, label: str) -> set[str]:
    declared = schema.get("required")
    if declared is None:
        return set()
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'required' must be an array")
    return {name for name in declared if isinstance(name, str)}


def compare_openapi(before: object, after: object) -> DiffReport:
    """Compare two OpenAPI documents and classify every difference.

    Args:
        before: The base document, as a mapping or JSON text.
        after: The candidate document, as a mapping or JSON text.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted deterministically
        and whose ``has_breaking_changes`` is true when any change breaks
        clients.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or a supported part of
            it is malformed or holds a non-local or unresolvable ``$ref``.
    """
    old_document = _load(before, "before")
    new_document = _load(after, "after")
    old_paths = _mapping_or_empty(old_document.get("paths"), "before 'paths'")
    new_paths = _mapping_or_empty(new_document.get("paths"), "after 'paths'")
    comparator = _Comparator(old_document, new_document)
    comparator.compare_paths(old_paths, new_paths)
    changes = sorted(comparator.changes, key=ApiChange.sort_key)
    return DiffReport(tuple(changes))
