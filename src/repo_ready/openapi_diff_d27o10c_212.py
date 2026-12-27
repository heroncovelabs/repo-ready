"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks the ``paths`` of a
base and a candidate document and returns an :class:`ApiDiffReport` holding
one :class:`ApiChange` per difference in:

- paths and HTTP methods;
- parameters (``in`` and ``name``), including whether they are required;
- request bodies, their required flag and their media-type schemas;
- response status codes, and their media-type schemas;
- schema fields: object properties, required fields, ``type`` and ``enum``,
  recursing into nested objects and array ``items``.

Direction matters.  A request schema is what clients send, so a server may
accept more of it (optional fields, extra enum values) but never less.  A
response schema is what clients receive, so removing a property, a status
code or an enum value is breaking for them, and so is adding an enum where
there was none.  Narrowing an enum is breaking in both directions.

Breaking changes (``breaking=True``):

- ``path_removed``, ``operation_removed``, ``response_removed``;
- ``required_parameter_added``, ``parameter_made_required``;
- ``request_body_added_required``, ``request_body_made_required``;
- ``media_type_removed``;
- ``required_field_added``, ``field_made_required``;
- ``response_property_removed``;
- ``type_changed``;
- ``enum_added``, ``enum_narrowed``.

Non-breaking changes (``breaking=False``):

- ``path_added``, ``operation_added``, ``response_added``,
  ``media_type_added``;
- ``optional_parameter_added``, ``parameter_removed``,
  ``parameter_made_optional``;
- ``request_body_added``, ``request_body_removed``,
  ``request_body_made_optional``;
- ``optional_field_added``, ``field_removed``, ``field_made_optional``;
- ``response_property_added``;
- ``enum_removed``, ``enum_widened``.

Local ``$ref`` pointers are resolved.  Parameters are matched by
``(in, name)``, and an operation's parameters are the path-level ones
overridden by its own.  The report's changes are sorted by path, method
(in :data:`HTTP_METHODS` order), target, kind and message, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "ApiDiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, or ``None`` for path-level
    changes.  ``target`` names what changed inside the path, such as
    ``parameter query/limit``, ``response 404`` or
    ``request body application/json field user.email``; it is empty for
    path-level changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ApiDiffReport:
    """The sorted changes and the gate verdict.

    ``has_breaking_changes`` is true when any change in ``changes`` is breaking.
    """

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


# --------------------------------------------------------------------------
# Document access helpers
# --------------------------------------------------------------------------


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _object(value: object, label: str) -> Mapping:
    """Return ``value`` when it is a mapping, an empty mapping when absent."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _resolve(root: Mapping, node: object, label: str) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        target: object = root
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            target = target[token]
        node = target
    return node


def _key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _enum_map(schema: Mapping) -> dict[str, object] | None:
    """Map each enum value's canonical key to the value, or ``None`` without enum."""
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {_key(value): value for value in values}


def _required_names(schema: Mapping, label: str) -> set[str]:
    names = schema.get("required")
    if names is None:
        return set()
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"{label}: 'required' must be an array of strings")
    return set(names)


# --------------------------------------------------------------------------
# Schema comparison
# --------------------------------------------------------------------------


@dataclass
class _Scope:
    """Where a comparison happens, for building change records."""

    old_root: Mapping
    new_root: Mapping
    path: str
    method: str | None
    changes: list[ApiChange]

    def add(self, kind: str, breaking: bool, target: str, message: str) -> None:
        self.changes.append(
            ApiChange(kind, breaking, self.path, self.method, target, message)
        )


def _diff_schema(
    scope: _Scope,
    old: object,
    new: object,
    target: str,
    direction: str,
    active: set[tuple[int, int]],
) -> None:
    """Compare two schemas of one value, recursing into fields and items."""
    old = _resolve(scope.old_root, old, target)
    new = _resolve(scope.new_root, new, target)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    pair = (id(old), id(new))
    if pair in active:  # recursive schema already being compared
        return
    active.add(pair)
    try:
        _diff_schema_node(scope, old, new, target, direction, active)
    finally:
        active.discard(pair)


def _diff_schema_node(
    scope: _Scope,
    old: Mapping,
    new: Mapping,
    target: str,
    direction: str,
    active: set[tuple[int, int]],
) -> None:
    if old.get("type") != new.get("type"):
        scope.add(
            "type_changed", True, target,
            f"{target} type changed from {_key(old.get('type'))} to {_key(new.get('type'))}",
        )

    old_enum, new_enum = _enum_map(old), _enum_map(new)
    if old_enum is None and new_enum is not None:
        scope.add("enum_added", True, target, f"{target} now restricted to an enum")
    elif old_enum is not None and new_enum is None:
        scope.add("enum_removed", False, target, f"{target} no longer restricted to an enum")
    elif old_enum is not None and new_enum is not None:
        removed = [value for key, value in old_enum.items() if key not in new_enum]
        added = [value for key, value in new_enum.items() if key not in old_enum]
        if removed:
            scope.add(
                "enum_narrowed", True, target,
                f"{target} enum lost values {', '.join(_key(v) for v in removed)}",
            )
        if added:
            scope.add(
                "enum_widened", False, target,
                f"{target} enum gained values {', '.join(_key(v) for v in added)}",
            )

    old_required = _required_names(old, f"base {target}")
    new_required = _required_names(new, f"candidate {target}")
    old_props = _object(old.get("properties"), f"base {target} 'properties'")
    new_props = _object(new.get("properties"), f"candidate {target} 'properties'")

    for name in sorted(set(old_props) | set(new_props)):
        field = f"{target}.{name}"
        if name in old_props and name not in new_props:
            if direction == _RESPONSE:
                scope.add(
                    "response_property_removed", True, field,
                    f"response property {field} was removed",
                )
            else:
                scope.add("field_removed", False, field, f"request field {field} was removed")
            continue
        if name not in old_props:
            if direction == _RESPONSE:
                scope.add(
                    "response_property_added", False, field,
                    f"response property {field} was added",
                )
            elif name in new_required:
                scope.add(
                    "required_field_added", True, field,
                    f"request field {field} was added as required",
                )
            else:
                scope.add(
                    "optional_field_added", False, field,
                    f"request field {field} was added as optional",
                )
        else:
            _diff_schema(scope, old_props[name], new_props[name], field, direction, active)

    if direction == _REQUEST:
        for name in sorted(new_required - old_required):
            if name in old_props:
                scope.add(
                    "field_made_required", True, f"{target}.{name}",
                    f"request field {target}.{name} became required",
                )
        for name in sorted(old_required - new_required):
            scope.add(
                "field_made_optional", False, f"{target}.{name}",
                f"request field {target}.{name} became optional",
            )

    if "items" in old and "items" in new:
        _diff_schema(scope, old["items"], new["items"], f"{target}[]", direction, active)


# --------------------------------------------------------------------------
# Parameters, bodies and responses
# --------------------------------------------------------------------------


def _parameters(root: Mapping, declared: object, label: str) -> dict[tuple[str, str], Mapping]:
    """Map each parameter's ``(location, name)`` to its resolved object."""
    if declared is None:
        return {}
    if not isinstance(declared, list):
        raise ValueError(f"{label}: 'parameters' must be an array")
    result: dict[tuple[str, str], Mapping] = {}
    for entry in declared:
        parameter = _resolve(root, entry, label)
        if not isinstance(parameter, Mapping):
            raise ValueError(f"{label}: parameter must be an object")
        name, location = parameter.get("name"), parameter.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
        result[(location, name)] = parameter
    return result


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _diff_parameters(
    scope: _Scope,
    old: Mapping[tuple[str, str], Mapping],
    new: Mapping[tuple[str, str], Mapping],
) -> None:
    for location, name in sorted(set(old) | set(new)):
        target = f"parameter {location}/{name}"
        if (location, name) not in new:
            scope.add("parameter_removed", False, target, f"{target} was removed")
            continue
        new_param = new[(location, name)]
        if (location, name) not in old:
            if _is_required(new_param):
                scope.add(
                    "required_parameter_added", True, target,
                    f"{target} was added as required",
                )
            else:
                scope.add(
                    "optional_parameter_added", False, target,
                    f"{target} was added as optional",
                )
            continue
        old_param = old[(location, name)]
        was, now = _is_required(old_param), _is_required(new_param)
        if now and not was:
            scope.add(
                "parameter_made_required", True, target, f"{target} became required"
            )
        elif was and not now:
            scope.add(
                "parameter_made_optional", False, target, f"{target} became optional"
            )
        if "schema" in old_param and "schema" in new_param:
            _diff_schema(
                scope, old_param["schema"], new_param["schema"], target, _REQUEST, set()
            )


def _diff_content(
    scope: _Scope,
    old_content: object,
    new_content: object,
    target: str,
    direction: str,
) -> None:
    """Compare media types of a body or response, and their schemas."""
    old_media = _object(old_content, f"base {target} 'content'")
    new_media = _object(new_content, f"candidate {target} 'content'")
    for media in sorted(set(old_media) | set(new_media)):
        label = f"{target} {media}"
        if media not in new_media:
            scope.add("media_type_removed", True, label, f"{label} was removed")
            continue
        if media not in old_media:
            scope.add("media_type_added", False, label, f"{label} was added")
            continue
        old_schema = _object(old_media[media], f"base {label}").get("schema")
        new_schema = _object(new_media[media], f"candidate {label}").get("schema")
        if old_schema is not None and new_schema is not None:
            _diff_schema(scope, old_schema, new_schema, label, direction, set())


def _diff_request_body(scope: _Scope, old_op: Mapping, new_op: Mapping) -> None:
    old_body = _resolve(scope.old_root, old_op.get("requestBody"), "base requestBody")
    new_body = _resolve(scope.new_root, new_op.get("requestBody"), "candidate requestBody")
    target = "request body"
    if old_body is None and new_body is None:
        return
    if old_body is None:
        if _object(new_body, "candidate requestBody").get("required") is True:
            scope.add(
                "request_body_added_required", True, target,
                "request body was added as required",
            )
        else:
            scope.add("request_body_added", False, target, "request body was added")
        return
    if new_body is None:
        scope.add("request_body_removed", False, target, "request body was removed")
        return
    old_body = _object(old_body, "base requestBody")
    new_body = _object(new_body, "candidate requestBody")
    was, now = old_body.get("required") is True, new_body.get("required") is True
    if now and not was:
        scope.add(
            "request_body_made_required", True, target, "request body became required"
        )
    elif was and not now:
        scope.add(
            "request_body_made_optional", False, target, "request body became optional"
        )
    _diff_content(scope, old_body.get("content"), new_body.get("content"), target, _REQUEST)


def _diff_responses(scope: _Scope, old_op: Mapping, new_op: Mapping) -> None:
    old_responses = _object(old_op.get("responses"), "base responses")
    new_responses = _object(new_op.get("responses"), "candidate responses")
    for code in sorted(set(old_responses) | set(new_responses), key=str):
        target = f"response {code}"
        if code not in new_responses:
            scope.add("response_removed", True, target, f"status {code} was removed")
            continue
        if code not in old_responses:
            scope.add("response_added", False, target, f"status {code} was added")
            continue
        old_resp = _resolve(scope.old_root, old_responses[code], f"base {target}")
        new_resp = _resolve(scope.new_root, new_responses[code], f"candidate {target}")
        _diff_content(
            scope,
            _object(old_resp, f"base {target}").get("content"),
            _object(new_resp, f"candidate {target}").get("content"),
            target,
            _RESPONSE,
        )


def _diff_operation(
    scope: _Scope,
    old_item: Mapping,
    new_item: Mapping,
    old_op: Mapping,
    new_op: Mapping,
) -> None:
    old_params = {
        **_parameters(scope.old_root, old_item.get("parameters"), "base path parameters"),
        **_parameters(scope.old_root, old_op.get("parameters"), "base operation parameters"),
    }
    new_params = {
        **_parameters(scope.new_root, new_item.get("parameters"), "candidate path parameters"),
        **_parameters(scope.new_root, new_op.get("parameters"), "candidate operation parameters"),
    }
    _diff_parameters(scope, old_params, new_params)
    _diff_request_body(scope, old_op, new_op)
    _diff_responses(scope, old_op, new_op)


def _operations(item: Mapping, label: str) -> dict[str, Mapping]:
    result: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if item.get(method) is not None:
            if not isinstance(item[method], Mapping):
                raise ValueError(f"{label} {method} must be an object")
            result[method] = item[method]
    return result


def _paths(document: Mapping, label: str) -> Mapping:
    paths = _object(document.get("paths"), f"{label} 'paths'")
    for path, item in paths.items():
        if not isinstance(item, Mapping):
            raise ValueError(f"{label}: path item {path!r} must be an object")
    return paths


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.target,
        change.kind,
        change.message,
    )


def compare_openapi(base: object, candidate: object) -> ApiDiffReport:
    """Compare OpenAPI document ``base`` with ``candidate``.

    Args:
        base: The current document, as a mapping or JSON text.
        candidate: The proposed document, as a mapping or JSON text.

    Returns:
        An :class:`ApiDiffReport` with every change sorted deterministically
        and ``has_breaking_changes`` set when any change is breaking.

    Raises:
        TypeError: When a document is not a JSON object.
        ValueError: When a document is not valid JSON, or its paths,
            operations, parameters, bodies, responses or schemas are malformed,
            or a ``$ref`` is not local or cannot be resolved.
    """
    old_document = _load(base, "base")
    new_document = _load(candidate, "candidate")
    old_paths = _paths(old_document, "base")
    new_paths = _paths(new_document, "candidate")
    changes: list[ApiChange] = []

    for path in sorted(set(old_paths) | set(new_paths)):
        if path not in new_paths:
            changes.append(ApiChange("path_removed", True, path, None, "", f"path {path} was removed"))
            continue
        if path not in old_paths:
            changes.append(ApiChange("path_added", False, path, None, "", f"path {path} was added"))
            continue
        old_item, new_item = old_paths[path], new_paths[path]
        old_ops = _operations(old_item, f"base {path}")
        new_ops = _operations(new_item, f"candidate {path}")
        for method in sorted(set(old_ops) | set(new_ops), key=_METHOD_ORDER.__getitem__):
            route = f"{method.upper()} {path}"
            if method not in new_ops:
                changes.append(
                    ApiChange("operation_removed", True, path, method, "", f"operation {route} was removed")
                )
                continue
            if method not in old_ops:
                changes.append(
                    ApiChange("operation_added", False, path, method, "", f"operation {route} was added")
                )
                continue
            scope = _Scope(old_document, new_document, path, method, changes)
            _diff_operation(scope, old_item, new_item, old_ops[method], new_ops[method])

    changes.sort(key=_sort_key)
    return ApiDiffReport(
        changes=tuple(changes),
        has_breaking_changes=any(change.breaking for change in changes),
    )
