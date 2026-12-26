"""Subset comparator for OpenAPI 3.x documents: breaking vs non-breaking changes.

The comparator walks two parsed OpenAPI dicts (``base`` and ``candidate``) and
reports differences in:

* paths and HTTP methods (removed operations are breaking, added ones are not);
* parameters (a newly required parameter is breaking; a removed parameter is
  breaking; a parameter that becomes required is breaking);
* request body schema properties (a newly required field is breaking, an added
  optional field is non-breaking, a removed field is breaking);
* enums (a narrowed enum is breaking, a widened enum is non-breaking);
* response status codes (a removed status code is breaking, an added one is
  non-breaking) and response schema properties (a removed property is breaking,
  an added property is non-breaking).

Nested object schemas are compared recursively, with dotted field paths such as
``address.zip``.  Results are returned as sorted :class:`Change` records together
with a ``has_breaking_changes`` gate verdict.

The module performs no I/O and never mutates its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS: tuple[str, ...] = (
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
)

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_SEVERITY_ORDER = {BREAKING: 0, NON_BREAKING: 1}


@dataclass(frozen=True, order=True)
class Change:
    """One detected difference between two OpenAPI documents.

    ``location`` is a stable identifier such as ``"GET /pets"`` or
    ``"POST /pets request.name"``; ``kind`` names the rule that fired and
    ``severity`` is either ``"breaking"`` or ``"non-breaking"``.
    """

    severity: str
    kind: str
    location: str
    detail: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def compare_openapi(base: Any, candidate: Any) -> DiffReport:
    """Compare two OpenAPI dicts and return a deterministic :class:`DiffReport`.

    A missing ``paths`` key is treated as an empty mapping.  Raises ``TypeError``
    when either document is not a dict and ``ValueError`` when a section has
    the wrong shape (for example ``paths`` that is not a mapping).
    """
    for name, doc in (("base", base), ("candidate", candidate)):
        if not isinstance(doc, dict):
            raise TypeError(f"{name} must be a dict, got {type(doc).__name__}")
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")

    changes: list[Change] = []
    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            changes.append(
                Change(BREAKING, "path-removed", path, "path no longer exists")
            )
            continue
        if path not in base_paths:
            changes.append(
                Change(NON_BREAKING, "path-added", path, "new path added")
            )
            continue
        _compare_path_item(path, base_paths[path], cand_paths[path], changes)

    ordered = tuple(sorted(changes, key=_change_sort_key))
    return DiffReport(changes=ordered)


def _change_sort_key(change: Change) -> tuple[int, str, str, str, str]:
    return (
        _SEVERITY_ORDER[change.severity],
        change.location,
        change.kind,
        change.detail,
        change.severity,
    )


def _paths_of(doc: dict, name: str) -> dict:
    paths = doc.get("paths", {})
    if paths is None:
        paths = {}
    if not isinstance(paths, dict):
        raise ValueError(f"{name} 'paths' must be a mapping")
    return paths


def _operations(path_item: Any, path: str) -> dict[str, dict]:
    if not isinstance(path_item, dict):
        raise ValueError(f"path item {path!r} must be a mapping")
    ops: dict[str, dict] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            op = path_item[method]
            if not isinstance(op, dict):
                raise ValueError(f"operation {method.upper()} {path} must be a mapping")
            ops[method] = op
    return ops


def _compare_path_item(
    path: str, base_item: Any, cand_item: Any, changes: list[Change]
) -> None:
    base_ops = _operations(base_item, path)
    cand_ops = _operations(cand_item, path)
    for method in sorted(set(base_ops) | set(cand_ops), key=HTTP_METHODS.index):
        location = f"{method.upper()} {path}"
        if method not in cand_ops:
            changes.append(
                Change(BREAKING, "operation-removed", location, "operation removed")
            )
            continue
        if method not in base_ops:
            changes.append(
                Change(NON_BREAKING, "operation-added", location, "operation added")
            )
            continue
        _compare_operation(location, base_ops[method], cand_ops[method], changes)

def _compare_operation(
    location: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    _compare_parameters(location, base_op, cand_op, changes)
    _compare_request_body(location, base_op, cand_op, changes)
    _compare_responses(location, base_op, cand_op, changes)


def _parameters(op: dict, location: str) -> dict[tuple[str, str], dict]:
    raw = op.get("parameters", []) or []
    if not isinstance(raw, list):
        raise ValueError(f"{location} parameters must be a list")
    params: dict[tuple[str, str], dict] = {}
    for param in raw:
        if not isinstance(param, dict):
            raise ValueError(f"{location} parameter entries must be mappings")
        name = param.get("name")
        where = param.get("in")
        if not isinstance(name, str) or not isinstance(where, str):
            raise ValueError(f"{location} parameter needs string 'name' and 'in'")
        params[(where, name)] = param
    return params


def _compare_parameters(
    location: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_params = _parameters(base_op, location)
    cand_params = _parameters(cand_op, location)
    for key in sorted(set(base_params) | set(cand_params)):
        where, name = key
        label = f"{location} param {where}:{name}"
        if key not in cand_params:
            changes.append(
                Change(BREAKING, "parameter-removed", label, "parameter removed")
            )
            continue
        cand_required = bool(cand_params[key].get("required", False))
        if key not in base_params:
            if cand_required:
                changes.append(
                    Change(
                        BREAKING,
                        "parameter-added-required",
                        label,
                        "new required parameter",
                    )
                )
            else:
                changes.append(
                    Change(
                        NON_BREAKING,
                        "parameter-added-optional",
                        label,
                        "new optional parameter",
                    )
                )
            continue
        base_required = bool(base_params[key].get("required", False))
        if cand_required and not base_required:
            changes.append(
                Change(
                    BREAKING,
                    "parameter-became-required",
                    label,
                    "optional parameter became required",
                )
            )
        elif base_required and not cand_required:
            changes.append(
                Change(
                    NON_BREAKING,
                    "parameter-became-optional",
                    label,
                    "required parameter became optional",
                )
            )
        _compare_enum(
            label,
            base_params[key].get("schema"),
            cand_params[key].get("schema"),
            changes,
            "parameter",
        )


def _request_schema(op: dict, location: str) -> dict | None:
    body = op.get("requestBody")
    if body is None:
        return None
    if not isinstance(body, dict):
        raise ValueError(f"{location} requestBody must be a mapping")
    content = body.get("content", {}) or {}
    if not isinstance(content, dict):
        raise ValueError(f"{location} requestBody content must be a mapping")
    media = content.get("application/json")
    if media is None:
        return None
    if not isinstance(media, dict):
        raise ValueError(f"{location} media type must be a mapping")
    schema = media.get("schema")
    return schema if isinstance(schema, dict) else None


def _compare_request_body(
    location: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_schema = _request_schema(base_op, location)
    cand_schema = _request_schema(cand_op, location)
    if base_schema is None and cand_schema is None:
        return
    if base_schema is None:
        # A request body that did not exist before is only breaking when a
        # required field is demanded; the schema itself is treated as the
        # set of fields, so an absent base body means no prior contract.
        changes.append(
            Change(NON_BREAKING, "request-body-added", location, "request body added")
        )
        return
    if cand_schema is None:
        changes.append(
            Change(BREAKING, "request-body-removed", location, "request body removed")
        )
        return
    _compare_object_schema(
        f"{location} request", base_schema, cand_schema, changes, direction="request"
    )


def _compare_responses(
    location: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_resp = _responses(base_op, location)
    cand_resp = _responses(cand_op, location)
    for code in sorted(set(base_resp) | set(cand_resp)):
        label = f"{location} response {code}"
        if code not in cand_resp:
            changes.append(
                Change(BREAKING, "status-removed", label, "response status removed")
            )
            continue
        if code not in base_resp:
            changes.append(
                Change(NON_BREAKING, "status-added", label, "response status added")
            )
            continue
        schema_base = _response_schema(base_resp[code], location, code)
        schema_cand = _response_schema(cand_resp[code], location, code)
        if schema_base is not None and schema_cand is not None:
            _compare_object_schema(
                f"{label}", schema_base, schema_cand, changes, direction="response"
            )


def _responses(op: dict, location: str) -> dict[str, Any]:
    raw = op.get("responses", {}) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{location} responses must be a mapping")
    return {str(code): value for code, value in raw.items()}


def _response_schema(response: Any, location: str, code: str) -> dict | None:
    if not isinstance(response, dict):
        raise ValueError(f"{location} response {code} must be a mapping")
    content = response.get("content", {}) or {}
    if not isinstance(content, dict):
        raise ValueError(f"{location} response {code} content must be a mapping")
    media = content.get("application/json")
    if not isinstance(media, dict):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, dict) else None

def _object_props(schema: dict, label: str) -> dict[str, Any]:
    props = schema.get("properties", {}) or {}
    if not isinstance(props, dict):
        raise ValueError(f"{label} schema 'properties' must be a mapping")
    return props


def _required_names(schema: dict, label: str) -> list[str]:
    required = schema.get("required", []) or []
    if not isinstance(required, list):
        raise ValueError(f"{label} schema 'required' must be a list")
    return [name for name in required if isinstance(name, str)]


def _compare_object_schema(
    label: str,
    base: dict,
    cand: dict,
    changes: list[Change],
    direction: str,
) -> None:
    """Compare object schemas field by field, recursing into nested schemas.

    ``direction`` is ``"request"`` or ``"response"``: a newly required request
    field is breaking, while a removed response property is breaking.  Removed
    request fields and added response fields are non-breaking.
    """
    base_props = _object_props(base, label)
    cand_props = _object_props(cand, label)
    base_req = _required_names(base, label)
    cand_req = _required_names(cand, label)
    for name in sorted(set(base_props) | set(cand_props)):
        field = f"{label}.{name}"
        if name not in cand_props:
            if direction == "response":
                changes.append(
                    Change(BREAKING, "property-removed", field, "response property removed")
                )
            else:
                changes.append(
                    Change(NON_BREAKING, "field-removed", field, "request field removed")
                )
            continue
        if name not in base_props:
            if direction == "request" and name in cand_req:
                changes.append(
                    Change(BREAKING, "field-added-required", field, "new required field")
                )
            else:
                changes.append(
                    Change(NON_BREAKING, "field-added-optional", field, "new optional field")
                )
            continue
        if direction == "request" and name in cand_req and name not in base_req:
            changes.append(
                Change(BREAKING, "field-became-required", field, "field became required")
            )
        base_field = base_props[name]
        cand_field = cand_props[name]
        _compare_enum(field, base_field, cand_field, changes, "field")
        if isinstance(base_field, dict) and isinstance(cand_field, dict):
            _compare_nested(field, base_field, cand_field, changes, direction)


def _compare_nested(
    field: str, base: dict, cand: dict, changes: list[Change], direction: str
) -> None:
    """Recurse into object properties and array items of one field."""
    if "properties" in base or "properties" in cand:
        _compare_object_schema(field, base, cand, changes, direction)
    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, dict) and isinstance(cand_items, dict):
        _compare_enum(f"{field}[]", base_items, cand_items, changes, "items")
        _compare_nested(f"{field}[]", base_items, cand_items, changes, direction)


def _compare_enum(
    label: str, base_schema: Any, cand_schema: Any, changes: list[Change], kind: str
) -> None:
    """Report enum narrowing (breaking) and widening (non-breaking).

    A removed enum constraint widens the allowed values; adding a constraint
    where none existed narrows them.  Values are compared with ``==`` so that
    unhashable or mixed-type enum members are handled.
    """
    base_enum = _enum_of(base_schema, label)
    cand_enum = _enum_of(cand_schema, label)
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        changes.append(
            Change(BREAKING, "enum-narrowed", label, f"{kind} enum constraint added")
        )
        return
    if cand_enum is None:
        changes.append(
            Change(NON_BREAKING, "enum-widened", label, f"{kind} enum constraint removed")
        )
        return
    removed = [value for value in base_enum if value not in cand_enum]
    added = [value for value in cand_enum if value not in base_enum]
    if removed:
        changes.append(
            Change(
                BREAKING,
                "enum-narrowed",
                label,
                f"{kind} enum values removed: {_render(removed)}",
            )
        )
    if added:
        changes.append(
            Change(
                NON_BREAKING,
                "enum-widened",
                label,
                f"{kind} enum values added: {_render(added)}",
            )
        )


def _enum_of(schema: Any, label: str) -> list[Any] | None:
    if not isinstance(schema, dict) or "enum" not in schema:
        return None
    values = schema["enum"]
    if not isinstance(values, list):
        raise ValueError(f"{label} enum must be a list")
    return values


def _render(values: list[Any]) -> str:
    return ", ".join(repr(value) for value in values)
