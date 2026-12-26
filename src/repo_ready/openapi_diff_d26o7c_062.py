"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator understands the subset of OpenAPI that describes paths,
HTTP operations, parameters, JSON request/response schemas and status codes.
It reports change records sorted deterministically and a boolean
``has_breaking_changes`` gate verdict.

Breaking (examples):
  * a path or HTTP method present in base but absent in candidate;
  * a response status code removed from an operation;
  * a parameter or request-body field that becomes required;
  * a new required parameter;
  * an enum that loses values;
  * a response property that is removed;
  * a schema type change.

Non-breaking (examples):
  * a new path, method, status code or optional parameter;
  * a new optional request field or response property.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_MAX_DEPTH = 64


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate specs.

    ``location`` is a stable, human-readable pointer such as
    ``GET /pets/{id} parameter limit`` or ``POST /pets requestBody.name``.
    """

    severity: str
    kind: str
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.location, self.kind, self.severity, self.message)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[Change, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.breaking)

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if not c.breaking)


def compare_specs(base: Any, candidate: Any) -> DiffResult:
    """Compare ``base`` and ``candidate`` OpenAPI dicts.

    Both arguments must be mappings with a ``paths`` mapping (an empty
    ``paths`` mapping is valid). Raises ``TypeError`` for non-mapping input
    and ``ValueError`` when ``paths`` is missing or malformed.
    """
    base_paths = _paths_of(base, "base")
    candidate_paths = _paths_of(candidate, "candidate")
    changes: list[Change] = []

    for path in sorted(set(base_paths) | set(candidate_paths)):
        if path not in candidate_paths:
            changes.append(
                Change(BREAKING, "path-removed", path, f"path {path} was removed")
            )
            continue
        if path not in base_paths:
            changes.append(
                Change(NON_BREAKING, "path-added", path, f"path {path} was added")
            )
            continue
        _compare_path_item(path, base_paths[path], candidate_paths[path], changes)

    ordered = tuple(sorted(changes, key=Change.sort_key))
    return DiffResult(
        changes=ordered,
        has_breaking_changes=any(c.breaking for c in ordered),
    )


def _paths_of(spec: Any, label: str) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise TypeError(f"{label} spec must be a mapping, got {type(spec).__name__}")
    paths = spec.get("paths")
    if paths is None:
        raise ValueError(f"{label} spec is missing 'paths'")
    if not isinstance(paths, dict):
        raise ValueError(f"{label} spec 'paths' must be a mapping")
    for key in paths:
        if not isinstance(key, str) or not key.startswith("/"):
            raise ValueError(f"{label} path {key!r} must be a string starting with '/'")
    return paths


def _compare_path_item(
    path: str, base_item: Any, cand_item: Any, changes: list[Change]
) -> None:
    if not isinstance(base_item, dict) or not isinstance(cand_item, dict):
        raise ValueError(f"path item {path} must be a mapping")
    base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
    cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}

    for method in sorted(set(base_ops) | set(cand_ops)):
        label = f"{method.upper()} {path}"
        if method not in cand_ops:
            changes.append(
                Change(BREAKING, "operation-removed", label, f"{label} was removed")
            )
            continue
        if method not in base_ops:
            changes.append(
                Change(NON_BREAKING, "operation-added", label, f"{label} was added")
            )
            continue
        _compare_operation(label, base_ops[method], cand_ops[method], changes)


def _compare_operation(
    label: str, base_op: Any, cand_op: Any, changes: list[Change]
) -> None:
    if not isinstance(base_op, dict) or not isinstance(cand_op, dict):
        raise ValueError(f"operation {label} must be a mapping")
    _compare_parameters(label, base_op, cand_op, changes)
    _compare_request_body(label, base_op, cand_op, changes)
    _compare_responses(label, base_op, cand_op, changes)


def _parameter_map(op: dict[str, Any], label: str) -> dict[tuple[str, str], dict]:
    params = op.get("parameters", [])
    if not isinstance(params, list):
        raise ValueError(f"{label} parameters must be a list")
    result: dict[tuple[str, str], dict] = {}
    for param in params:
        if not isinstance(param, dict):
            raise ValueError(f"{label} parameter entries must be mappings")
        name = param.get("name")
        location = param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{label} parameter needs string 'name' and 'in'")
        result[(location, name)] = param
    return result


def _compare_parameters(
    label: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_params = _parameter_map(base_op, label)
    cand_params = _parameter_map(cand_op, label)

    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        where = f"{label} parameter {name} ({location})"
        base_p = base_params.get(key)
        cand_p = cand_params.get(key)
        if cand_p is None:
            changes.append(
                Change(BREAKING, "parameter-removed", where, f"{where} was removed")
            )
            continue
        if base_p is None:
            if bool(cand_p.get("required", False)):
                changes.append(
                    Change(
                        BREAKING,
                        "parameter-added-required",
                        where,
                        f"{where} was added as required",
                    )
                )
            else:
                changes.append(
                    Change(
                        NON_BREAKING,
                        "parameter-added-optional",
                        where,
                        f"{where} was added as optional",
                    )
                )
            continue
        was_required = bool(base_p.get("required", False))
        now_required = bool(cand_p.get("required", False))
        if not was_required and now_required:
            changes.append(
                Change(
                    BREAKING,
                    "parameter-became-required",
                    where,
                    f"{where} became required",
                )
            )
        elif was_required and not now_required:
            changes.append(
                Change(
                    NON_BREAKING,
                    "parameter-became-optional",
                    where,
                    f"{where} became optional",
                )
            )
        _compare_schema(
            where, base_p.get("schema"), cand_p.get("schema"), changes, 0, "request"
        )


def _compare_request_body(
    label: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_body = base_op.get("requestBody")
    cand_body = cand_op.get("requestBody")
    if base_body is None and cand_body is None:
        return
    where = f"{label} requestBody"
    if cand_body is None:
        changes.append(
            Change(
                NON_BREAKING,
                "request-body-removed",
                where,
                f"{where} was removed",
            )
        )
        return
    if base_body is None:
        required = bool(_as_dict(cand_body, where).get("required", False))
        if required:
            changes.append(
                Change(
                    BREAKING,
                    "request-body-added-required",
                    where,
                    f"{where} was added as required",
                )
            )
        else:
            changes.append(
                Change(
                    NON_BREAKING,
                    "request-body-added-optional",
                    where,
                    f"{where} was added as optional",
                )
            )
        return
    base_b = _as_dict(base_body, where)
    cand_b = _as_dict(cand_body, where)
    if not bool(base_b.get("required", False)) and bool(
        cand_b.get("required", False)
    ):
        changes.append(
            Change(
                BREAKING,
                "request-body-became-required",
                where,
                f"{where} became required",
            )
        )
    _compare_schema(
        where,
        _json_schema(base_b, where),
        _json_schema(cand_b, where),
        changes,
        0,
        "request",
    )


def _compare_responses(
    label: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_resp = _as_dict(base_op.get("responses", {}), f"{label} responses")
    cand_resp = _as_dict(cand_op.get("responses", {}), f"{label} responses")
    for status in sorted(set(base_resp) | set(cand_resp)):
        where = f"{label} response {status}"
        if status not in cand_resp:
            changes.append(
                Change(
                    BREAKING,
                    "response-status-removed",
                    where,
                    f"{where} was removed",
                )
            )
            continue
        if status not in base_resp:
            changes.append(
                Change(
                    NON_BREAKING,
                    "response-status-added",
                    where,
                    f"{where} was added",
                )
            )
            continue
        base_r = _as_dict(base_resp[status], where)
        cand_r = _as_dict(cand_resp[status], where)
        _compare_schema(
            where,
            _json_schema(base_r, where),
            _json_schema(cand_r, where),
            changes,
            0,
            "response",
        )



def _as_dict(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping")
    return value


def _json_schema(holder: dict[str, Any], where: str) -> Any:
    """Return the application/json schema of a body or response, if any."""
    content = holder.get("content")
    if content is None:
        return None
    content = _as_dict(content, f"{where} content")
    media = content.get("application/json")
    if media is None:
        return None
    return _as_dict(media, f"{where} application/json").get("schema")


def _required_set(schema: dict[str, Any], where: str) -> set[str]:
    required = schema.get("required", [])
    if not isinstance(required, list):
        raise ValueError(f"{where} 'required' must be a list")
    return {name for name in required if isinstance(name, str)}


def _compare_schema(
    where: str,
    base_schema: Any,
    cand_schema: Any,
    changes: list[Change],
    depth: int,
    direction: str,
) -> None:
    """Diff two schemas recursively.

    ``direction`` is ``"request"`` (client sends data: new required fields
    break callers) or ``"response"`` (client reads data: removed properties
    break callers). Type changes and narrowed enums break in both directions.
    """
    if base_schema is None or cand_schema is None:
        return
    if depth > _MAX_DEPTH:
        raise ValueError(f"schema nesting exceeds {_MAX_DEPTH} levels at {where}")
    base_s = _as_dict(base_schema, f"{where} schema")
    cand_s = _as_dict(cand_schema, f"{where} schema")

    base_type = base_s.get("type")
    cand_type = cand_s.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        changes.append(
            Change(
                BREAKING,
                "type-changed",
                where,
                f"{where} type changed from {base_type} to {cand_type}",
            )
        )

    base_enum = base_s.get("enum")
    cand_enum = cand_s.get("enum")
    if isinstance(base_enum, list) and isinstance(cand_enum, list):
        removed = sorted(
            (repr(value) for value in base_enum if value not in cand_enum)
        )
        if removed:
            changes.append(
                Change(
                    BREAKING,
                    "enum-narrowed",
                    where,
                    f"{where} enum lost values {', '.join(removed)}",
                )
            )

    base_props = _as_dict(base_s.get("properties", {}), f"{where} properties")
    cand_props = _as_dict(cand_s.get("properties", {}), f"{where} properties")
    base_req = _required_set(base_s, where)
    cand_req = _required_set(cand_s, where)

    for name in sorted(set(base_props) | set(cand_props)):
        field = f"{where}.{name}"
        if name not in cand_props:
            if direction == "response":
                changes.append(
                    Change(
                        BREAKING,
                        "property-removed",
                        field,
                        f"{field} was removed from the response",
                    )
                )
            else:
                changes.append(
                    Change(
                        NON_BREAKING,
                        "field-removed",
                        field,
                        f"{field} was removed from the request",
                    )
                )
            continue
        if name not in base_props:
            if direction == "request" and name in cand_req:
                changes.append(
                    Change(
                        BREAKING,
                        "field-added-required",
                        field,
                        f"{field} was added as required",
                    )
                )
            else:
                changes.append(
                    Change(
                        NON_BREAKING,
                        "field-added-optional",
                        field,
                        f"{field} was added as optional",
                    )
                )
            continue
        if direction == "request" and name not in base_req and name in cand_req:
            changes.append(
                Change(
                    BREAKING,
                    "field-became-required",
                    field,
                    f"{field} became required",
                )
            )
        _compare_schema(
            field,
            base_props[name],
            cand_props[name],
            changes,
            depth + 1,
            direction,
        )

    if "items" in base_s and "items" in cand_s:
        _compare_schema(
            f"{where}[]",
            base_s["items"],
            cand_s["items"],
            changes,
            depth + 1,
            direction,
        )
