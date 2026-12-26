"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

Only a subset of OpenAPI is understood: ``paths`` -> HTTP method operations,
operation ``parameters`` (``in``/``name``/``required``), ``requestBody`` JSON
schemas, and ``responses`` keyed by status code with JSON schemas.  Schemas
are compared recursively through ``properties``, ``items``, and ``enum``.

Classification rules (base -> candidate):

* removed path, removed method, or removed response status: breaking
* new required parameter, or existing parameter made required: breaking
* new required request-body field, or optional request field made required:
  breaking
* removed request-body field that was present in the base: non-breaking
  (clients still send it; servers may ignore it), but reported as a change
* removed response property: breaking
* enum narrowed (a base value is missing from the candidate): breaking
* additive optional fields, parameters, paths, methods, statuses: non-breaking

``compare_openapi`` returns a :class:`DiffReport` whose changes are sorted by
``(path, method, location, kind, detail)`` so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = (
    "get",
    "put",
    "post",
    "delete",
    "options",
    "head",
    "patch",
    "trace",
)


@dataclass(frozen=True, order=True)
class Change:
    """One detected difference between base and candidate specs."""

    path: str
    method: str
    location: str
    kind: str
    severity: str
    detail: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the overall breaking-change gate verdict."""

    changes: tuple[Change, ...] = ()
    has_breaking_changes: bool = False

    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI spec dicts and return a :class:`DiffReport`.

    Raises ``TypeError`` when a spec or a nested section has the wrong type,
    and ``ValueError`` when ``paths`` or ``openapi`` version is missing or
    the spec does not look like OpenAPI 3.x.
    """
    _check_spec(base, "base")
    _check_spec(candidate, "candidate")

    changes: list[Change] = []
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")

    for path in sorted(set(base_paths) | set(cand_paths)):
        if path not in cand_paths:
            changes.append(_change(path, "", "path", "removed-path", BREAKING,
                                   "path removed"))
            continue
        if path not in base_paths:
            changes.append(_change(path, "", "path", "added-path", NON_BREAKING,
                                   "path added"))
            continue
        _compare_path_item(path, base_paths[path], cand_paths[path], changes)

    ordered = tuple(sorted(changes))
    has_breaking = any(c.severity == BREAKING for c in ordered)
    return DiffReport(changes=ordered, has_breaking_changes=has_breaking)


def _check_spec(spec: object, label: str) -> None:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping")
    version = spec.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{label} spec must declare an OpenAPI 3.x 'openapi' version")
    if "paths" not in spec:
        raise ValueError(f"{label} spec is missing 'paths'")


def _paths_of(spec: Mapping, label: str) -> Mapping:
    paths = spec["paths"]
    if not isinstance(paths, Mapping):
        raise TypeError(f"{label} 'paths' must be a mapping")
    return paths


def _mapping(value: object, where: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping")
    return value


def _change(
    path: str, method: str, location: str, kind: str, severity: str, detail: str
) -> Change:
    return Change(path, method, location, kind, severity, detail)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _compare_path_item(
    path: str, base_item: object, cand_item: object, changes: list[Change]
) -> None:
    base_ops = _mapping(base_item, f"path '{path}'")
    cand_ops = _mapping(cand_item, f"path '{path}'")
    for method in HTTP_METHODS:
        in_base = method in base_ops
        in_cand = method in cand_ops
        if in_base and not in_cand:
            changes.append(_change(path, method, "operation", "removed-operation",
                                   BREAKING, f"{method.upper()} removed"))
        elif in_cand and not in_base:
            changes.append(_change(path, method, "operation", "added-operation",
                                   NON_BREAKING, f"{method.upper()} added"))
        elif in_base and in_cand:
            _compare_operation(path, method, base_ops[method], cand_ops[method], changes)


def _compare_operation(
    path: str, method: str, base_op: object, cand_op: object, changes: list[Change]
) -> None:
    base_op = _mapping(base_op, f"operation {method.upper()} {path}")
    cand_op = _mapping(cand_op, f"operation {method.upper()} {path}")
    _compare_parameters(path, method, base_op, cand_op, changes)
    _compare_request_body(path, method, base_op, cand_op, changes)
    _compare_responses(path, method, base_op, cand_op, changes)


def _parameter_index(op: Mapping, where: str) -> dict:
    params = op.get("parameters") or []
    if not isinstance(params, (list, tuple)):
        raise TypeError(f"{where} parameters must be a list")
    index: dict = {}
    for param in params:
        param = _mapping(param, f"{where} parameter")
        name = param.get("name")
        location = param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(f"{where} parameter needs string 'name' and 'in'")
        index[(location, name)] = bool(param.get("required", False))
    return index


def _compare_parameters(
    path: str, method: str, base_op: Mapping, cand_op: Mapping, changes: list[Change]
) -> None:
    base_params = _parameter_index(base_op, f"{method.upper()} {path}")
    cand_params = _parameter_index(cand_op, f"{method.upper()} {path}")
    for key in sorted(set(base_params) | set(cand_params)):
        location = f"parameters[{key[0]}:{key[1]}]"
        if key not in cand_params:
            changes.append(_change(path, method, location, "removed-parameter",
                                   NON_BREAKING, "parameter removed"))
        elif key not in base_params:
            if cand_params[key]:
                changes.append(_change(path, method, location, "new-required-parameter",
                                       BREAKING, "new required parameter"))
            else:
                changes.append(_change(path, method, location, "added-optional-parameter",
                                       NON_BREAKING, "optional parameter added"))
        elif cand_params[key] and not base_params[key]:
            changes.append(_change(path, method, location, "parameter-now-required",
                                   BREAKING, "parameter became required"))
        elif base_params[key] and not cand_params[key]:
            changes.append(_change(path, method, location, "parameter-now-optional",
                                   NON_BREAKING, "parameter became optional"))


def _json_schema(container: Mapping, where: str) -> Mapping:
    content = _mapping(container.get("content"), f"{where} content")
    media = _mapping(content.get("application/json"), f"{where} application/json")
    return _mapping(media.get("schema"), f"{where} schema")


def _compare_request_body(
    path: str, method: str, base_op: Mapping, cand_op: Mapping, changes: list[Change]
) -> None:
    base_body = _mapping(base_op.get("requestBody"), f"{method.upper()} {path} requestBody")
    cand_body = _mapping(cand_op.get("requestBody"), f"{method.upper()} {path} requestBody")
    if not base_body and not cand_body:
        return
    if not base_body:
        required = bool(cand_body.get("required", False))
        changes.append(_change(
            path, method, "requestBody",
            "new-required-request-body" if required else "added-request-body",
            BREAKING if required else NON_BREAKING,
            "request body added",
        ))
        return
    if not cand_body:
        changes.append(_change(path, method, "requestBody", "removed-request-body",
                               BREAKING, "request body removed"))
        return
    if cand_body.get("required") and not base_body.get("required"):
        changes.append(_change(path, method, "requestBody", "request-body-now-required",
                               BREAKING, "request body became required"))
    base_schema = _json_schema(base_body, f"{method.upper()} {path} requestBody")
    cand_schema = _json_schema(cand_body, f"{method.upper()} {path} requestBody")
    _compare_schema(path, method, "requestBody", base_schema, cand_schema,
                    "request", changes)


def _compare_responses(
    path: str, method: str, base_op: Mapping, cand_op: Mapping, changes: list[Change]
) -> None:
    base_resp = _mapping(base_op.get("responses"), f"{method.upper()} {path} responses")
    cand_resp = _mapping(cand_op.get("responses"), f"{method.upper()} {path} responses")
    for status in sorted(set(base_resp) | set(cand_resp), key=str):
        location = f"responses[{status}]"
        if status not in cand_resp:
            changes.append(_change(path, method, location, "removed-response",
                                   BREAKING, f"status {status} removed"))
        elif status not in base_resp:
            changes.append(_change(path, method, location, "added-response",
                                   NON_BREAKING, f"status {status} added"))
        else:
            base_schema = _json_schema(_mapping(base_resp[status], location), location)
            cand_schema = _json_schema(_mapping(cand_resp[status], location), location)
            _compare_schema(path, method, location, base_schema, cand_schema,
                            "response", changes)


def _required_set(schema: Mapping, where: str) -> set:
    required = schema.get("required") or []
    if not isinstance(required, (list, tuple)):
        raise TypeError(f"{where} 'required' must be a list")
    return set(required)


def _compare_schema(
    path: str,
    method: str,
    location: str,
    base_schema: Mapping,
    cand_schema: Mapping,
    direction: str,
    changes: list[Change],
) -> None:
    """Recursively compare two schemas.

    ``direction`` is ``"request"`` or ``"response"``; it decides whether a
    removed property is breaking (responses: clients may rely on it) and
    whether an added required property is breaking (requests: clients must
    now send it).
    """
    base_props = _mapping(base_schema.get("properties"), f"{location} properties")
    cand_props = _mapping(cand_schema.get("properties"), f"{location} properties")
    base_req = _required_set(base_schema, location)
    cand_req = _required_set(cand_schema, location)

    for name in sorted(set(base_props) | set(cand_props)):
        field_loc = _join(location, name)
        if name not in cand_props:
            if direction == "response":
                changes.append(_change(path, method, field_loc, "removed-response-property",
                                       BREAKING, f"property '{name}' removed"))
            else:
                changes.append(_change(path, method, field_loc, "removed-request-field",
                                       NON_BREAKING, f"request field '{name}' removed"))
        elif name not in base_props:
            if name in cand_req and direction == "request":
                changes.append(_change(path, method, field_loc, "new-required-field",
                                       BREAKING, f"new required request field '{name}'"))
            else:
                changes.append(_change(path, method, field_loc, "added-optional-field",
                                       NON_BREAKING, f"optional field '{name}' added"))
        else:
            if direction == "request" and name in cand_req and name not in base_req:
                changes.append(_change(path, method, field_loc, "request-field-now-required",
                                       BREAKING, f"request field '{name}' became required"))
            _compare_schema(path, method, field_loc, _mapping(base_props[name], field_loc),
                            _mapping(cand_props[name], field_loc), direction, changes)

    base_items = base_schema.get("items")
    cand_items = cand_schema.get("items")
    if base_items is not None and cand_items is not None:
        _compare_schema(path, method, _join(location, "items"),
                        _mapping(base_items, f"{location} items"),
                        _mapping(cand_items, f"{location} items"), direction, changes)

    _compare_enum(path, method, location, base_schema, cand_schema, changes)


def _compare_enum(
    path: str, method: str, location: str,
    base_schema: Mapping, cand_schema: Mapping, changes: list[Change],
) -> None:
    base_enum = base_schema.get("enum")
    cand_enum = cand_schema.get("enum")
    if base_enum is None or cand_enum is None:
        return
    if not isinstance(base_enum, (list, tuple)) or not isinstance(cand_enum, (list, tuple)):
        raise TypeError(f"{location} enum must be a list")
    removed = [v for v in base_enum if v not in cand_enum]
    added = [v for v in cand_enum if v not in base_enum]
    if removed:
        changes.append(_change(path, method, location, "enum-narrowed", BREAKING,
                               f"enum values removed: {removed!r}"))
    if added:
        changes.append(_change(path, method, location, "enum-widened", NON_BREAKING,
                               f"enum values added: {added!r}"))
