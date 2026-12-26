"""Compare two OpenAPI 3.x documents (supported subset) for breaking changes.

Supported subset: ``paths`` -> HTTP operations -> ``parameters`` (keyed by
``name`` and ``in``), ``requestBody`` and ``responses`` (keyed by status code)
with ``application/json`` schemas.  Schemas are walked recursively through
``properties``, ``items`` and ``enum``.  ``$ref`` values are treated as opaque
objects and are not resolved.

Classification:

* breaking: removed path or operation, removed response status, new required
  parameter, parameter that became required, new required request field,
  request field that became required, removed response property, narrowed
  enum (values removed, or an enum restriction added), request body that
  became required or was added as required.
* non-breaking: added path, operation, response status, optional parameter,
  optional request field, response property; removed request field or
  parameter; request body removed.

``compare_specs`` returns a :class:`DiffReport` whose ``changes`` are sorted
deterministically and whose ``has_breaking_changes`` property is the gate
verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_JSON = "application/json"


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate specs."""

    path: str
    method: str
    subject: str
    kind: str
    breaking: bool
    detail: str

    def sort_key(self) -> tuple[str, str, str, str, bool, str]:
        return (self.path, self.method, self.subject, self.kind, self.breaking, self.detail)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


def compare_specs(base: dict, candidate: dict) -> DiffReport:
    """Compare ``base`` and ``candidate`` OpenAPI documents.

    Raises ``TypeError`` for non-dict inputs and ``ValueError`` for documents
    that are not OpenAPI 3.x or contain malformed ``paths``/operations.
    """
    _check_document(base, "base")
    _check_document(candidate, "candidate")
    base_paths = _paths(base, "base")
    cand_paths = _paths(candidate, "candidate")
    changes: list[Change] = []

    for path in sorted(set(base_paths) - set(cand_paths)):
        changes.append(_change(path, "", "path", "path_removed", True, "endpoint removed"))
    for path in sorted(set(cand_paths) - set(base_paths)):
        changes.append(_change(path, "", "path", "path_added", False, "endpoint added"))

    for path in sorted(set(base_paths) & set(cand_paths)):
        base_ops = _operations(base_paths[path], path, "base")
        cand_ops = _operations(cand_paths[path], path, "candidate")
        for method in sorted(set(base_ops) - set(cand_ops)):
            changes.append(
                _change(path, method, "operation", "operation_removed", True, "operation removed")
            )
        for method in sorted(set(cand_ops) - set(base_ops)):
            changes.append(
                _change(path, method, "operation", "operation_added", False, "operation added")
            )
        for method in sorted(set(base_ops) & set(cand_ops)):
            _diff_operation(path, method, base_ops[method], cand_ops[method], changes)

    ordered = sorted(changes, key=Change.sort_key)
    return DiffReport(changes=tuple(ordered))


def _change(
    path: str, method: str, subject: str, kind: str, breaking: bool, detail: str
) -> Change:
    return Change(path=path, method=method, subject=subject, kind=kind, breaking=breaking, detail=detail)


def _check_document(doc: object, label: str) -> None:
    if not isinstance(doc, dict):
        raise TypeError(f"{label} document must be a dict")
    version = doc.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{label} document must declare an OpenAPI 3.x 'openapi' version")


def _paths(doc: dict, label: str) -> dict:
    paths = doc.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError(f"{label} 'paths' must be a mapping")
    return paths


def _operations(path_item: object, path: str, label: str) -> dict[str, dict]:
    if not isinstance(path_item, dict):
        raise ValueError(f"{label} path item {path!r} must be a mapping")
    ops: dict[str, dict] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            op = path_item[method]
            if not isinstance(op, dict):
                raise ValueError(f"{label} operation {method.upper()} {path} must be a mapping")
            ops[method] = op
    return ops


def _diff_operation(
    path: str, method: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    _diff_parameters(path, method, base_op, cand_op, changes)
    _diff_request_body(path, method, base_op, cand_op, changes)
    _diff_responses(path, method, base_op, cand_op, changes)


def _param_map(op: dict, path: str, method: str) -> dict[tuple[str, str], dict]:
    params = op.get("parameters", [])
    if not isinstance(params, list):
        raise ValueError(f"parameters of {method.upper()} {path} must be a list")
    result: dict[tuple[str, str], dict] = {}
    for param in params:
        if not isinstance(param, dict) or "name" not in param or "in" not in param:
            raise ValueError(f"malformed parameter in {method.upper()} {path}")
        result[(str(param["in"]), str(param["name"]))] = param
    return result


def _diff_parameters(
    path: str, method: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_params = _param_map(base_op, path, method)
    cand_params = _param_map(cand_op, path, method)
    for key in sorted(set(base_params) - set(cand_params)):
        subject = f"parameter {key[0]}:{key[1]}"
        breaking = bool(base_params[key].get("required", False))
        changes.append(_change(path, method, subject, "parameter_removed", breaking,
                               "required parameter removed" if breaking else "optional parameter removed"))
    for key in sorted(set(cand_params) - set(base_params)):
        subject = f"parameter {key[0]}:{key[1]}"
        breaking = bool(cand_params[key].get("required", False))
        changes.append(_change(path, method, subject, "parameter_added", breaking,
                               "new required parameter" if breaking else "new optional parameter"))
    for key in sorted(set(base_params) & set(cand_params)):
        was = bool(base_params[key].get("required", False))
        now = bool(cand_params[key].get("required", False))
        if was != now:
            subject = f"parameter {key[0]}:{key[1]}"
            if now:
                changes.append(_change(path, method, subject, "parameter_required", True,
                                       "parameter became required"))
            else:
                changes.append(_change(path, method, subject, "parameter_optional", False,
                                       "parameter became optional"))


def _json_schema(container: object) -> dict | None:
    if not isinstance(container, dict):
        return None
    content = container.get("content")
    if not isinstance(content, dict):
        return None
    media = content.get(_JSON)
    if not isinstance(media, dict):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, dict) else None


def _diff_request_body(
    path: str, method: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_body = base_op.get("requestBody")
    cand_body = cand_op.get("requestBody")
    if base_body is None and cand_body is None:
        return
    if base_body is None:
        required = bool(isinstance(cand_body, dict) and cand_body.get("required", False))
        changes.append(_change(path, method, "requestBody", "request_body_added", required,
                               "required request body added" if required else "optional request body added"))
        _diff_schema(path, method, "request", _json_schema(cand_body) or {}, None, changes, direction="request")
        return
    if cand_body is None:
        changes.append(_change(path, method, "requestBody", "request_body_removed", False,
                               "request body removed"))
        return
    base_req = bool(isinstance(base_body, dict) and base_body.get("required", False))
    cand_req = bool(isinstance(cand_body, dict) and cand_body.get("required", False))
    if cand_req and not base_req:
        changes.append(_change(path, method, "requestBody", "request_body_required", True,
                               "request body became required"))
    elif base_req and not cand_req:
        changes.append(_change(path, method, "requestBody", "request_body_optional", False,
                               "request body became optional"))
    _diff_schema(path, method, "request", _json_schema(cand_body), _json_schema(base_body),
                 changes, direction="request")


def _diff_responses(
    path: str, method: str, base_op: dict, cand_op: dict, changes: list[Change]
) -> None:
    base_resp = _responses(base_op, path, method)
    cand_resp = _responses(cand_op, path, method)
    for status in sorted(set(base_resp) - set(cand_resp)):
        changes.append(_change(path, method, f"response {status}", "response_removed", True,
                               f"response {status} removed"))
    for status in sorted(set(cand_resp) - set(base_resp)):
        changes.append(_change(path, method, f"response {status}", "response_added", False,
                               f"response {status} added"))
    for status in sorted(set(base_resp) & set(cand_resp)):
        _diff_schema(path, method, f"response {status}", _json_schema(cand_resp[status]),
                     _json_schema(base_resp[status]), changes, direction="response")


def _responses(op: dict, path: str, method: str) -> dict[str, dict]:
    responses = op.get("responses", {})
    if not isinstance(responses, dict):
        raise ValueError(f"responses of {method.upper()} {path} must be a mapping")
    return {str(status): resp for status, resp in responses.items()}


def _diff_schema(
    path: str,
    method: str,
    label: str,
    cand_schema: dict | None,
    base_schema: dict | None,
    changes: list[Change],
    direction: str,
) -> None:
    _walk_schema(
        path, method, label, cand_schema or {}, base_schema or {}, changes, direction
    )


def _walk_schema(
    path: str,
    method: str,
    subject: str,
    cand: dict,
    base: dict,
    changes: list[Change],
    direction: str,
) -> None:
    base_props = _properties(base, path, method)
    cand_props = _properties(cand, path, method)
    base_req = _required(base, path, method)
    cand_req = _required(cand, path, method)

    for name in sorted(set(base_props) - set(cand_props)):
        field = f"{subject}.{name}"
        if direction == "response":
            changes.append(_change(path, method, field, "response_property_removed", True,
                                   f"response property {name} removed"))
        else:
            changes.append(_change(path, method, field, "request_field_removed", False,
                                   f"request field {name} removed"))
    for name in sorted(set(cand_props) - set(base_props)):
        field = f"{subject}.{name}"
        if direction == "request" and name in cand_req:
            changes.append(_change(path, method, field, "request_field_required_added", True,
                                   f"new required request field {name}"))
        elif direction == "response":
            changes.append(_change(path, method, field, "response_property_added", False,
                                   f"response property {name} added"))
        else:
            changes.append(_change(path, method, field, "request_field_added", False,
                                   f"new optional request field {name}"))

    for name in sorted(set(base_props) & set(cand_props)):
        field = f"{subject}.{name}"
        was = name in base_req
        now = name in cand_req
        if direction == "request" and now and not was:
            changes.append(_change(path, method, field, "request_field_required", True,
                                   f"request field {name} became required"))
        elif direction == "request" and was and not now:
            changes.append(_change(path, method, field, "request_field_optional", False,
                                   f"request field {name} became optional"))
        _walk_schema(path, method, field, cand_props[name], base_props[name],
                     changes, direction)

    _diff_enum(path, method, subject, cand, base, changes)

    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, dict) and isinstance(cand_items, dict):
        _walk_schema(path, method, f"{subject}[]", cand_items, base_items, changes, direction)


def _properties(schema: dict, path: str, method: str) -> dict[str, dict]:
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        raise ValueError(f"properties of {method.upper()} {path} must be a mapping")
    for name, value in props.items():
        if not isinstance(value, dict):
            raise ValueError(f"property {name!r} of {method.upper()} {path} must be a mapping")
    return props


def _required(schema: dict, path: str, method: str) -> set[str]:
    req = schema.get("required", [])
    if not isinstance(req, list) or not all(isinstance(item, str) for item in req):
        raise ValueError(f"required of {method.upper()} {path} must be a list of strings")
    return set(req)


def _diff_enum(
    path: str, method: str, subject: str, cand: dict, base: dict, changes: list[Change]
) -> None:
    base_enum = _enum_values(base, path, method)
    cand_enum = _enum_values(cand, path, method)
    if base_enum is None and cand_enum is None:
        return
    if base_enum is None:
        changes.append(_change(path, method, subject, "enum_narrowed", True,
                               "enum restriction added"))
        return
    if cand_enum is None:
        changes.append(_change(path, method, subject, "enum_widened", False,
                               "enum restriction removed"))
        return
    removed = [value for value in base_enum if value not in cand_enum]
    added = [value for value in cand_enum if value not in base_enum]
    if removed:
        changes.append(_change(path, method, subject, "enum_narrowed", True,
                               f"enum values removed: {_render(removed)}"))
    if added:
        changes.append(_change(path, method, subject, "enum_widened", False,
                               f"enum values added: {_render(added)}"))


def _enum_values(schema: dict, path: str, method: str) -> list | None:
    if "enum" not in schema:
        return None
    values = schema["enum"]
    if not isinstance(values, list):
        raise ValueError(f"enum of {method.upper()} {path} must be a list")
    return values


def _render(values: list) -> str:
    return ", ".join(sorted(repr(value) for value in values))
