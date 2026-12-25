"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator works on plain dicts (parsed OpenAPI documents).  It walks
``paths`` -> HTTP methods and reports:

* removed paths and removed operations (breaking);
* newly added or newly required parameters (required ones are breaking);
* request body schema changes: newly required fields, removed fields, narrowed
  enums and type changes (breaking); additive optional fields (non-breaking);
* response status codes removed (breaking) or added (non-breaking), and removed
  response schema properties (breaking).

Schemas are compared recursively through ``properties`` and ``items``.
Results are :class:`Change` records sorted by ``(path, method, location,
kind, detail)`` so output is deterministic.  ``has_breaking_changes`` is the
gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"


@dataclass(frozen=True)
class Change:
    """One classified difference between base and candidate specs."""

    severity: str
    kind: str
    path: str
    method: str
    location: str
    detail: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method, self.location, self.kind, self.detail)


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

    @property
    def non_breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if not change.breaking)


def _require_mapping(value: object, where: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _opt_mapping(value: object, where: str) -> Mapping:
    if value is None:
        return {}
    return _require_mapping(value, where)


def _spec_paths(spec: Mapping, label: str) -> Mapping:
    _require_mapping(spec, label)
    return _opt_mapping(spec.get("paths"), f"{label}.paths")


def _operations(path_item: Mapping, path: str) -> dict[str, Mapping]:
    ops: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in path_item:
            ops[method] = _require_mapping(
                path_item[method], f"operation {method.upper()} {path}"
            )
    return ops


def _parameters(operation: Mapping, path: str, method: str) -> dict[tuple[str, str], Mapping]:
    params: dict[tuple[str, str], Mapping] = {}
    raw = operation.get("parameters") or []
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"parameters of {method.upper()} {path} must be a list")
    for item in raw:
        param = _require_mapping(item, f"parameter of {method.upper()} {path}")
        name = param.get("name")
        location = param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise ValueError(
                f"parameter of {method.upper()} {path} needs string name and in"
            )
        params[(location, name)] = param
    return params


def _request_schema(operation: Mapping) -> Mapping | None:
    body = _opt_mapping(operation.get("requestBody"), "requestBody")
    content = _opt_mapping(body.get("content"), "requestBody.content")
    for media in sorted(content):
        schema = _opt_mapping(
            _require_mapping(content[media], "media type").get("schema"), "schema"
        )
        if schema:
            return schema
    return None


def _response_schemas(operation: Mapping) -> dict[str, Mapping]:
    responses = _opt_mapping(operation.get("responses"), "responses")
    result: dict[str, Mapping] = {}
    for status in responses:
        response = _require_mapping(responses[status], f"response {status}")
        content = _opt_mapping(response.get("content"), "response.content")
        schema: Mapping = {}
        for media in sorted(content):
            media_schema = _opt_mapping(
                _require_mapping(content[media], "media type").get("schema"), "schema"
            )
            if media_schema:
                schema = media_schema
                break
        result[str(status)] = schema
    return result


def _schema_fields(schema: Mapping) -> dict[str, Mapping]:
    props = _opt_mapping(schema.get("properties"), "schema.properties")
    return {str(name): _require_mapping(p, f"property {name}") for name, p in props.items()}


def _enum_set(schema: Mapping) -> frozenset | None:
    enum = schema.get("enum")
    if enum is None:
        return None
    if not isinstance(enum, (list, tuple)):
        raise TypeError("enum must be a list")
    return frozenset(repr(value) for value in enum)


def _required_set(schema: Mapping) -> frozenset[str]:
    req = schema.get("required") or []
    if not isinstance(req, (list, tuple)):
        raise TypeError("required must be a list")
    return frozenset(str(name) for name in req)


def _compare_schema(
    base: Mapping,
    cand: Mapping,
    *,
    path: str,
    method: str,
    location: str,
    prefix: str,
    is_request: bool,
    out: list[Change],
) -> None:
    """Recursively diff two schemas.

    For request schemas, a new required field or a narrowed enum is breaking
    and an added optional field is not.  For response schemas, a removed
    property is breaking; added properties are not.
    """
    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        out.append(
            Change(
                BREAKING,
                "type-changed",
                path,
                method,
                location,
                f"{prefix}: type {base_type!r} -> {cand_type!r}",
            )
        )

    base_enum = _enum_set(base)
    cand_enum = _enum_set(cand)
    if base_enum is not None and cand_enum is not None:
        removed = base_enum - cand_enum
        if removed:
            out.append(
                Change(
                    BREAKING,
                    "enum-narrowed",
                    path,
                    method,
                    location,
                    f"{prefix}: removed enum values {sorted(removed)}",
                )
            )
        added = cand_enum - base_enum
        if added:
            out.append(
                Change(
                    NON_BREAKING,
                    "enum-widened",
                    path,
                    method,
                    location,
                    f"{prefix}: added enum values {sorted(added)}",
                )
            )

    base_fields = _schema_fields(base)
    cand_fields = _schema_fields(cand)
    base_req = _required_set(base)
    cand_req = _required_set(cand)

    for name in sorted(set(base_fields) - set(cand_fields)):
        out.append(
            Change(
                BREAKING,
                "field-removed",
                path,
                method,
                location,
                f"{prefix}.{name}: field removed",
            )
        )

    for name in sorted(set(cand_fields) - set(base_fields)):
        newly_required = name in cand_req
        if is_request and newly_required:
            severity, kind = BREAKING, "field-required-added"
        else:
            severity, kind = NON_BREAKING, "field-added"
        out.append(
            Change(
                severity,
                kind,
                path,
                method,
                location,
                f"{prefix}.{name}: field added",
            )
        )

    for name in sorted(set(base_fields) & set(cand_fields)):
        child_prefix = f"{prefix}.{name}"
        if is_request and name in cand_req and name not in base_req:
            out.append(
                Change(
                    BREAKING,
                    "field-required-added",
                    path,
                    method,
                    location,
                    f"{child_prefix}: became required",
                )
            )
        _compare_schema(
            base_fields[name],
            cand_fields[name],
            path=path,
            method=method,
            location=location,
            prefix=child_prefix,
            is_request=is_request,
            out=out,
        )

    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        _compare_schema(
            base_items,
            cand_items,
            path=path,
            method=method,
            location=location,
            prefix=f"{prefix}[]",
            is_request=is_request,
            out=out,
        )


def _compare_parameters(
    base: Mapping,
    cand: Mapping,
    *,
    path: str,
    method: str,
    out: list[Change],
) -> None:
    base_params = _parameters(base, path, method)
    cand_params = _parameters(cand, path, method)

    for location, name in sorted(set(base_params) - set(cand_params)):
        out.append(
            Change(
                BREAKING,
                "parameter-removed",
                path,
                method,
                location,
                f"{name}: parameter removed",
            )
        )

    for location, name in sorted(set(cand_params) - set(base_params)):
        required = cand_params[(location, name)].get("required") is True
        severity = BREAKING if required else NON_BREAKING
        kind = "parameter-required-added" if required else "parameter-added"
        out.append(
            Change(severity, kind, path, method, location, f"{name}: parameter added")
        )

    for location, name in sorted(set(base_params) & set(cand_params)):
        was_required = base_params[(location, name)].get("required") is True
        now_required = cand_params[(location, name)].get("required") is True
        if now_required and not was_required:
            out.append(
                Change(
                    BREAKING,
                    "parameter-required-added",
                    path,
                    method,
                    location,
                    f"{name}: parameter became required",
                )
            )


def _compare_operation(
    base: Mapping,
    cand: Mapping,
    *,
    path: str,
    method: str,
    out: list[Change],
) -> None:
    _compare_parameters(base, cand, path=path, method=method, out=out)

    base_body = _request_schema(base)
    cand_body = _request_schema(cand)
    if base_body is None and cand_body is not None:
        out.append(
            Change(
                BREAKING,
                "request-body-added",
                path,
                method,
                "body",
                "request body schema added",
            )
        )
    elif base_body is not None and cand_body is None:
        out.append(
            Change(
                NON_BREAKING,
                "request-body-removed",
                path,
                method,
                "body",
                "request body schema removed",
            )
        )
    elif base_body is not None and cand_body is not None:
        _compare_schema(
            base_body,
            cand_body,
            path=path,
            method=method,
            location="body",
            prefix="body",
            is_request=True,
            out=out,
        )

    base_resp = _response_schemas(base)
    cand_resp = _response_schemas(cand)
    for status in sorted(set(base_resp) - set(cand_resp)):
        out.append(
            Change(
                BREAKING,
                "response-removed",
                path,
                method,
                f"response {status}",
                f"status {status} removed",
            )
        )
    for status in sorted(set(cand_resp) - set(base_resp)):
        out.append(
            Change(
                NON_BREAKING,
                "response-added",
                path,
                method,
                f"response {status}",
                f"status {status} added",
            )
        )
    for status in sorted(set(base_resp) & set(cand_resp)):
        _compare_schema(
            base_resp[status],
            cand_resp[status],
            path=path,
            method=method,
            location=f"response {status}",
            prefix=f"response {status}",
            is_request=False,
            out=out,
        )


def compare_specs(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI dicts and return a sorted :class:`DiffReport`.

    Raises ``TypeError`` for non-mapping inputs or malformed sections and
    ``ValueError`` for parameters missing a string ``name`` or ``in``.
    """
    base_paths = _spec_paths(base, "base")
    cand_paths = _spec_paths(candidate, "candidate")
    out: list[Change] = []

    for path in sorted(set(base_paths) - set(cand_paths)):
        out.append(
            Change(BREAKING, "path-removed", str(path), "", "path", "path removed")
        )
    for path in sorted(set(cand_paths) - set(base_paths)):
        out.append(
            Change(NON_BREAKING, "path-added", str(path), "", "path", "path added")
        )

    for path in sorted(set(base_paths) & set(cand_paths)):
        base_ops = _operations(_require_mapping(base_paths[path], f"path {path}"), path)
        cand_ops = _operations(_require_mapping(cand_paths[path], f"path {path}"), path)
        for method in sorted(set(base_ops) - set(cand_ops)):
            out.append(
                Change(
                    BREAKING,
                    "operation-removed",
                    str(path),
                    method,
                    "operation",
                    f"{method.upper()} removed",
                )
            )
        for method in sorted(set(cand_ops) - set(base_ops)):
            out.append(
                Change(
                    NON_BREAKING,
                    "operation-added",
                    str(path),
                    method,
                    "operation",
                    f"{method.upper()} added",
                )
            )
        for method in sorted(set(base_ops) & set(cand_ops)):
            _compare_operation(
                base_ops[method], cand_ops[method], path=str(path), method=method, out=out
            )

    ordered = sorted(out, key=Change.sort_key)
    return DiffReport(changes=tuple(ordered))
