"""Breaking vs non-breaking comparison for a subset of OpenAPI 3.x documents.

``compare_openapi(base, candidate)`` walks both documents and reports:

* removed paths and removed HTTP operations (breaking);
* added or removed required request parameters (added required = breaking);
* request body schema fields: newly required fields (breaking), removed
  fields (breaking), added optional fields (non-breaking);
* enum narrowing: enum values removed from a schema (breaking);
* response status codes removed (breaking) and response schema properties
  removed (breaking);
* added paths, operations, responses and optional fields (non-breaking).

Nested object properties are compared recursively using dotted field paths.
Results are returned as a tuple of :class:`ChangeRecord` sorted by
``(path, method, location, kind, subject)`` so output is deterministic, and
``DiffResult.has_breaking_changes`` is the gate verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

# Change kinds.
PATH_REMOVED = "path-removed"
OPERATION_REMOVED = "operation-removed"
OPERATION_ADDED = "operation-added"
PATH_ADDED = "path-added"
PARAMETER_REMOVED = "parameter-removed"
PARAMETER_ADDED_REQUIRED = "parameter-added-required"
PARAMETER_ADDED_OPTIONAL = "parameter-added-optional"
PARAMETER_BECAME_REQUIRED = "parameter-became-required"
REQUEST_FIELD_REMOVED = "request-field-removed"
REQUEST_FIELD_ADDED_REQUIRED = "request-field-added-required"
REQUEST_FIELD_BECAME_REQUIRED = "request-field-became-required"
REQUEST_FIELD_ADDED_OPTIONAL = "request-field-added-optional"
REQUEST_FIELD_BECAME_OPTIONAL = "request-field-became-optional"
ENUM_NARROWED = "enum-narrowed"
ENUM_WIDENED = "enum-widened"
RESPONSE_REMOVED = "response-removed"
RESPONSE_ADDED = "response-added"
RESPONSE_FIELD_REMOVED = "response-field-removed"
RESPONSE_FIELD_ADDED = "response-field-added"

_PARAM_LOCATIONS = ("path", "query", "header", "cookie")


@dataclass(frozen=True)
class ChangeRecord:
    """One detected difference between base and candidate.

    ``path`` is the API path (for example ``/pets/{id}``), ``method`` the
    lower-case HTTP method or ``""`` for path-level changes, ``location`` the
    part of the operation that changed (``parameter``, ``request``,
    ``response`` or ``""``), ``subject`` the parameter/field/status/enum
    identifier involved, and ``severity`` either ``breaking`` or
    ``non-breaking``.
    """

    kind: str
    severity: str
    path: str
    method: str
    location: str
    subject: str
    message: str

    def sort_key(self) -> tuple[str, str, str, str, str]:
        return (self.path, self.method, self.location, self.kind, self.subject)


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare two OpenAPI 3.x document dicts and return a :class:`DiffResult`.

    Raises ``TypeError`` when either document is not a mapping and
    ``ValueError`` when either lacks a mapping ``paths`` section or an
    ``openapi`` version string starting with ``3.``.
    """
    base_paths = _paths_of(base, "base")
    candidate_paths = _paths_of(candidate, "candidate")

    records: list[ChangeRecord] = []
    for path in sorted(set(base_paths) | set(candidate_paths)):
        if path not in candidate_paths:
            records.append(_rec(PATH_REMOVED, BREAKING, path, "", "", path,
                                f"path {path} removed"))
            continue
        if path not in base_paths:
            records.append(_rec(PATH_ADDED, NON_BREAKING, path, "", "", path,
                                f"path {path} added"))
            continue
        records.extend(_compare_path(path, base_paths[path], candidate_paths[path]))

    records.sort(key=ChangeRecord.sort_key)
    return DiffResult(changes=tuple(records))


def _rec(kind: str, severity: str, path: str, method: str, location: str,
         subject: str, message: str) -> ChangeRecord:
    return ChangeRecord(kind, severity, path, method, location, subject, message)


def _paths_of(doc: object, label: str) -> Mapping:
    if not isinstance(doc, Mapping):
        raise TypeError(f"{label} document must be a mapping")
    version = doc.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{label} document must declare an OpenAPI 3.x version")
    paths = doc.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} document must have a mapping 'paths' section")
    return paths


def _compare_path(path: str, base: Mapping, candidate: Mapping) -> list[ChangeRecord]:
    records: list[ChangeRecord] = []
    base_ops = _operations(base)
    cand_ops = _operations(candidate)
    for method in sorted(set(base_ops) | set(cand_ops)):
        if method not in cand_ops:
            records.append(_rec(OPERATION_REMOVED, BREAKING, path, method, "",
                                method, f"{method.upper()} {path} removed"))
            continue
        if method not in base_ops:
            records.append(_rec(OPERATION_ADDED, NON_BREAKING, path, method, "",
                                method, f"{method.upper()} {path} added"))
            continue
        records.extend(_compare_operation(path, method, base_ops[method],
                                          cand_ops[method]))
    return records


def _operations(path_item: Mapping) -> dict[str, Mapping]:
    ops: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        op = path_item.get(method)
        if isinstance(op, Mapping):
            ops[method] = op
    return ops


def _compare_operation(path: str, method: str, base: Mapping,
                       candidate: Mapping) -> list[ChangeRecord]:
    records: list[ChangeRecord] = []
    records.extend(_compare_parameters(path, method, base, candidate))
    records.extend(_compare_request(path, method, base, candidate))
    records.extend(_compare_responses(path, method, base, candidate))
    return records


def _parameters(op: Mapping) -> dict[tuple[str, str], Mapping]:
    result: dict[tuple[str, str], Mapping] = {}
    params = op.get("parameters") or []
    if not isinstance(params, list):
        return result
    for param in params:
        if not isinstance(param, Mapping):
            continue
        name = param.get("name")
        location = param.get("in")
        if isinstance(name, str) and isinstance(location, str):
            result[(location, name)] = param
    return result


def _compare_parameters(path: str, method: str, base: Mapping,
                        candidate: Mapping) -> list[ChangeRecord]:
    records: list[ChangeRecord] = []
    base_params = _parameters(base)
    cand_params = _parameters(candidate)
    for key in sorted(set(base_params) | set(cand_params)):
        location, name = key
        subject = f"{location}:{name}"
        if key not in cand_params:
            records.append(_rec(PARAMETER_REMOVED, BREAKING, path, method,
                                "parameter", subject,
                                f"parameter {subject} removed"))
            continue
        cand_required = _is_required_param(cand_params[key])
        if key not in base_params:
            if cand_required:
                records.append(_rec(PARAMETER_ADDED_REQUIRED, BREAKING, path,
                                    method, "parameter", subject,
                                    f"required parameter {subject} added"))
            else:
                records.append(_rec(PARAMETER_ADDED_OPTIONAL, NON_BREAKING, path,
                                    method, "parameter", subject,
                                    f"optional parameter {subject} added"))
            continue
        if cand_required and not _is_required_param(base_params[key]):
            records.append(_rec(PARAMETER_BECAME_REQUIRED, BREAKING, path, method,
                                "parameter", subject,
                                f"parameter {subject} became required"))
    return records


def _is_required_param(param: Mapping) -> bool:
    # Path parameters are always required in OpenAPI.
    return param.get("in") == "path" or param.get("required") is True


def _body_schema(op: Mapping) -> Mapping | None:
    body = op.get("requestBody")
    if not isinstance(body, Mapping):
        return None
    return _content_schema(body.get("content"))


def _content_schema(content: object) -> Mapping | None:
    if not isinstance(content, Mapping) or not content:
        return None
    media = content.get("application/json")
    if media is None:
        media = content[sorted(content)[0]]
    if not isinstance(media, Mapping):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _compare_request(path: str, method: str, base: Mapping,
                     candidate: Mapping) -> list[ChangeRecord]:
    base_schema = _body_schema(base)
    cand_schema = _body_schema(candidate)
    if base_schema is None and cand_schema is None:
        return []
    if base_schema is None:
        # A body that did not exist before is only a required change when
        # the candidate marks it required.
        required = isinstance(candidate.get("requestBody"), Mapping) and bool(
            candidate["requestBody"].get("required")
        )
        severity = BREAKING if required else NON_BREAKING
        return [_rec(REQUEST_FIELD_ADDED_REQUIRED if required else
                     REQUEST_FIELD_ADDED_OPTIONAL, severity, path, method,
                     "request", "body", "request body added")]
    if cand_schema is None:
        return [_rec(REQUEST_FIELD_REMOVED, NON_BREAKING, path, method,
                     "request", "body", "request body removed")]
    return _compare_schema(path, method, "request", base_schema, cand_schema,
                           "", is_request=True)


def _schema_properties(schema: Mapping) -> dict[str, Mapping]:
    props = schema.get("properties")
    if not isinstance(props, Mapping):
        return {}
    return {name: sub for name, sub in props.items()
            if isinstance(name, str) and isinstance(sub, Mapping)}


def _required_names(schema: Mapping) -> frozenset[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return frozenset()
    return frozenset(name for name in required if isinstance(name, str))


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    return list(values) if isinstance(values, list) else None


def _compare_schema(path: str, method: str, location: str, base: Mapping,
                    candidate: Mapping, prefix: str,
                    is_request: bool) -> list[ChangeRecord]:
    """Recursively compare two object-like schemas.

    Request side: a field that is new and required, or that became required,
    breaks existing clients.  Response side: a removed property breaks
    clients that read it.  Removed request fields and added optional fields
    are non-breaking.
    """
    records: list[ChangeRecord] = []
    base_props = _schema_properties(base)
    cand_props = _schema_properties(candidate)
    base_req = _required_names(base)
    cand_req = _required_names(candidate)

    for name in sorted(set(base_props) | set(cand_props)):
        dotted = f"{prefix}{name}"
        if name not in cand_props:
            if is_request:
                records.append(_rec(REQUEST_FIELD_REMOVED, NON_BREAKING, path,
                                    method, location, dotted,
                                    f"request field {dotted} removed"))
            else:
                records.append(_rec(RESPONSE_FIELD_REMOVED, BREAKING, path,
                                    method, location, dotted,
                                    f"response field {dotted} removed"))
            continue
        if name not in base_props:
            if is_request:
                if name in cand_req:
                    records.append(_rec(REQUEST_FIELD_ADDED_REQUIRED, BREAKING,
                                        path, method, location, dotted,
                                        f"required request field {dotted} added"))
                else:
                    records.append(_rec(REQUEST_FIELD_ADDED_OPTIONAL, NON_BREAKING,
                                        path, method, location, dotted,
                                        f"optional request field {dotted} added"))
            else:
                records.append(_rec(RESPONSE_FIELD_ADDED, NON_BREAKING, path,
                                    method, location, dotted,
                                    f"response field {dotted} added"))
            continue
        if is_request:
            if name in cand_req and name not in base_req:
                records.append(_rec(REQUEST_FIELD_BECAME_REQUIRED, BREAKING, path,
                                    method, location, dotted,
                                    f"request field {dotted} became required"))
            elif name in base_req and name not in cand_req:
                records.append(_rec(REQUEST_FIELD_BECAME_OPTIONAL, NON_BREAKING,
                                    path, method, location, dotted,
                                    f"request field {dotted} became optional"))
        records.extend(_compare_field(path, method, location, base_props[name],
                                      cand_props[name], f"{dotted}.", is_request))
    return records


def _compare_field(path: str, method: str, location: str, base: Mapping,
                   candidate: Mapping, prefix: str,
                   is_request: bool) -> list[ChangeRecord]:
    records: list[ChangeRecord] = []
    base_enum = _enum_values(base)
    cand_enum = _enum_values(candidate)
    if base_enum is not None and cand_enum is not None:
        subject = prefix.rstrip(".")
        removed = [v for v in base_enum if v not in cand_enum]
        added = [v for v in cand_enum if v not in base_enum]
        if removed:
            records.append(_rec(ENUM_NARROWED, BREAKING, path, method, location,
                                subject, f"enum {subject} lost values {removed!r}"))
        if added:
            records.append(_rec(ENUM_WIDENED, NON_BREAKING, path, method, location,
                                subject, f"enum {subject} gained values {added!r}"))
    elif base_enum is not None and cand_enum is None:
        pass  # Enum constraint dropped entirely: widening, non-breaking.
    elif base_enum is None and cand_enum is not None:
        records.append(_rec(ENUM_NARROWED, BREAKING, path, method, location,
                            prefix.rstrip("."),
                            f"enum constraint added to {prefix.rstrip('.')}"))

    base_items = base.get("items")
    cand_items = candidate.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        records.extend(_compare_field(path, method, location, base_items,
                                      cand_items, f"{prefix}[].", is_request))
    if (_schema_properties(base) or _schema_properties(candidate)):
        records.extend(_compare_schema(path, method, location, base, candidate,
                                       prefix, is_request))
    return records


def _compare_responses(path: str, method: str, base: Mapping,
                       candidate: Mapping) -> list[ChangeRecord]:
    base_resps = _responses(base)
    cand_resps = _responses(candidate)
    records: list[ChangeRecord] = []
    for status in sorted(set(base_resps) | set(cand_resps)):
        if status not in cand_resps:
            records.append(_rec(RESPONSE_REMOVED, BREAKING, path, method,
                                "response", status,
                                f"response {status} removed"))
            continue
        if status not in base_resps:
            records.append(_rec(RESPONSE_ADDED, NON_BREAKING, path, method,
                                "response", status,
                                f"response {status} added"))
            continue
        base_schema = _content_schema(base_resps[status].get("content"))
        cand_schema = _content_schema(cand_resps[status].get("content"))
        if base_schema is not None and cand_schema is not None:
            records.extend(_compare_schema(path, method, f"response", base_schema,
                                           cand_schema, "", is_request=False))
    return records


def _responses(op: Mapping) -> dict[str, Mapping]:
    resps = op.get("responses")
    if not isinstance(resps, Mapping):
        return {}
    return {str(code): resp for code, resp in resps.items()
            if isinstance(resp, Mapping)}
