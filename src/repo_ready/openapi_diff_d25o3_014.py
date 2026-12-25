"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator works on plain dictionaries (as produced by ``json.load`` or
``yaml.safe_load``).  It inspects:

* paths and HTTP methods (removed operations are breaking; added ones are not),
* parameters (a newly required parameter, or an existing optional parameter
  that became required, is breaking),
* request body schema properties (a newly required field, or a removed
  property, is breaking; additive optional fields are not),
* enum values (removed enum values are breaking),
* response status codes (removed status codes are breaking),
* response schema properties (removed properties are breaking).

Nested object schemas (``properties``/``items``) are compared recursively and
reported with dotted paths such as ``body.address.zip``.

``diff_openapi`` returns an :class:`OpenAPIDiffResult` whose ``changes`` are
sorted deterministically and whose ``has_breaking_changes`` flag is the gate
verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "parameter_removed",
    "parameter_added",
    "parameter_added_required",
    "parameter_made_required",
    "parameter_made_optional",
    "request_field_removed",
    "request_field_added",
    "request_field_added_required",
    "request_field_made_required",
    "request_field_made_optional",
    "enum_value_removed",
    "enum_value_added",
    "response_removed",
    "response_added",
    "response_property_removed",
    "response_property_added",
)

# Kinds that always break consumers, regardless of their location.
_ALWAYS_BREAKING = frozenset(
    {
        "endpoint_removed",
        "parameter_removed",
        "parameter_added_required",
        "parameter_made_required",
        "request_field_added_required",
        "request_field_removed",
        "request_field_made_required",
        "enum_value_removed",
        "response_removed",
        "response_property_removed",
    }
)

# Kinds that are additive or relaxing, so consumers keep working.
_NON_BREAKING = frozenset(
    {
        "endpoint_added",
        "parameter_added",
        "parameter_made_optional",
        "request_field_added",
        "request_field_made_optional",
        "enum_value_added",
        "response_added",
        "response_property_added",
    }
)

# Kinds whose severity depends on whether the added thing is required.
# A newly required parameter or request field breaks clients; an optional
# one does not.  Those are classified in ``_classify_added``.

_HTTP_METHOD_SET = frozenset(HTTP_METHODS)


@dataclass(frozen=True, order=True)
class OpenAPIChange:
    """One detected difference between base and candidate specs.

    ``location`` is a stable identifier such as ``GET /pets`` or
    ``POST /pets body.name``; ``kind`` is one of the change kinds listed in
    ``_CHANGE_KINDS``; ``severity`` is ``"breaking"`` or ``"non-breaking"``.
    """

    location: str
    kind: str
    severity: str
    detail: str = ""


@dataclass(frozen=True)
class OpenAPIDiffResult:
    """Sorted change records plus the boolean gate verdict."""

    changes: tuple[OpenAPIChange, ...] = field(default_factory=tuple)

    @property
    def breaking_changes(self) -> tuple[OpenAPIChange, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenAPIDiffResult:
    """Compare two OpenAPI spec dicts and return classified changes.

    Raises ``TypeError`` when either argument is not a mapping and
    ``ValueError`` when either spec has no ``paths`` mapping.
    """
    base_paths = _paths_of(base, "base")
    candidate_paths = _paths_of(candidate, "candidate")

    changes: list[OpenAPIChange] = []
    for path in sorted(set(base_paths) | set(candidate_paths)):
        in_base = path in base_paths
        in_candidate = path in candidate_paths
        if in_base and not in_candidate:
            for method in _methods_of(base_paths[path]):
                changes.append(
                    _change(f"{method.upper()} {path}", "endpoint_removed")
                )
            continue
        if in_candidate and not in_base:
            for method in _methods_of(candidate_paths[path]):
                changes.append(
                    _change(f"{method.upper()} {path}", "endpoint_added")
                )
            continue
        changes.extend(
            _diff_path_item(path, base_paths[path], candidate_paths[path])
        )

    ordered = tuple(sorted(set(changes)))
    return OpenAPIDiffResult(changes=ordered)


def _paths_of(spec: object, label: str) -> Mapping:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping")
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} spec must contain a 'paths' mapping")
    return paths


def _methods_of(path_item: object) -> list[str]:
    if not isinstance(path_item, Mapping):
        return []
    return sorted(m for m in path_item if m in _HTTP_METHOD_SET)


def _change(location: str, kind: str, detail: str = "") -> OpenAPIChange:
    if kind in _ALWAYS_BREAKING:
        severity = BREAKING
    elif kind in _NON_BREAKING:
        severity = NON_BREAKING
    else:
        raise ValueError(f"unknown change kind: {kind}")
    return OpenAPIChange(location=location, kind=kind, severity=severity, detail=detail)



def _diff_path_item(path: str, base_item: object, cand_item: object) -> list[OpenAPIChange]:
    base_methods = set(_methods_of(base_item))
    cand_methods = set(_methods_of(cand_item))
    changes: list[OpenAPIChange] = []
    for method in sorted(base_methods | cand_methods):
        location = f"{method.upper()} {path}"
        if method in base_methods and method not in cand_methods:
            changes.append(_change(location, "endpoint_removed"))
        elif method in cand_methods and method not in base_methods:
            changes.append(_change(location, "endpoint_added"))
        else:
            changes.extend(
                _diff_operation(
                    location,
                    base_item[method],
                    cand_item[method],
                )
            )
    return changes


def _diff_operation(location: str, base_op: object, cand_op: object) -> list[OpenAPIChange]:
    if not isinstance(base_op, Mapping) or not isinstance(cand_op, Mapping):
        return []
    changes = _diff_parameters(location, base_op, cand_op)

    base_body = _body_schema(base_op.get("requestBody"))
    cand_body = _body_schema(cand_op.get("requestBody"))
    if base_body is not None and cand_body is not None:
        changes.extend(_diff_schema(f"{location} body", base_body, cand_body, "request"))
    elif base_body is None and cand_body is not None:
        # A body that did not exist before is only safe if it is optional.
        if isinstance(cand_op.get("requestBody"), Mapping) and cand_op["requestBody"].get(
            "required"
        ):
            changes.append(_change(f"{location} body", "request_field_added_required"))

    changes.extend(_diff_responses(location, base_op, cand_op))
    return changes


def _diff_parameters(location: str, base_op: Mapping, cand_op: Mapping) -> list[OpenAPIChange]:
    base_params = _parameter_map(base_op)
    cand_params = _parameter_map(cand_op)
    changes: list[OpenAPIChange] = []
    for key in sorted(set(base_params) | set(cand_params)):
        where = f"{location} {key[1]}:{key[0]}"
        if key in base_params and key not in cand_params:
            changes.append(_change(where, "parameter_removed"))
        elif key in cand_params and key not in base_params:
            kind = "parameter_added_required" if cand_params[key] else "parameter_added"
            changes.append(_change(where, kind))
        else:
            was, now = base_params[key], cand_params[key]
            if not was and now:
                changes.append(_change(where, "parameter_made_required"))
            elif was and not now:
                changes.append(_change(where, "parameter_made_optional"))
    return changes


def _parameter_map(op: Mapping) -> dict[tuple[str, str], bool]:
    """Map ``(name, in)`` to whether the parameter is required."""
    result: dict[tuple[str, str], bool] = {}
    params = op.get("parameters")
    if not isinstance(params, list):
        return result
    for param in params:
        if not isinstance(param, Mapping):
            continue
        name, where = param.get("name"), param.get("in")
        if not isinstance(name, str) or not isinstance(where, str):
            continue
        result[(name, where)] = param.get("required") is True
    return result


def _body_schema(request_body: object) -> Mapping | None:
    """Return the JSON schema of a request body, or None when absent."""
    if not isinstance(request_body, Mapping):
        return None
    content = request_body.get("content")
    if not isinstance(content, Mapping) or not content:
        return None
    media = content.get("application/json")
    if media is None:
        media = content[sorted(content)[0]]
    if not isinstance(media, Mapping):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _diff_responses(location: str, base_op: Mapping, cand_op: Mapping) -> list[OpenAPIChange]:
    base_resp = base_op.get("responses")
    cand_resp = cand_op.get("responses")
    if not isinstance(base_resp, Mapping) or not isinstance(cand_resp, Mapping):
        return []
    changes: list[OpenAPIChange] = []
    codes = {str(c) for c in base_resp} | {str(c) for c in cand_resp}
    for code in sorted(codes):
        where = f"{location} response {code}"
        in_base = code in {str(c) for c in base_resp}
        in_cand = code in {str(c) for c in cand_resp}
        if in_base and not in_cand:
            changes.append(_change(where, "response_removed"))
        elif in_cand and not in_base:
            changes.append(_change(where, "response_added"))
        else:
            base_schema = _response_schema(_lookup_code(base_resp, code))
            cand_schema = _response_schema(_lookup_code(cand_resp, code))
            if base_schema is not None and cand_schema is not None:
                changes.extend(
                    _diff_schema(where, base_schema, cand_schema, "response")
                )
    return changes


def _lookup_code(responses: Mapping, code: str) -> object:
    for key, value in responses.items():
        if str(key) == code:
            return value
    return None


def _response_schema(response: object) -> Mapping | None:
    if not isinstance(response, Mapping):
        return None
    content = response.get("content")
    if not isinstance(content, Mapping) or not content:
        return None
    media = content.get("application/json")
    if media is None:
        media = content[sorted(content)[0]]
    if not isinstance(media, Mapping):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _diff_schema(prefix: str, base: Mapping, cand: Mapping, direction: str) -> list[OpenAPIChange]:
    """Diff two schemas. ``direction`` is ``"request"`` or ``"response"``.

    For requests a new required field breaks callers and a removed field
    breaks them too. For responses removing a property breaks readers; adding
    one never does.
    """
    changes: list[OpenAPIChange] = []

    base_enum, cand_enum = base.get("enum"), cand.get("enum")
    if isinstance(base_enum, list) and isinstance(cand_enum, list):
        for value in base_enum:
            if value not in cand_enum:
                changes.append(_change(prefix, "enum_value_removed", repr(value)))
        for value in cand_enum:
            if value not in base_enum:
                changes.append(_change(prefix, "enum_value_added", repr(value)))

    base_props = base.get("properties") if isinstance(base.get("properties"), Mapping) else {}
    cand_props = cand.get("properties") if isinstance(cand.get("properties"), Mapping) else {}
    base_req = _required_set(base)
    cand_req = _required_set(cand)

    for name in sorted(set(base_props) | set(cand_props)):
        where = f"{prefix}.{name}"
        if name in base_props and name not in cand_props:
            kind = "request_field_removed" if direction == "request" else "response_property_removed"
            changes.append(_change(where, kind))
        elif name in cand_props and name not in base_props:
            if direction == "response":
                kind = "response_property_added"
            elif name in cand_req:
                kind = "request_field_added_required"
            else:
                kind = "request_field_added"
            changes.append(_change(where, kind))
        else:
            if direction == "request" and name in cand_req and name not in base_req:
                changes.append(_change(where, "request_field_made_required"))
            elif direction == "request" and name in base_req and name not in cand_req:
                changes.append(_change(where, "request_field_made_optional"))
            base_field, cand_field = base_props[name], cand_props[name]
            if isinstance(base_field, Mapping) and isinstance(cand_field, Mapping):
                changes.extend(_diff_schema(where, base_field, cand_field, direction))

    base_items, cand_items = base.get("items"), cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        changes.extend(_diff_schema(f"{prefix}[]", base_items, cand_items, direction))
    return changes


def _required_set(schema: Mapping) -> frozenset[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return frozenset()
    return frozenset(r for r in required if isinstance(r, str))
