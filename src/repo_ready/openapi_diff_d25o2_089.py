"""Compare two OpenAPI 3.x spec subsets and classify changes as breaking or not.

The comparator works on already-parsed dictionaries (the JSON/YAML decoding is
left to the caller).  It inspects:

* ``paths`` and the HTTP methods under each path (removed operations are breaking);
* operation ``parameters`` (new required parameters and parameters that became
  required are breaking; new optional parameters are not);
* ``requestBody`` JSON schema properties (newly required fields, narrowed enums
  and changed types are breaking; additive optional fields are not);
* ``responses`` status codes (removed status codes are breaking) and the
  properties of response JSON schemas (removed properties are breaking).

Nested object schemas (``properties``) and array ``items`` are compared
recursively, and each change records a JSON-pointer-like location.

``compare_specs`` returns an :class:`OpenApiDiffReport` whose ``changes`` are
sorted deterministically and whose ``has_breaking_changes`` flag is the gate
verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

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


@dataclass(frozen=True)
class ChangeRecord:
    """One detected difference between base and candidate specs."""

    severity: str
    kind: str
    location: str
    message: str

    def sort_key(self) -> tuple[int, str, str, str]:
        return (_SEVERITY_ORDER[self.severity], self.location, self.kind, self.message)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[ChangeRecord, ...] = field(default_factory=tuple)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)


def compare_specs(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare two OpenAPI spec dicts and return a sorted diff report.

    Raises ``TypeError`` when either spec is not a mapping and ``ValueError``
    when a spec has no ``paths`` mapping (other than being empty).
    """
    base_paths = _paths_of(base, "base")
    candidate_paths = _paths_of(candidate, "candidate")

    changes: list[ChangeRecord] = []
    for path in sorted(set(base_paths) - set(candidate_paths)):
        for method in _methods_of(base_paths[path]):
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "endpoint_removed",
                    f"{method.upper()} {path}",
                    f"endpoint {method.upper()} {path} was removed",
                )
            )
    for path in sorted(set(candidate_paths) - set(base_paths)):
        for method in _methods_of(candidate_paths[path]):
            changes.append(
                ChangeRecord(
                    NON_BREAKING,
                    "endpoint_added",
                    f"{method.upper()} {path}",
                    f"endpoint {method.upper()} {path} was added",
                )
            )
    for path in sorted(set(base_paths) & set(candidate_paths)):
        _compare_path_item(path, base_paths[path], candidate_paths[path], changes)

    changes.sort(key=ChangeRecord.sort_key)
    return OpenApiDiffReport(changes=tuple(changes))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _paths_of(spec: Mapping, label: str) -> Mapping:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping")
    paths = spec.get("paths", {})
    if paths is None:
        paths = {}
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} spec 'paths' must be a mapping")
    return paths


def _methods_of(path_item: object) -> list[str]:
    if not isinstance(path_item, Mapping):
        return []
    return [m for m in HTTP_METHODS if m in path_item]


def _compare_path_item(
    path: str, base_item: object, candidate_item: object, changes: list[ChangeRecord]
) -> None:
    if not isinstance(base_item, Mapping) or not isinstance(candidate_item, Mapping):
        return
    base_methods = set(_methods_of(base_item))
    candidate_methods = set(_methods_of(candidate_item))
    for method in sorted(base_methods - candidate_methods, key=HTTP_METHODS.index):
        changes.append(
            ChangeRecord(
                BREAKING,
                "endpoint_removed",
                f"{method.upper()} {path}",
                f"endpoint {method.upper()} {path} was removed",
            )
        )
    for method in sorted(candidate_methods - base_methods, key=HTTP_METHODS.index):
        changes.append(
            ChangeRecord(
                NON_BREAKING,
                "endpoint_added",
                f"{method.upper()} {path}",
                f"endpoint {method.upper()} {path} was added",
            )
        )
    for method in sorted(base_methods & candidate_methods, key=HTTP_METHODS.index):
        base_op = base_item[method]
        cand_op = candidate_item[method]
        if not isinstance(base_op, Mapping) or not isinstance(cand_op, Mapping):
            continue
        _compare_operation(f"{method.upper()} {path}", base_op, cand_op, changes)


def _compare_operation(
    location: str, base_op: Mapping, cand_op: Mapping, changes: list[ChangeRecord]
) -> None:
    _compare_parameters(location, base_op, cand_op, changes)
    _compare_request_body(location, base_op, cand_op, changes)
    _compare_responses(location, base_op, cand_op, changes)


def _parameter_map(op: Mapping) -> dict[tuple[str, str], Mapping]:
    params = op.get("parameters") or []
    result: dict[tuple[str, str], Mapping] = {}
    if not isinstance(params, list):
        return result
    for param in params:
        if isinstance(param, Mapping) and "name" in param and "in" in param:
            result[(str(param["in"]), str(param["name"]))] = param
    return result


def _compare_parameters(
    location: str, base_op: Mapping, cand_op: Mapping, changes: list[ChangeRecord]
) -> None:
    base_params = _parameter_map(base_op)
    cand_params = _parameter_map(cand_op)
    for key in sorted(set(base_params) - set(cand_params)):
        changes.append(
            ChangeRecord(
                NON_BREAKING,
                "parameter_removed",
                location,
                f"parameter {key[1]} ({key[0]}) was removed",
            )
        )
    for key in sorted(set(cand_params) - set(base_params)):
        required = _is_required_param(cand_params[key])
        changes.append(
            ChangeRecord(
                BREAKING if required else NON_BREAKING,
                "parameter_added_required" if required else "parameter_added",
                location,
                f"{'required' if required else 'optional'} parameter "
                f"{key[1]} ({key[0]}) was added",
            )
        )
    for key in sorted(set(base_params) & set(cand_params)):
        was = _is_required_param(base_params[key])
        now = _is_required_param(cand_params[key])
        if now and not was:
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "parameter_became_required",
                    location,
                    f"parameter {key[1]} ({key[0]}) became required",
                )
            )


def _is_required_param(param: Mapping) -> bool:
    # Path parameters are always required by the OpenAPI specification.
    return param.get("in") == "path" or param.get("required") is True


def _json_schema(container: object) -> Mapping | None:
    if not isinstance(container, Mapping):
        return None
    content = container.get("content")
    if not isinstance(content, Mapping):
        return None
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        return None
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _compare_request_body(
    location: str, base_op: Mapping, cand_op: Mapping, changes: list[ChangeRecord]
) -> None:
    base_schema = _json_schema(base_op.get("requestBody"))
    cand_schema = _json_schema(cand_op.get("requestBody"))
    if base_schema is None or cand_schema is None:
        return
    _compare_schema(
        f"{location} request", base_schema, cand_schema, "request", changes
    )


def _compare_responses(
    location: str, base_op: Mapping, cand_op: Mapping, changes: list[ChangeRecord]
) -> None:
    base_resp = base_op.get("responses")
    cand_resp = cand_op.get("responses")
    if not isinstance(base_resp, Mapping) or not isinstance(cand_resp, Mapping):
        return
    base_by_code = {str(k): v for k, v in base_resp.items()}
    cand_by_code = {str(k): v for k, v in cand_resp.items()}
    base_codes = set(base_by_code)
    cand_codes = set(cand_by_code)
    for code in sorted(base_codes - cand_codes):
        changes.append(
            ChangeRecord(
                BREAKING,
                "status_removed",
                location,
                f"response status {code} was removed",
            )
        )
    for code in sorted(cand_codes - base_codes):
        changes.append(
            ChangeRecord(
                NON_BREAKING,
                "status_added",
                location,
                f"response status {code} was added",
            )
        )
    for code in sorted(base_codes & cand_codes):
        base_schema = _json_schema(base_by_code[code])
        cand_schema = _json_schema(cand_by_code[code])
        if base_schema is None or cand_schema is None:
            continue
        _compare_schema(
            f"{location} response {code}", base_schema, cand_schema, "response", changes
        )


def _required_set(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {str(name) for name in required}


def _compare_schema(
    location: str,
    base: Mapping,
    cand: Mapping,
    direction: str,
    changes: list[ChangeRecord],
) -> None:
    """Compare two schemas recursively.

    ``direction`` is ``"request"`` (the client sends the data, so new required
    fields break callers) or ``"response"`` (the client reads the data, so
    removed properties break callers).
    """
    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if isinstance(base_enum, list) and isinstance(cand_enum, list):
        removed = [v for v in base_enum if v not in cand_enum]
        if removed:
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "enum_narrowed",
                    location,
                    f"enum values removed: {', '.join(repr(v) for v in removed)}",
                )
            )

    if "type" in base and "type" in cand and base["type"] != cand["type"]:
        changes.append(
            ChangeRecord(
                BREAKING,
                "type_changed",
                location,
                f"type changed from {base['type']!r} to {cand['type']!r}",
            )
        )

    base_props = base.get("properties")
    cand_props = cand.get("properties")
    base_props = base_props if isinstance(base_props, Mapping) else {}
    cand_props = cand_props if isinstance(cand_props, Mapping) else {}
    base_req = _required_set(base)
    cand_req = _required_set(cand)

    for name in sorted(set(base_props) - set(cand_props)):
        if direction == "response":
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "property_removed",
                    f"{location} field {name}",
                    f"response property {name} was removed",
                )
            )
        else:
            changes.append(
                ChangeRecord(
                    NON_BREAKING,
                    "property_removed",
                    f"{location} field {name}",
                    f"request property {name} was removed",
                )
            )

    for name in sorted(set(cand_props) - set(base_props)):
        if direction == "request" and name in cand_req:
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "required_field_added",
                    f"{location} field {name}",
                    f"new required request field {name} was added",
                )
            )
        else:
            changes.append(
                ChangeRecord(
                    NON_BREAKING,
                    "property_added",
                    f"{location} field {name}",
                    f"optional property {name} was added",
                )
            )

    for name in sorted(set(base_props) & set(cand_props)):
        if direction == "request" and name in cand_req and name not in base_req:
            changes.append(
                ChangeRecord(
                    BREAKING,
                    "field_became_required",
                    f"{location} field {name}",
                    f"request field {name} became required",
                )
            )
        base_child = base_props[name]
        cand_child = cand_props[name]
        if isinstance(base_child, Mapping) and isinstance(cand_child, Mapping):
            _compare_schema(
                f"{location} field {name}", base_child, cand_child, direction, changes
            )

    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        _compare_schema(f"{location} items", base_items, cand_items, direction, changes)
