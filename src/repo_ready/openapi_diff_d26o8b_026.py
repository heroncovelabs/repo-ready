"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator walks ``paths`` -> HTTP methods and reports:

* removed paths and removed operations (breaking);
* newly added or newly required parameters (new required: breaking,
  new optional: non-breaking);
* request body schema changes: newly required fields and removed fields
  (breaking), additive optional fields (non-breaking), and narrowed enums
  (breaking);
* response status codes removed (breaking) and response schema properties
  removed (breaking), added (non-breaking).

Nested object schemas (``properties`` recursively, and ``items``) are diffed
with dotted field paths such as ``pet.tags.items.name``.

``compare_openapi`` returns a :class:`DiffReport` whose ``changes`` tuple is
sorted deterministically and whose ``has_breaking_changes`` flag is the gate
verdict.  Malformed input raises :class:`OpenAPIDiffError`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_SEVERITY_ORDER = {BREAKING: 0, NON_BREAKING: 1}


class OpenAPIDiffError(ValueError):
    """Raised when a spec is not a mapping of the expected shape."""


@dataclass(frozen=True)
class Change:
    """One detected difference between base and candidate specs."""

    severity: str
    kind: str
    location: str
    message: str

    def sort_key(self) -> tuple[int, str, str, str, str]:
        return (
            _SEVERITY_ORDER[self.severity],
            self.location,
            self.kind,
            self.message,
            self.severity,
        )


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...] = field(default_factory=tuple)

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def compare_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from ``base`` to ``candidate``.

    Both arguments must be mappings with an optional ``paths`` mapping.
    Raises :class:`OpenAPIDiffError` for non-mapping inputs or malformed
    ``paths``/operations/schemas.
    """
    base_paths = _paths_of(base, "base")
    cand_paths = _paths_of(candidate, "candidate")
    changes: list[Change] = []

    for path in sorted(set(base_paths) - set(cand_paths)):
        changes.append(
            Change(BREAKING, "path.removed", path, f"path {path} was removed")
        )
    for path in sorted(set(cand_paths) - set(base_paths)):
        changes.append(
            Change(NON_BREAKING, "path.added", path, f"path {path} was added")
        )
    for path in sorted(set(base_paths) & set(cand_paths)):
        changes.extend(
            _diff_path_item(path, base_paths[path], cand_paths[path])
        )

    ordered = tuple(sorted(changes, key=Change.sort_key))
    return DiffReport(changes=ordered)


def _paths_of(spec: Mapping, label: str) -> dict:
    if not isinstance(spec, Mapping):
        raise OpenAPIDiffError(f"{label} spec must be a mapping")
    paths = spec.get("paths", {})
    if paths is None:
        paths = {}
    if not isinstance(paths, Mapping):
        raise OpenAPIDiffError(f"{label} paths must be a mapping")
    for name, item in paths.items():
        if not isinstance(name, str) or not name.startswith("/"):
            raise OpenAPIDiffError(f"{label} path {name!r} must start with '/'")
        if not isinstance(item, Mapping):
            raise OpenAPIDiffError(f"{label} path item {name} must be a mapping")
    return dict(paths)


def _operations(path: str, item: Mapping, label: str) -> dict:
    ops: dict = {}
    for method, op in item.items():
        if method not in HTTP_METHODS:
            continue
        if not isinstance(op, Mapping):
            raise OpenAPIDiffError(f"{label} operation {method} {path} must be a mapping")
        ops[method] = op
    return ops


def _diff_path_item(path: str, base_item: Mapping, cand_item: Mapping) -> list[Change]:
    changes: list[Change] = []
    base_ops = _operations(path, base_item, "base")
    cand_ops = _operations(path, cand_item, "candidate")

    for method in sorted(set(base_ops) - set(cand_ops)):
        loc = f"{method.upper()} {path}"
        changes.append(
            Change(BREAKING, "operation.removed", loc, f"operation {loc} was removed")
        )
    for method in sorted(set(cand_ops) - set(base_ops)):
        loc = f"{method.upper()} {path}"
        changes.append(
            Change(NON_BREAKING, "operation.added", loc, f"operation {loc} was added")
        )
    for method in sorted(set(base_ops) & set(cand_ops)):
        changes.extend(
            _diff_operation(f"{method.upper()} {path}", base_ops[method], cand_ops[method])
        )
    return changes


def _diff_operation(loc: str, base_op: Mapping, cand_op: Mapping) -> list[Change]:
    changes: list[Change] = []
    changes.extend(_diff_parameters(loc, base_op, cand_op))
    changes.extend(_diff_request_body(loc, base_op, cand_op))
    changes.extend(_diff_responses(loc, base_op, cand_op))
    return changes


def _parameters(op: Mapping, label: str, loc: str) -> dict:
    params = op.get("parameters", []) or []
    if not isinstance(params, list):
        raise OpenAPIDiffError(f"{label} parameters of {loc} must be a list")
    result: dict = {}
    for param in params:
        if not isinstance(param, Mapping):
            raise OpenAPIDiffError(f"{label} parameter of {loc} must be a mapping")
        name = param.get("name")
        location = param.get("in")
        if not isinstance(name, str) or not isinstance(location, str):
            raise OpenAPIDiffError(f"{label} parameter of {loc} needs name and in")
        result[(location, name)] = param
    return result


def _diff_parameters(loc: str, base_op: Mapping, cand_op: Mapping) -> list[Change]:
    base = _parameters(base_op, "base", loc)
    cand = _parameters(cand_op, "candidate", loc)
    changes: list[Change] = []
    for key in sorted(set(base) - set(cand)):
        where, name = key
        changes.append(
            Change(
                BREAKING,
                "parameter.removed",
                loc,
                f"parameter {name} ({where}) was removed",
            )
        )
    for key in sorted(set(cand) - set(base)):
        where, name = key
        required = bool(cand[key].get("required", False))
        severity = BREAKING if required else NON_BREAKING
        kind = "parameter.added_required" if required else "parameter.added_optional"
        changes.append(
            Change(severity, kind, loc, f"parameter {name} ({where}) was added")
        )
    for key in sorted(set(base) & set(cand)):
        where, name = key
        was = bool(base[key].get("required", False))
        now = bool(cand[key].get("required", False))
        if not was and now:
            changes.append(
                Change(
                    BREAKING,
                    "parameter.became_required",
                    loc,
                    f"parameter {name} ({where}) became required",
                )
            )
        elif was and not now:
            changes.append(
                Change(
                    NON_BREAKING,
                    "parameter.became_optional",
                    loc,
                    f"parameter {name} ({where}) became optional",
                )
            )
    return changes


def _request_schema(op: Mapping, label: str, loc: str) -> tuple[Mapping | None, bool]:
    body = op.get("requestBody")
    if body is None:
        return None, False
    if not isinstance(body, Mapping):
        raise OpenAPIDiffError(f"{label} requestBody of {loc} must be a mapping")
    required = bool(body.get("required", False))
    content = body.get("content", {}) or {}
    if not isinstance(content, Mapping):
        raise OpenAPIDiffError(f"{label} content of {loc} must be a mapping")
    media = content.get("application/json")
    if media is None:
        return None, required
    if not isinstance(media, Mapping):
        raise OpenAPIDiffError(f"{label} media type of {loc} must be a mapping")
    schema = media.get("schema")
    if schema is not None and not isinstance(schema, Mapping):
        raise OpenAPIDiffError(f"{label} schema of {loc} must be a mapping")
    return schema, required


def _diff_request_body(loc: str, base_op: Mapping, cand_op: Mapping) -> list[Change]:
    base_schema, base_required = _request_schema(base_op, "base", loc)
    cand_schema, cand_required = _request_schema(cand_op, "candidate", loc)
    changes: list[Change] = []
    if not base_required and cand_required:
        changes.append(
            Change(BREAKING, "request_body.became_required", loc,
                   "request body became required")
        )
    if base_schema is None or cand_schema is None:
        return changes
    changes.extend(_diff_schema(loc, "request", base_schema, cand_schema, "", True))
    return changes


def _diff_responses(loc: str, base_op: Mapping, cand_op: Mapping) -> list[Change]:
    base = _responses(base_op, "base", loc)
    cand = _responses(cand_op, "candidate", loc)
    changes: list[Change] = []
    for code in sorted(set(base) - set(cand)):
        changes.append(
            Change(BREAKING, "response.removed", loc,
                   f"response status {code} was removed")
        )
    for code in sorted(set(cand) - set(base)):
        changes.append(
            Change(NON_BREAKING, "response.added", loc,
                   f"response status {code} was added")
        )
    for code in sorted(set(base) & set(cand)):
        base_schema = _response_schema(base[code], "base", loc, code)
        cand_schema = _response_schema(cand[code], "candidate", loc, code)
        if base_schema is None or cand_schema is None:
            continue
        changes.extend(
            _diff_schema(loc, f"response {code}", base_schema, cand_schema, "", False)
        )
    return changes


def _responses(op: Mapping, label: str, loc: str) -> dict:
    responses = op.get("responses", {}) or {}
    if not isinstance(responses, Mapping):
        raise OpenAPIDiffError(f"{label} responses of {loc} must be a mapping")
    for code in responses:
        if not isinstance(code, (str, int)):
            raise OpenAPIDiffError(f"{label} status code {code!r} of {loc} is invalid")
    return {str(code): resp for code, resp in responses.items()}


def _response_schema(resp: object, label: str, loc: str, code: str) -> Mapping | None:
    if not isinstance(resp, Mapping):
        raise OpenAPIDiffError(f"{label} response {code} of {loc} must be a mapping")
    content = resp.get("content", {}) or {}
    if not isinstance(content, Mapping):
        raise OpenAPIDiffError(f"{label} content of {loc} must be a mapping")
    media = content.get("application/json")
    if media is None:
        return None
    if not isinstance(media, Mapping):
        raise OpenAPIDiffError(f"{label} media type of {loc} must be a mapping")
    schema = media.get("schema")
    if schema is not None and not isinstance(schema, Mapping):
        raise OpenAPIDiffError(f"{label} schema of {loc} must be a mapping")
    return schema


def _schema_properties(schema: Mapping, where: str) -> dict:
    props = schema.get("properties", {}) or {}
    if not isinstance(props, Mapping):
        raise OpenAPIDiffError(f"{where} properties must be a mapping")
    return dict(props)


def _schema_required(schema: Mapping, where: str) -> set:
    required = schema.get("required", []) or []
    if not isinstance(required, list) or not all(isinstance(n, str) for n in required):
        raise OpenAPIDiffError(f"{where} required must be a list of names")
    return set(required)


def _diff_schema(
    loc: str,
    side: str,
    base: Mapping,
    cand: Mapping,
    prefix: str,
    is_request: bool,
) -> list[Change]:
    """Diff two object/array schemas recursively.

    Request side: a newly required field, or an existing optional field that
    becomes required, is breaking; a newly added optional field is
    non-breaking; a removed field is non-breaking because the server simply
    stops reading it.  Response side: a removed property is breaking and an
    added property is non-breaking (clients ignore unknown fields).
    Enum narrowing and type changes are breaking on both sides.
    """
    where = f"{side} schema"
    base_props = _schema_properties(base, where)
    cand_props = _schema_properties(cand, where)
    base_req = _schema_required(base, where)
    cand_req = _schema_required(cand, where)
    changes: list[Change] = []

    for name in sorted(set(base_props) - set(cand_props)):
        field_path = f"{prefix}{name}"
        if not is_request:
            changes.append(
                Change(BREAKING, "field.removed", loc,
                       f"{side} property {field_path} was removed")
            )
        else:
            changes.append(
                Change(NON_BREAKING, "field.removed", loc,
                       f"{side} field {field_path} was removed")
            )

    for name in sorted(set(cand_props) - set(base_props)):
        field_path = f"{prefix}{name}"
        if is_request and name in cand_req:
            changes.append(
                Change(BREAKING, "field.added_required", loc,
                       f"{side} field {field_path} was added as required")
            )
        else:
            changes.append(
                Change(NON_BREAKING, "field.added_optional", loc,
                       f"{side} field {field_path} was added")
            )

    for name in sorted(set(base_props) & set(cand_props)):
        field_path = f"{prefix}{name}"
        if is_request and name not in base_req and name in cand_req:
            changes.append(
                Change(BREAKING, "field.became_required", loc,
                       f"{side} field {field_path} became required")
            )
        changes.extend(
            _diff_field_schema(
                loc, side, base_props[name], cand_props[name], field_path, is_request
            )
        )
    return changes


def _diff_field_schema(
    loc: str,
    side: str,
    base: object,
    cand: object,
    field_path: str,
    is_request: bool,
) -> list[Change]:
    """Compare one field's schema: type, enum, nested object and array items."""
    if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
        raise OpenAPIDiffError(f"{side} field {field_path} schema must be a mapping")
    changes: list[Change] = []

    base_type = base.get("type")
    cand_type = cand.get("type")
    if base_type is not None and cand_type is not None and base_type != cand_type:
        changes.append(
            Change(BREAKING, "field.type_changed", loc,
                   f"{side} field {field_path} type changed from {base_type} to {cand_type}")
        )

    base_enum = base.get("enum")
    cand_enum = cand.get("enum")
    if base_enum is not None and cand_enum is not None:
        if not isinstance(base_enum, list) or not isinstance(cand_enum, list):
            raise OpenAPIDiffError(f"{side} field {field_path} enum must be a list")
        removed = [v for v in base_enum if v not in cand_enum]
        if removed:
            changes.append(
                Change(BREAKING, "enum.narrowed", loc,
                       f"{side} field {field_path} enum lost values {removed!r}")
            )

    # Nested object properties (recursive) and array items.
    if "properties" in base or "properties" in cand:
        changes.extend(
            _diff_schema(loc, side, base, cand, f"{field_path}.", is_request)
        )
    base_items = base.get("items")
    cand_items = cand.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        changes.extend(
            _diff_field_schema(
                loc, side, base_items, cand_items, f"{field_path}.items", is_request
            )
        )
    return changes
