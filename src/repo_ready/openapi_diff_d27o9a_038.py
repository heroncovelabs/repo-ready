"""Compare two OpenAPI 3.x specs (a supported subset) and classify changes.

The comparator walks ``paths`` -> HTTP methods and reports:

* removed paths and removed methods (breaking);
* added or removed operation parameters, where a newly required parameter
  is breaking and a new optional parameter is non-breaking;
* request body schema fields: a newly required field or a removed field is
  breaking, an added optional field is non-breaking;
* response status codes that were removed (breaking) or added (non-breaking);
* response schema properties that were removed (breaking) or added
  (non-breaking);
* enums that were narrowed (values removed) (breaking) or widened
  (non-breaking).

Nested object schemas (``properties``) and array ``items`` are diffed
recursively; nested change paths use dotted names such as
``request.user.address.zip``.

``diff_openapi`` returns a :class:`DiffResult` holding change records sorted
by ``(kind_rank, path, message)`` and a ``has_breaking_changes`` verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_SEVERITY_RANK = {BREAKING: 0, NON_BREAKING: 1}


@dataclass(frozen=True, order=True)
class Change:
    """A single classified difference between base and candidate specs."""

    severity: str
    location: str
    message: str


@dataclass(frozen=True)
class DiffResult:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...] = ()

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _require_mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _mapping_or_empty(value: object, name: str) -> Mapping:
    if value is None:
        return {}
    return _require_mapping(value, name)


def _record(
    changes: list[Change], severity: str, location: str, message: str
) -> None:
    changes.append(Change(severity=severity, location=location, message=message))


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare two OpenAPI spec dicts and return classified changes.

    Raises ``TypeError`` when either spec (or a ``paths`` / ``components``
    section) is not a mapping, and ``ValueError`` when a spec lacks an
    ``openapi`` 3.x version string.
    """
    base_spec = _require_mapping(base, "base")
    candidate_spec = _require_mapping(candidate, "candidate")
    _check_version(base_spec, "base")
    _check_version(candidate_spec, "candidate")

    changes: list[Change] = []
    base_paths = _mapping_or_empty(base_spec.get("paths"), "base.paths")
    cand_paths = _mapping_or_empty(candidate_spec.get("paths"), "candidate.paths")
    base_components = _mapping_or_empty(base_spec.get("components"), "base.components")
    cand_components = _mapping_or_empty(
        candidate_spec.get("components"), "candidate.components"
    )

    for path in sorted(set(base_paths) - set(cand_paths)):
        _record(changes, BREAKING, path, f"path '{path}' was removed")
    for path in sorted(set(cand_paths) - set(base_paths)):
        _record(changes, NON_BREAKING, path, f"path '{path}' was added")

    for path in sorted(set(base_paths) & set(cand_paths)):
        base_item = _mapping_or_empty(base_paths[path], f"base.paths.{path}")
        cand_item = _mapping_or_empty(cand_paths[path], f"candidate.paths.{path}")
        base_ops = {m: base_item[m] for m in HTTP_METHODS if m in base_item}
        cand_ops = {m: cand_item[m] for m in HTTP_METHODS if m in cand_item}

        for method in sorted(set(base_ops) - set(cand_ops)):
            _record(
                changes,
                BREAKING,
                f"{method.upper()} {path}",
                f"operation {method.upper()} {path} was removed",
            )
        for method in sorted(set(cand_ops) - set(base_ops)):
            _record(
                changes,
                NON_BREAKING,
                f"{method.upper()} {path}",
                f"operation {method.upper()} {path} was added",
            )
        for method in sorted(set(base_ops) & set(cand_ops)):
            _diff_operation(
                changes,
                f"{method.upper()} {path}",
                _mapping_or_empty(base_ops[method], "operation"),
                _mapping_or_empty(cand_ops[method], "operation"),
                base_components,
                cand_components,
            )

    ordered = sorted(
        changes,
        key=lambda c: (_SEVERITY_RANK[c.severity], c.location, c.message),
    )
    return DiffResult(changes=tuple(ordered))


def _check_version(spec: Mapping, name: str) -> None:
    version = spec.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{name} spec must declare an OpenAPI 3.x 'openapi' version")


_MAX_DEPTH = 32
_SCHEMA_PREFIX = "#/components/"


def _resolve(obj: object, components: Mapping, section: str, seen: tuple = ()) -> Mapping:
    """Follow a local ``$ref`` into ``components[section]``; cycles raise."""
    if not isinstance(obj, Mapping):
        return {}
    ref = obj.get("$ref")
    if ref is None:
        return obj
    prefix = f"{_SCHEMA_PREFIX}{section}/"
    if not isinstance(ref, str) or not ref.startswith(prefix):
        raise ValueError(f"unsupported or non-local $ref: {ref!r}")
    if ref in seen:
        raise ValueError(f"cyclic $ref chain at {ref!r}")
    name = ref[len(prefix):]
    table = _mapping_or_empty(components.get(section), f"components.{section}")
    if name not in table:
        raise ValueError(f"unresolved $ref {ref!r}")
    return _resolve(table[name], components, section, seen + (ref,))


def _string_list(value: object, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{name} must be a list of strings")
    return list(value)


def _media_schema(content: object, name: str) -> Mapping | None:
    """Return the schema of the JSON (or first sorted) media type, if any."""
    table = _mapping_or_empty(content, name)
    if not table:
        return None
    key = "application/json" if "application/json" in table else sorted(table)[0]
    media = _mapping_or_empty(table[key], f"{name}.{key}")
    schema = media.get("schema")
    return schema if isinstance(schema, Mapping) else None


def _diff_enum(changes: list[Change], loc: str, base: Mapping, cand: Mapping) -> None:
    b_enum, c_enum = base.get("enum"), cand.get("enum")
    if isinstance(b_enum, list) and isinstance(c_enum, list):
        removed = [v for v in b_enum if v not in c_enum]
        added = [v for v in c_enum if v not in b_enum]
        if removed:
            values = ", ".join(sorted(repr(v) for v in removed))
            _record(changes, BREAKING, loc, f"enum narrowed at {loc}: removed {values}")
        if added:
            values = ", ".join(sorted(repr(v) for v in added))
            _record(changes, NON_BREAKING, loc, f"enum widened at {loc}: added {values}")
    elif isinstance(b_enum, list) and c_enum is None:
        _record(changes, NON_BREAKING, loc, f"enum constraint removed at {loc}")
    elif b_enum is None and isinstance(c_enum, list):
        _record(changes, BREAKING, loc, f"enum constraint added at {loc}")


def _diff_schema(
    changes: list[Change],
    loc: str,
    base_raw: object,
    cand_raw: object,
    direction: str,
    base_components: Mapping,
    cand_components: Mapping,
    depth: int = 0,
) -> None:
    """Diff two schemas. ``direction`` is ``request`` or ``response``.

    For requests a field that becomes required (or is added as required) breaks
    callers; for responses a removed or no-longer-guaranteed field breaks callers.
    """
    if depth > _MAX_DEPTH:
        return
    base = _resolve(base_raw, base_components, "schemas")
    cand = _resolve(cand_raw, cand_components, "schemas")

    b_type, c_type = base.get("type"), cand.get("type")
    if b_type is not None and c_type is not None and b_type != c_type:
        _record(changes, BREAKING, loc, f"type changed at {loc}: {b_type} -> {c_type}")

    _diff_enum(changes, loc, base, cand)

    b_props = _mapping_or_empty(base.get("properties"), f"{loc}.properties")
    c_props = _mapping_or_empty(cand.get("properties"), f"{loc}.properties")
    b_req = set(_string_list(base.get("required"), f"{loc}.required"))
    c_req = set(_string_list(cand.get("required"), f"{loc}.required"))
    request = direction == "request"

    for name in sorted(set(b_props) - set(c_props)):
        severity = NON_BREAKING if request else BREAKING
        _record(changes, severity, f"{loc}.{name}", f"field '{loc}.{name}' was removed")

    for name in sorted(set(c_props) - set(b_props)):
        field_loc = f"{loc}.{name}"
        if request and name in c_req:
            _record(changes, BREAKING, field_loc, f"new required field '{field_loc}'")
        else:
            _record(changes, NON_BREAKING, field_loc, f"optional field '{field_loc}' was added")

    for name in sorted(set(b_props) & set(c_props)):
        field_loc = f"{loc}.{name}"
        _diff_schema(
            changes, field_loc, b_props[name], c_props[name], direction,
            base_components, cand_components, depth + 1,
        )
        if name in c_req and name not in b_req:
            severity = BREAKING if request else NON_BREAKING
            _record(changes, severity, field_loc, f"field '{field_loc}' became required")
        elif name in b_req and name not in c_req:
            severity = NON_BREAKING if request else BREAKING
            _record(changes, severity, field_loc, f"field '{field_loc}' is no longer required")

    b_items, c_items = base.get("items"), cand.get("items")
    if isinstance(b_items, Mapping) and isinstance(c_items, Mapping):
        _diff_schema(
            changes, f"{loc}.items", b_items, c_items, direction,
            base_components, cand_components, depth + 1,
        )


def _diff_operation(
    changes: list[Change],
    loc: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_components: Mapping,
    cand_components: Mapping,
) -> None:
    _diff_parameters(changes, loc, base_op, cand_op, base_components, cand_components)
    _diff_request_body(changes, loc, base_op, cand_op, base_components, cand_components)
    _diff_responses(changes, loc, base_op, cand_op, base_components, cand_components)


def _parameters(op: Mapping, components: Mapping, name: str) -> dict:
    raw = op.get("parameters")
    if raw is None:
        return {}
    if not isinstance(raw, (list, tuple)):
        raise TypeError(f"{name} must be a list")
    result: dict = {}
    for item in raw:
        param = _resolve(item, components, "parameters")
        pname, pin = param.get("name"), param.get("in")
        if not isinstance(pname, str) or not isinstance(pin, str):
            raise ValueError(f"{name} entries need string 'name' and 'in'")
        result[(pin, pname)] = param
    return result


def _diff_parameters(
    changes: list[Change],
    loc: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_components: Mapping,
    cand_components: Mapping,
) -> None:
    b_params = _parameters(base_op, base_components, "parameters")
    c_params = _parameters(cand_op, cand_components, "parameters")
    for key in sorted(set(b_params) - set(c_params)):
        _record(changes, NON_BREAKING, loc, f"parameter '{key[1]}' ({key[0]}) was removed")
    for key in sorted(set(c_params) - set(b_params)):
        if c_params[key].get("required") is True:
            _record(changes, BREAKING, loc, f"new required parameter '{key[1]}' ({key[0]})")
        else:
            _record(changes, NON_BREAKING, loc, f"optional parameter '{key[1]}' ({key[0]}) was added")
    for key in sorted(set(b_params) & set(c_params)):
        b_req = b_params[key].get("required") is True
        c_req = c_params[key].get("required") is True
        param_loc = f"{loc} parameter {key[1]} ({key[0]})"
        if c_req and not b_req:
            _record(changes, BREAKING, param_loc, f"parameter '{key[1]}' ({key[0]}) became required")
        elif b_req and not c_req:
            _record(changes, NON_BREAKING, param_loc, f"parameter '{key[1]}' ({key[0]}) is no longer required")
        b_schema = b_params[key].get("schema")
        c_schema = c_params[key].get("schema")
        if isinstance(b_schema, Mapping) and isinstance(c_schema, Mapping):
            _diff_schema(
                changes, param_loc, b_schema, c_schema, "request",
                base_components, cand_components,
            )


def _request_body(op: Mapping, components: Mapping, name: str) -> tuple[bool, Mapping | None, bool]:
    """Return (present, schema, required) for an operation's request body."""
    body = _resolve(op.get("requestBody"), components, "requestBodies")
    if not body:
        return False, None, False
    schema = _media_schema(body.get("content"), f"{name}.requestBody.content")
    return True, schema, body.get("required") is True


def _diff_request_body(
    changes: list[Change],
    loc: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_components: Mapping,
    cand_components: Mapping,
) -> None:
    b_present, b_schema, _ = _request_body(base_op, base_components, "base")
    c_present, c_schema, c_required = _request_body(cand_op, cand_components, "candidate")
    if not b_present and c_present:
        severity = BREAKING if c_required else NON_BREAKING
        _record(changes, severity, loc, f"request body added at {loc}")
        return
    if b_present and not c_present:
        _record(changes, NON_BREAKING, loc, f"request body removed at {loc}")
        return
    if b_schema is not None and c_schema is not None:
        _diff_schema(
            changes, f"{loc} request", b_schema, c_schema, "request",
            base_components, cand_components,
        )


def _responses(op: Mapping, components: Mapping, name: str) -> dict:
    raw = _mapping_or_empty(op.get("responses"), f"{name}.responses")
    return {str(code): _resolve(resp, components, "responses") for code, resp in raw.items()}


def _diff_responses(
    changes: list[Change],
    loc: str,
    base_op: Mapping,
    cand_op: Mapping,
    base_components: Mapping,
    cand_components: Mapping,
) -> None:
    b_resp = _responses(base_op, base_components, "base")
    c_resp = _responses(cand_op, cand_components, "candidate")
    for code in sorted(set(b_resp) - set(c_resp)):
        _record(changes, BREAKING, loc, f"response status {code} was removed at {loc}")
    for code in sorted(set(c_resp) - set(b_resp)):
        _record(changes, NON_BREAKING, loc, f"response status {code} was added at {loc}")
    for code in sorted(set(b_resp) & set(c_resp)):
        b_schema = _media_schema(b_resp[code].get("content"), f"base.{loc}.{code}.content")
        c_schema = _media_schema(c_resp[code].get("content"), f"candidate.{loc}.{code}.content")
        if b_schema is not None and c_schema is not None:
            _diff_schema(
                changes, f"{loc} response {code}", b_schema, c_schema, "response",
                base_components, cand_components,
            )
