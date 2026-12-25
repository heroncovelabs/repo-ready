"""Breaking-change comparator for a subset of OpenAPI 3.x documents.

``compare_specs(base, candidate)`` walks two parsed OpenAPI dictionaries and
reports changes across:

* paths and HTTP methods (removed operations are breaking, added ones are not);
* parameters (a newly required parameter, or an existing optional one that
  becomes required, is breaking; a removed parameter is breaking);
* request body schema properties (a new required field or a newly required
  existing field is breaking; an added optional field, or a removed request
  field that servers simply stop reading, is not);
* enum values (a narrowed enum is breaking, a widened enum is not);
* response status codes (a removed status code is breaking, an added one is
  not) and response schema properties (a removed property is breaking, an
  added one is not).

Schemas are compared recursively through ``properties`` and ``items``, so
nested schema diffs are reported with a dotted/bracketed location.

Results are :class:`BreakingChange` records sorted by ``(location, kind,
detail)`` so output is deterministic.  ``has_breaking_changes`` is the gate
verdict: true when at least one record is breaking.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

_MAX_DEPTH = 64


@dataclass(frozen=True, order=True)
class BreakingChange:
    """One detected difference between two specs."""

    location: str
    kind: str
    severity: str
    detail: str


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the boolean gate verdict."""

    changes: tuple[BreakingChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.severity == BREAKING for change in self.changes)

    @property
    def breaking(self) -> tuple[BreakingChange, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def non_breaking(self) -> tuple[BreakingChange, ...]:
        return tuple(c for c in self.changes if c.severity == NON_BREAKING)


def compare_specs(base: Any, candidate: Any) -> DiffReport:
    """Compare two OpenAPI dicts and return a :class:`DiffReport`.

    Raises ``TypeError`` when either argument is not a mapping and
    ``ValueError`` when either lacks a ``paths`` mapping.
    """
    base_paths = _paths_of(base, "base")
    candidate_paths = _paths_of(candidate, "candidate")

    changes: list[BreakingChange] = []
    for path in sorted(set(base_paths) | set(candidate_paths)):
        location = path
        if path not in candidate_paths:
            changes.append(_change(location, "path.removed", BREAKING,
                                   "path removed"))
            continue
        if path not in base_paths:
            changes.append(_change(location, "path.added", NON_BREAKING,
                                   "path added"))
            continue
        _compare_path_item(path, base_paths[path], candidate_paths[path], changes)

    ordered = tuple(sorted(changes))
    return DiffReport(changes=ordered)


def _paths_of(spec: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping, got {type(spec).__name__}")
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} spec must contain a 'paths' mapping")
    return paths


def _change(location: str, kind: str, severity: str, detail: str) -> BreakingChange:
    return BreakingChange(location=location, kind=kind, severity=severity, detail=detail)


def _compare_path_item(
    path: str, base: Any, candidate: Any, changes: list[BreakingChange]
) -> None:
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        return
    base_ops = {m: base[m] for m in HTTP_METHODS if m in base}
    cand_ops = {m: candidate[m] for m in HTTP_METHODS if m in candidate}
    for method in sorted(set(base_ops) | set(cand_ops)):
        location = f"{method.upper()} {path}"
        if method not in cand_ops:
            changes.append(_change(location, "operation.removed", BREAKING,
                                   "operation removed"))
            continue
        if method not in base_ops:
            changes.append(_change(location, "operation.added", NON_BREAKING,
                                   "operation added"))
            continue
        _compare_operation(location, base_ops[method], cand_ops[method], changes)


# ---- operations -------------------------------------------------------------

def _compare_operation(
    location: str, base: Any, candidate: Any, changes: list[BreakingChange]
) -> None:
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        return
    _compare_parameters(location, base, candidate, changes)
    _compare_request_body(location, base, candidate, changes)
    _compare_responses(location, base, candidate, changes)


def _parameters(op: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    params = op.get("parameters") or []
    if not isinstance(params, list):
        return result
    for param in params:
        if not isinstance(param, Mapping):
            continue
        name = param.get("name")
        where = param.get("in")
        if isinstance(name, str) and isinstance(where, str):
            result[(where, name)] = param
    return result


def _compare_parameters(
    location: str, base: Mapping[str, Any], candidate: Mapping[str, Any],
    changes: list[BreakingChange],
) -> None:
    base_params = _parameters(base)
    cand_params = _parameters(candidate)
    for key in sorted(set(base_params) | set(cand_params)):
        where, name = key
        loc = f"{location} parameter {where}:{name}"
        if key not in cand_params:
            changes.append(_change(loc, "parameter.removed", BREAKING,
                                   "parameter removed"))
            continue
        cand_required = bool(cand_params[key].get("required", False))
        if key not in base_params:
            if cand_required:
                changes.append(_change(loc, "parameter.required_added", BREAKING,
                                       "new required parameter"))
            else:
                changes.append(_change(loc, "parameter.added", NON_BREAKING,
                                       "new optional parameter"))
            continue
        base_required = bool(base_params[key].get("required", False))
        if cand_required and not base_required:
            changes.append(_change(loc, "parameter.became_required", BREAKING,
                                   "optional parameter became required"))
        elif base_required and not cand_required:
            changes.append(_change(loc, "parameter.became_optional", NON_BREAKING,
                                   "required parameter became optional"))
        _compare_schema(
            f"{loc} schema",
            base_params[key].get("schema"),
            cand_params[key].get("schema"),
            changes,
            request=True,
            depth=0,
        )


def _request_schema(op: Mapping[str, Any]) -> tuple[Any, bool]:
    body = op.get("requestBody")
    if not isinstance(body, Mapping):
        return None, False
    content = body.get("content")
    if not isinstance(content, Mapping):
        return None, bool(body.get("required", False))
    for media in content.values():
        if isinstance(media, Mapping) and "schema" in media:
            return media["schema"], bool(body.get("required", False))
    return None, bool(body.get("required", False))


def _compare_request_body(
    location: str, base: Mapping[str, Any], candidate: Mapping[str, Any],
    changes: list[BreakingChange],
) -> None:
    base_schema, base_req = _request_schema(base)
    cand_schema, cand_req = _request_schema(candidate)
    loc = f"{location} requestBody"
    if base_schema is None and cand_schema is None:
        if cand_req and not base_req:
            changes.append(_change(loc, "requestBody.required_added", BREAKING,
                                   "request body became required"))
        return
    if base_schema is None:
        if cand_req:
            changes.append(_change(loc, "requestBody.required_added", BREAKING,
                                   "new required request body"))
        else:
            changes.append(_change(loc, "requestBody.added", NON_BREAKING,
                                   "new optional request body"))
        return
    if cand_schema is None:
        changes.append(_change(loc, "requestBody.removed", BREAKING,
                               "request body removed"))
        return
    if cand_req and not base_req:
        changes.append(_change(loc, "requestBody.required_added", BREAKING,
                               "request body became required"))
    _compare_schema(f"{loc} schema", base_schema, cand_schema, changes,
                    request=True, depth=0)


def _compare_responses(
    location: str, base: Mapping[str, Any], candidate: Mapping[str, Any],
    changes: list[BreakingChange],
) -> None:
    base_resp = _responses(base)
    cand_resp = _responses(candidate)
    for code in sorted(set(base_resp) | set(cand_resp)):
        loc = f"{location} response {code}"
        if code not in cand_resp:
            changes.append(_change(loc, "response.removed", BREAKING,
                                   "status code removed"))
            continue
        if code not in base_resp:
            changes.append(_change(loc, "response.added", NON_BREAKING,
                                   "status code added"))
            continue
        base_schema = _response_schema(base_resp[code])
        cand_schema = _response_schema(cand_resp[code])
        if base_schema is not None and cand_schema is not None:
            _compare_schema(f"{loc} schema", base_schema, cand_schema, changes,
                            request=False, depth=0)


def _responses(op: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    responses = op.get("responses")
    if not isinstance(responses, Mapping):
        return {}
    return {str(code): resp for code, resp in responses.items()
            if isinstance(resp, Mapping)}


def _response_schema(response: Mapping[str, Any]) -> Any:
    content = response.get("content")
    if not isinstance(content, Mapping):
        return None
    for media in content.values():
        if isinstance(media, Mapping) and "schema" in media:
            return media["schema"]
    return None


# ---- schemas ----------------------------------------------------------------

def _compare_schema(
    location: str, base: Any, candidate: Any, changes: list[BreakingChange],
    *, request: bool, depth: int,
) -> None:
    """Recursively diff two schema objects.

    ``request`` is true for request-side schemas: there a new required field
    breaks clients, while on the response side a removed property breaks
    clients instead.  Enum narrowing breaks on both sides.
    """
    if depth > _MAX_DEPTH:
        return
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        return

    _compare_enum(location, base, candidate, changes)

    base_props = _properties(base)
    cand_props = _properties(candidate)
    base_required = _required_set(base)
    cand_required = _required_set(candidate)

    for name in sorted(set(base_props) | set(cand_props)):
        loc = f"{location}.{name}"
        if name not in cand_props:
            if request:
                changes.append(_change(loc, "field.removed", NON_BREAKING,
                                       "request field removed"))
            else:
                changes.append(_change(loc, "field.removed", BREAKING,
                                       "response property removed"))
            continue
        if name not in base_props:
            if request and name in cand_required:
                changes.append(_change(loc, "field.required_added", BREAKING,
                                       "new required request field"))
            else:
                changes.append(_change(loc, "field.added", NON_BREAKING,
                                       "new optional field"))
            _compare_schema(loc, None, cand_props[name], changes,
                            request=request, depth=depth + 1)
            continue
        if request and name in cand_required and name not in base_required:
            changes.append(_change(loc, "field.became_required", BREAKING,
                                   "optional request field became required"))
        elif not request and name in base_required and name not in cand_required:
            changes.append(_change(loc, "field.became_optional", NON_BREAKING,
                                   "required response field became optional"))
        _compare_schema(loc, base_props[name], cand_props[name], changes,
                        request=request, depth=depth + 1)

    base_items = base.get("items")
    cand_items = candidate.get("items")
    if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
        _compare_schema(f"{location}[]", base_items, cand_items, changes,
                        request=request, depth=depth + 1)


def _properties(schema: Mapping[str, Any]) -> dict[str, Any]:
    props = schema.get("properties")
    if not isinstance(props, Mapping):
        return {}
    return {str(k): v for k, v in props.items()}


def _required_set(schema: Mapping[str, Any]) -> frozenset[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return frozenset()
    return frozenset(item for item in required if isinstance(item, str))


def _compare_enum(
    location: str, base: Mapping[str, Any], candidate: Mapping[str, Any],
    changes: list[BreakingChange],
) -> None:
    base_enum = base.get("enum")
    cand_enum = candidate.get("enum")
    if not isinstance(base_enum, list) or not isinstance(cand_enum, list):
        return
    removed = [v for v in base_enum if v not in cand_enum]
    added = [v for v in cand_enum if v not in base_enum]
    if removed:
        changes.append(_change(
            f"{location} enum", "enum.narrowed", BREAKING,
            "enum values removed: " + ", ".join(sorted(repr(v) for v in removed)),
        ))
    if added:
        changes.append(_change(
            f"{location} enum", "enum.widened", NON_BREAKING,
            "enum values added: " + ", ".join(sorted(repr(v) for v in added)),
        ))
