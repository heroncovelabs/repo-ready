"""Compare two OpenAPI 3.x documents (subset) and classify changes as breaking.

Pure standard library.  :func:`compare_openapi` walks a base and a candidate
document and returns an :class:`OpenApiDiffReport` holding one
:class:`OpenApiChange` per difference, sorted deterministically, plus the
boolean gate verdict :attr:`OpenApiDiffReport.has_breaking_changes`.

Compared: paths, HTTP methods, parameters (path-level parameters are merged
with operation-level ones, keyed by ``(in, name)``), request bodies, response
status codes, and the object/array/enum/type structure of request and
response schemas.  ``$ref`` and the combinators (``allOf``, ``oneOf``, ...)
are not resolved.

Breaking (``breaking=True``):

``endpoint_removed``
    A path or method disappeared.
``parameter_required_added``
    A parameter became required, or was added as required.
``request_body_required_added``
    A request body became required, or was added as required.
``response_removed``
    A response status code disappeared.
``field_required_added`` (request schemas)
    A request field became required, or was added as required.
``field_removed`` (response schemas)
    A response property disappeared.
``field_required_removed`` (response schemas)
    A response property stopped being guaranteed.
``type_narrowed``
    A schema lost an accepted type.
``enum_narrowed``
    A schema lost enum values, or gained an ``enum`` where none was.

Non-breaking (``breaking=False``): ``endpoint_added``, ``parameter_added``,
``parameter_removed``, ``parameter_required_removed``,
``request_body_added`` (optional), ``request_body_removed``, ``response_added``,
``field_added`` (optional request field, or any response field),
``field_required_removed`` (request), ``field_required_added`` (response),
``type_widened`` and ``enum_widened``.

Breaking-ness of schema changes depends on direction: a removed response
property breaks clients, while a removed request property does not.

Each record's ``path`` is the API path (for example ``/users/{id}``),
``method`` is the lower-case HTTP method or ``""`` for path-level records,
``location`` is ``endpoint``, ``parameter``, ``request``, or ``response``, and
``subject`` names the thing that changed (``query:limit``, ``200``,
``user.name``, ``items[]``).  Records are sorted by
``(path, method, location, subject, kind, detail)``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "OpenApiChange",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: HTTP methods that are treated as operations on a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document."""

    kind: str
    breaking: bool
    path: str
    method: str
    location: str
    subject: str
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[OpenApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare two OpenAPI documents and classify every difference.

    Raises ``TypeError`` when either document is not a mapping.
    """
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("base and candidate must be mappings")
    out: list[OpenApiChange] = []
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))
    for path in sorted(set(base_paths) | set(cand_paths)):
        base_item = _mapping(base_paths.get(path))
        cand_item = _mapping(cand_paths.get(path))
        if path not in cand_paths:
            for method in _methods(base_item):
                _emit(out, "endpoint_removed", True, path, method, "endpoint", "", f"{method.upper()} removed")
            continue
        if path not in base_paths:
            for method in _methods(cand_item):
                _emit(out, "endpoint_added", False, path, method, "endpoint", "", f"{method.upper()} added")
            continue
        for method in sorted(set(_methods(base_item)) | set(_methods(cand_item))):
            if method not in cand_item:
                _emit(out, "endpoint_removed", True, path, method, "endpoint", "", f"{method.upper()} removed")
            elif method not in base_item:
                _emit(out, "endpoint_added", False, path, method, "endpoint", "", f"{method.upper()} added")
            else:
                _diff_operation(out, path, method, base_item, cand_item)
    out.sort(key=lambda c: (c.path, c.method, c.location, c.subject, c.kind, c.detail))
    return OpenApiDiffReport(changes=tuple(out))


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _methods(path_item: Mapping) -> list[str]:
    return [m for m in HTTP_METHODS if m in path_item and isinstance(path_item[m], Mapping)]


def _emit(out, kind, breaking, path, method, location, subject, detail) -> None:
    out.append(OpenApiChange(kind, bool(breaking), path, method, location, subject, detail))


def _join(prefix: str, name: str) -> str:
    if not prefix:
        return name
    if name.startswith("["):
        return prefix + name
    return prefix + "." + name


def _merged_parameters(path_item: Mapping, operation: Mapping) -> dict:
    merged: dict = {}
    for source in (path_item, operation):
        params = source.get("parameters")
        if not isinstance(params, list):
            continue
        for param in params:
            if isinstance(param, Mapping) and "name" in param and "in" in param:
                merged[(str(param["in"]), str(param["name"]))] = param
    return merged


def _diff_operation(out, path, method, base_item, cand_item) -> None:
    base_op = base_item[method]
    cand_op = cand_item[method]

    # Parameters
    base_params = _merged_parameters(base_item, base_op)
    cand_params = _merged_parameters(cand_item, cand_op)
    for key in sorted(set(base_params) | set(cand_params)):
        where, name = key
        subject = f"{where}:{name}"
        old = base_params.get(key)
        new = cand_params.get(key)
        if old is None:
            if new.get("required") is True:
                _emit(out, "parameter_required_added", True, path, method, "parameter", subject,
                      "required parameter added")
            else:
                _emit(out, "parameter_added", False, path, method, "parameter", subject,
                      "parameter added")
            continue
        if new is None:
            _emit(out, "parameter_removed", False, path, method, "parameter", subject,
                  "parameter removed")
            continue
        was_required = old.get("required") is True
        is_required = new.get("required") is True
        if is_required and not was_required:
            _emit(out, "parameter_required_added", True, path, method, "parameter", subject,
                  "parameter became required")
        elif was_required and not is_required:
            _emit(out, "parameter_required_removed", False, path, method, "parameter", subject,
                  "parameter no longer required")
        _diff_schema(out, old.get("schema"), new.get("schema"), path=path, method=method,
                     location="parameter", direction="request", subject=subject)

    # Request body
    base_body = _mapping(base_op.get("requestBody"))
    cand_body = _mapping(cand_op.get("requestBody"))
    if not base_body and cand_body:
        _emit(out, "request_body_added", cand_body.get("required") is True, path, method,
              "request", "", "request body added")
    elif base_body and not cand_body:
        _emit(out, "request_body_removed", False, path, method, "request", "", "request body removed")
    elif base_body and cand_body:
        if cand_body.get("required") is True and base_body.get("required") is not True:
            _emit(out, "request_body_required_added", True, path, method, "request", "",
                  "request body became required")
        _diff_content(out, base_body, cand_body, path=path, method=method,
                      location="request", direction="request", subject="")

    # Responses
    base_resp = _mapping(base_op.get("responses"))
    cand_resp = _mapping(cand_op.get("responses"))
    for code in sorted(set(base_resp) | set(cand_resp), key=str):
        code_s = str(code)
        if code not in cand_resp:
            _emit(out, "response_removed", True, path, method, "response", code_s,
                  f"status {code_s} removed")
        elif code not in base_resp:
            _emit(out, "response_added", False, path, method, "response", code_s,
                  f"status {code_s} added")
        else:
            _diff_content(out, _mapping(base_resp[code]), _mapping(cand_resp[code]), path=path,
                          method=method, location="response", direction="response", subject=code_s)


def _diff_content(out, base_obj: Mapping, cand_obj: Mapping, *, path, method, location,
                  direction, subject) -> None:
    base_content = _mapping(base_obj.get("content"))
    cand_content = _mapping(cand_obj.get("content"))
    for media in sorted(set(base_content) & set(cand_content)):
        _diff_schema(out, _mapping(base_content[media]).get("schema"),
                     _mapping(cand_content[media]).get("schema"), path=path, method=method,
                     location=location, direction=direction, subject=subject)


def _schema_types(schema: Mapping):
    value = schema.get("type")
    if isinstance(value, str):
        return {value}
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return set(value)
    return None


def _enum_keys(schema: Mapping):
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {json.dumps(v, sort_keys=True) for v in values}


def _diff_schema(out, old, new, *, path, method, location, direction, subject) -> None:
    """Diff two schemas.  ``direction`` is ``request`` or ``response``."""
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        return
    old_types = _schema_types(old)
    new_types = _schema_types(new)
    if old_types is not None and new_types is not None:
        removed = old_types - new_types
        added = new_types - old_types
        if removed:
            _emit(out, "type_narrowed", True, path, method, location, subject,
                  f"type no longer accepts {sorted(removed)}")
        if added:
            _emit(out, "type_widened", False, path, method, location, subject,
                  f"type now accepts {sorted(added)}")

    old_enum = _enum_keys(old)
    new_enum = _enum_keys(new)
    if old_enum is None and new_enum is not None:
        _emit(out, "enum_narrowed", True, path, method, location, subject, "enum introduced")
    elif old_enum is not None and new_enum is None:
        _emit(out, "enum_widened", False, path, method, location, subject, "enum removed")
    elif old_enum is not None and new_enum is not None:
        if old_enum - new_enum:
            _emit(out, "enum_narrowed", True, path, method, location, subject,
                  f"enum values removed {sorted(old_enum - new_enum)}")
        if new_enum - old_enum:
            _emit(out, "enum_widened", False, path, method, location, subject,
                  f"enum values added {sorted(new_enum - old_enum)}")

    old_props = _mapping(old.get("properties"))
    new_props = _mapping(new.get("properties"))
    old_req = {r for r in old.get("required", []) if isinstance(r, str)} if isinstance(
        old.get("required"), list) else set()
    new_req = {r for r in new.get("required", []) if isinstance(r, str)} if isinstance(
        new.get("required"), list) else set()
    for name in sorted(set(old_props) | set(new_props) | old_req | new_req):
        field = _join(subject, name)
        in_old = name in old_props
        in_new = name in new_props
        newly_required = name in new_req and name not in old_req
        no_longer_required = name in old_req and name not in new_req
        if in_new and not in_old:
            if newly_required and direction == "request":
                _emit(out, "field_required_added", True, path, method, location, field,
                      "required field added")
            else:
                _emit(out, "field_added", False, path, method, location, field, "field added")
        elif in_old and not in_new:
            _emit(out, "field_removed", direction == "response", path, method, location, field,
                  "field removed")
        else:
            if newly_required:
                _emit(out, "field_required_added", direction == "request", path, method, location,
                      field, "field became required")
            if no_longer_required:
                _emit(out, "field_required_removed", direction == "response", path, method,
                      location, field, "field no longer required")
        if in_old and in_new:
            _diff_schema(out, old_props[name], new_props[name], path=path, method=method,
                         location=location, direction=direction, subject=field)

    if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
        _diff_schema(out, old["items"], new["items"], path=path, method=method, location=location,
                     direction=direction, subject=_join(subject, "[]"))
    if isinstance(old.get("additionalProperties"), Mapping) and isinstance(
            new.get("additionalProperties"), Mapping):
        _diff_schema(out, old["additionalProperties"], new["additionalProperties"], path=path,
                     method=method, location=location, direction=direction,
                     subject=_join(subject, "*"))
