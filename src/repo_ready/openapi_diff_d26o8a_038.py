"""Compare two OpenAPI 3.x spec subsets and classify breaking changes.

The comparator understands a deliberately small subset of OpenAPI:

* ``paths`` -> path item -> HTTP method operations (``get``, ``put``, ...)
* operation ``parameters`` (matched by ``(name, in)``) with ``required``
* ``requestBody`` -> ``content`` -> media type -> ``schema``
* ``responses`` keyed by status code
* schemas: ``properties``, ``required``, ``enum``, ``items`` and nested
  ``properties`` (recursively compared)

Classification rules (a change is *breaking* when a client written against
the base spec may fail against the candidate spec):

* removed path, removed operation, removed response status code: breaking
* removed parameter, parameter becoming required, new required parameter: breaking
* new required request-body field, newly required schema property: breaking
* removed response property: breaking
* enum narrowed (a base value disappeared): breaking
* removed request-body / response media type: breaking
* additive optional fields / parameters / paths / operations: non-breaking

Results are returned as :class:`Change` records sorted by
``(path, method, kind, location)`` so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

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

# Change kinds.
PATH_REMOVED = "path-removed"
OPERATION_REMOVED = "operation-removed"
PARAMETER_REMOVED = "parameter-removed"
PARAMETER_REQUIRED_ADDED = "parameter-required-added"
PARAMETER_ADDED = "parameter-added"
PARAMETER_REQUIRED_CHANGED = "parameter-required-changed"
REQUEST_MEDIA_REMOVED = "request-media-removed"
REQUEST_BODY_REQUIRED_ADDED = "request-body-required-added"
REQUEST_BODY_ADDED = "request-body-added"
REQUEST_FIELD_REQUIRED_ADDED = "request-field-required-added"
REQUEST_FIELD_ADDED = "request-field-added"
REQUEST_FIELD_REMOVED = "request-field-removed"
RESPONSE_REMOVED = "response-removed"
RESPONSE_ADDED = "response-added"
RESPONSE_MEDIA_REMOVED = "response-media-removed"
RESPONSE_PROPERTY_REMOVED = "response-property-removed"
RESPONSE_PROPERTY_ADDED = "response-property-added"
ENUM_NARROWED = "enum-narrowed"
ENUM_WIDENED = "enum-widened"
PATH_ADDED = "path-added"
OPERATION_ADDED = "operation-added"

_BREAKING_KINDS = frozenset(
    {
        PATH_REMOVED,
        OPERATION_REMOVED,
        PARAMETER_REMOVED,
        PARAMETER_REQUIRED_ADDED,
        PARAMETER_REQUIRED_CHANGED,
        REQUEST_MEDIA_REMOVED,
        REQUEST_BODY_REQUIRED_ADDED,
        REQUEST_FIELD_REQUIRED_ADDED,
        REQUEST_FIELD_REMOVED,
        RESPONSE_REMOVED,
        RESPONSE_MEDIA_REMOVED,
        RESPONSE_PROPERTY_REMOVED,
        ENUM_NARROWED,
    }
)


@dataclass(frozen=True)
class Change:
    """One classified difference between base and candidate specs."""

    kind: str
    severity: str
    path: str
    method: str
    location: str
    message: str

    def sort_key(self) -> tuple[str, str, str, str]:
        return (self.path, self.method, self.kind, self.location)


@dataclass(frozen=True)
class DiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[Change, ...]

    @property
    def breaking(self) -> tuple[Change, ...]:
        return tuple(c for c in self.changes if c.severity == BREAKING)

    @property
    def has_breaking_changes(self) -> bool:
        return any(c.severity == BREAKING for c in self.changes)


def _as_mapping(value: object, where: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _check_spec(spec: object, label: str) -> Mapping:
    if not isinstance(spec, Mapping):
        raise TypeError(f"{label} spec must be a mapping")
    version = spec.get("openapi")
    if not isinstance(version, str) or not version.startswith("3."):
        raise ValueError(f"{label} spec must declare an OpenAPI 3.x 'openapi' version")
    return spec


def _make(kind: str, path: str, method: str, location: str, message: str) -> Change:
    severity = BREAKING if kind in _BREAKING_KINDS else NON_BREAKING
    return Change(kind, severity, path, method, location, message)


def _schema_required(schema: Mapping) -> frozenset[str]:
    required = schema.get("required") or ()
    if isinstance(required, str) or not isinstance(required, (list, tuple)):
        return frozenset()
    return frozenset(str(r) for r in required)


def _compare_schema(
    base: object,
    cand: object,
    path: str,
    method: str,
    location: str,
    *,
    request: bool,
    out: list[Change],
) -> None:
    """Compare two schemas recursively.

    ``request`` selects request semantics (new required fields break) or
    response semantics (removed properties break).
    """
    base_m = _as_mapping(base, f"{location} schema")
    cand_m = _as_mapping(cand, f"{location} schema")

    base_enum = base_m.get("enum")
    cand_enum = cand_m.get("enum")
    if isinstance(base_enum, (list, tuple)) and isinstance(cand_enum, (list, tuple)):
        removed = [v for v in base_enum if v not in cand_enum]
        added = [v for v in cand_enum if v not in base_enum]
        if removed:
            out.append(
                _make(
                    ENUM_NARROWED,
                    path,
                    method,
                    location,
                    f"enum at {location} lost values {removed!r}",
                )
            )
        if added:
            out.append(
                _make(
                    ENUM_WIDENED,
                    path,
                    method,
                    location,
                    f"enum at {location} gained values {added!r}",
                )
            )

    base_props = _as_mapping(base_m.get("properties"), f"{location} properties")
    cand_props = _as_mapping(cand_m.get("properties"), f"{location} properties")
    base_req = _schema_required(base_m)
    cand_req = _schema_required(cand_m)

    for name in sorted(set(base_props) - set(cand_props)):
        kind = REQUEST_FIELD_REMOVED if request else RESPONSE_PROPERTY_REMOVED
        out.append(
            _make(kind, path, method, f"{location}.{name}",
                  f"property {name!r} removed at {location}")
        )

    for name in sorted(set(cand_props) - set(base_props)):
        if request:
            if name in cand_req:
                kind = REQUEST_FIELD_REQUIRED_ADDED
            else:
                kind = REQUEST_FIELD_ADDED
        else:
            kind = RESPONSE_PROPERTY_ADDED
        out.append(
            _make(kind, path, method, f"{location}.{name}",
                  f"property {name!r} added at {location}")
        )

    for name in sorted(set(base_props) & set(cand_props)):
        if request and name in cand_req and name not in base_req:
            out.append(
                _make(REQUEST_FIELD_REQUIRED_ADDED, path, method,
                      f"{location}.{name}",
                      f"property {name!r} became required at {location}")
            )
        _compare_schema(
            base_props[name],
            cand_props[name],
            path,
            method,
            f"{location}.{name}",
            request=request,
            out=out,
        )

    base_items = base_m.get("items")
    cand_items = cand_m.get("items")
    if base_items is not None and cand_items is not None:
        _compare_schema(
            base_items,
            cand_items,
            path,
            method,
            f"{location}[]",
            request=request,
            out=out,
        )


def _param_key(param: Mapping) -> tuple[str, str]:
    return (str(param.get("name")), str(param.get("in")))


def _parameters(op: Mapping, where: str) -> dict[tuple[str, str], Mapping]:
    raw = op.get("parameters") or ()
    if isinstance(raw, str) or not isinstance(raw, (list, tuple)):
        raise TypeError(f"{where} parameters must be a list")
    result: dict[tuple[str, str], Mapping] = {}
    for item in raw:
        param = _as_mapping(item, f"{where} parameter")
        result[_param_key(param)] = param
    return result


def _compare_parameters(
    base_op: Mapping, cand_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    base_params = _parameters(base_op, f"{path} {method}")
    cand_params = _parameters(cand_op, f"{path} {method}")

    for key in sorted(set(base_params) - set(cand_params)):
        name, where = key
        out.append(
            _make(PARAMETER_REMOVED, path, method, f"param:{where}:{name}",
                  f"parameter {name!r} (in {where}) removed")
        )

    for key in sorted(set(cand_params) - set(base_params)):
        name, where = key
        param = cand_params[key]
        if param.get("required") is True:
            kind = PARAMETER_REQUIRED_ADDED
            text = f"new required parameter {name!r} (in {where})"
        else:
            kind = PARAMETER_ADDED
            text = f"new optional parameter {name!r} (in {where})"
        out.append(_make(kind, path, method, f"param:{where}:{name}", text))

    for key in sorted(set(base_params) & set(cand_params)):
        name, where = key
        was = base_params[key].get("required") is True
        now = cand_params[key].get("required") is True
        if now and not was:
            out.append(
                _make(PARAMETER_REQUIRED_CHANGED, path, method,
                      f"param:{where}:{name}",
                      f"parameter {name!r} (in {where}) became required")
            )
        # Parameter values are sent by the client, so the schema is compared
        # with request semantics (narrowed enums break, widened ones do not).
        _compare_schema(
            base_params[key].get("schema"),
            cand_params[key].get("schema"),
            path,
            method,
            f"param:{where}:{name}",
            request=True,
            out=out,
        )


def _compare_request_body(
    base_op: Mapping, cand_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    base_rb = _as_mapping(base_op.get("requestBody"), f"{path} {method} requestBody")
    cand_rb = _as_mapping(cand_op.get("requestBody"), f"{path} {method} requestBody")
    if not base_rb and not cand_rb:
        return
    if not base_rb:
        kind = REQUEST_BODY_REQUIRED_ADDED if cand_rb.get("required") is True else REQUEST_BODY_ADDED
        out.append(_make(kind, path, method, "requestBody", "request body added"))
        return
    if not cand_rb:
        out.append(
            _make(REQUEST_MEDIA_REMOVED, path, method, "requestBody",
                  "request body removed")
        )
        return
    if cand_rb.get("required") is True and base_rb.get("required") is not True:
        out.append(
            _make(REQUEST_BODY_REQUIRED_ADDED, path, method, "requestBody",
                  "request body became required")
        )
    _compare_content(
        base_rb.get("content"), cand_rb.get("content"), path, method,
        "requestBody", request=True, out=out,
    )


def _compare_content(
    base_content: object,
    cand_content: object,
    path: str,
    method: str,
    location: str,
    *,
    request: bool,
    out: list[Change],
) -> None:
    base_c = _as_mapping(base_content, f"{path} {method} {location} content")
    cand_c = _as_mapping(cand_content, f"{path} {method} {location} content")
    removed_kind = REQUEST_MEDIA_REMOVED if request else RESPONSE_MEDIA_REMOVED
    for media in sorted(set(base_c) - set(cand_c)):
        out.append(
            _make(removed_kind, path, method, f"{location}:{media}",
                  f"media type {media!r} removed from {location}")
        )
    for media in sorted(set(base_c) & set(cand_c)):
        base_media = _as_mapping(base_c[media], f"{location} {media}")
        cand_media = _as_mapping(cand_c[media], f"{location} {media}")
        _compare_schema(
            base_media.get("schema"),
            cand_media.get("schema"),
            path,
            method,
            f"{location}:{media}",
            request=request,
            out=out,
        )


def _compare_responses(
    base_op: Mapping, cand_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    base_r = _as_mapping(base_op.get("responses"), f"{path} {method} responses")
    cand_r = _as_mapping(cand_op.get("responses"), f"{path} {method} responses")
    for code in sorted(set(base_r) - set(cand_r), key=str):
        out.append(
            _make(RESPONSE_REMOVED, path, method, f"response:{code}",
                  f"response status {code} removed")
        )
    for code in sorted(set(cand_r) - set(base_r), key=str):
        out.append(
            _make(RESPONSE_ADDED, path, method, f"response:{code}",
                  f"response status {code} added")
        )
    for code in sorted(set(base_r) & set(cand_r), key=str):
        base_resp = _as_mapping(base_r[code], f"{path} {method} response {code}")
        cand_resp = _as_mapping(cand_r[code], f"{path} {method} response {code}")
        _compare_content(
            base_resp.get("content"), cand_resp.get("content"), path, method,
            f"response:{code}", request=False, out=out,
        )


def _compare_operation(
    base_op: Mapping, cand_op: Mapping, path: str, method: str, out: list[Change]
) -> None:
    _compare_parameters(base_op, cand_op, path, method, out)
    _compare_request_body(base_op, cand_op, path, method, out)
    _compare_responses(base_op, cand_op, path, method, out)


def _operations(item: Mapping, where: str) -> dict[str, Mapping]:
    ops: dict[str, Mapping] = {}
    for method in HTTP_METHODS:
        if method in item:
            ops[method] = _as_mapping(item[method], f"{where} {method}")
    return ops


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Compare two OpenAPI 3.x spec subsets and return a :class:`DiffReport`.

    Raises ``TypeError`` for non-mapping specs and ``ValueError`` when a spec
    lacks an OpenAPI 3.x ``openapi`` version string.
    """
    base_spec = _check_spec(base, "base")
    cand_spec = _check_spec(candidate, "candidate")
    base_paths = _as_mapping(base_spec.get("paths"), "base paths")
    cand_paths = _as_mapping(cand_spec.get("paths"), "candidate paths")

    out: list[Change] = []
    for path in sorted(set(base_paths) - set(cand_paths)):
        out.append(_make(PATH_REMOVED, path, "", "path", f"path {path} removed"))
    for path in sorted(set(cand_paths) - set(base_paths)):
        out.append(_make(PATH_ADDED, path, "", "path", f"path {path} added"))

    for path in sorted(set(base_paths) & set(cand_paths)):
        base_ops = _operations(_as_mapping(base_paths[path], f"path {path}"), path)
        cand_ops = _operations(_as_mapping(cand_paths[path], f"path {path}"), path)
        for method in sorted(set(base_ops) - set(cand_ops)):
            out.append(
                _make(OPERATION_REMOVED, path, method, "operation",
                      f"operation {method.upper()} {path} removed")
            )
        for method in sorted(set(cand_ops) - set(base_ops)):
            out.append(
                _make(OPERATION_ADDED, path, method, "operation",
                      f"operation {method.upper()} {path} added")
            )
        for method in sorted(set(base_ops) & set(cand_ops)):
            _compare_operation(base_ops[method], cand_ops[method], path, method, out)

    changes = tuple(sorted(out, key=Change.sort_key))
    return DiffReport(changes=changes)
