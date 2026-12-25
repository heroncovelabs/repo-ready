"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`OpenApiChange` per difference, plus a
``has_breaking_changes`` gate verdict.

Compared surface (subset of OpenAPI 3.x):

* paths and HTTP methods (``endpoint_removed`` / ``endpoint_added``);
* parameters, merged from path-level and operation-level ``parameters``;
* ``requestBody`` required flag and per-media-type schemas;
* response status codes and per-media-type response schemas.

Schema changes are walked recursively through ``properties`` and ``items``.
``$ref`` is not resolved, so only inline schemas are compared.

Breaking kinds:

``endpoint_removed``
    A path or one of its methods disappeared.
``required_parameter_removed``
    A required parameter disappeared.
``required_parameter_added``
    A new required parameter appeared.
``parameter_required``
    An existing parameter became required.
``request_body_required``
    The request body became required.
``request_media_removed``
    A request media type was dropped.
``request_field_required``
    A request schema field became required (newly added or made required).
``response_removed``
    A response status code disappeared.
``response_field_removed``
    A response schema property disappeared.
``enum_narrowed``
    An ``enum`` lost values, or was introduced.

Non-breaking kinds:

``endpoint_added``, ``optional_parameter_added``, ``optional_parameter_removed``,
``request_field_added``, ``request_field_removed``, ``response_added``,
``response_field_added``.

Findings are sorted by (path, method, location, kind, message), so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

BREAKING_KINDS = frozenset(
    {
        "endpoint_removed",
        "required_parameter_removed",
        "required_parameter_added",
        "parameter_required",
        "request_body_required",
        "request_media_removed",
        "request_field_required",
        "response_removed",
        "response_field_removed",
        "enum_narrowed",
    }
)

CHANGE_KINDS = (
    "endpoint_removed",
    "endpoint_added",
    "required_parameter_removed",
    "optional_parameter_removed",
    "required_parameter_added",
    "optional_parameter_added",
    "parameter_required",
    "request_body_required",
    "request_media_removed",
    "request_field_required",
    "request_field_added",
    "request_field_removed",
    "response_removed",
    "response_added",
    "response_field_removed",
    "response_field_added",
    "enum_narrowed",
)


@dataclass(frozen=True)
class OpenApiChange:
    """One difference between the base and the candidate document.

    ``method`` is empty for path-level changes and ``location`` is empty for
    endpoint-level changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str
    location: str
    message: str


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def compare_openapi(base: dict, candidate: dict) -> OpenApiDiffReport:
    """Compare two OpenAPI documents and return the classified changes.

    Raises :class:`TypeError` when either argument is not a dict.
    """
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be OpenAPI documents (dict)")
    out: list[OpenApiChange] = []
    base_paths = _mapping(base.get("paths"))
    cand_paths = _mapping(candidate.get("paths"))
    for path in sorted(set(base_paths) | set(cand_paths)):
        base_item = _mapping(base_paths.get(path))
        cand_item = _mapping(cand_paths.get(path))
        base_ops = _operations(base_item)
        cand_ops = _operations(cand_item)
        for method in sorted(set(base_ops) | set(cand_ops)):
            if method not in cand_ops:
                _add(out, "endpoint_removed", path, method, "", f"{method.upper()} {path} removed")
            elif method not in base_ops:
                _add(out, "endpoint_added", path, method, "", f"{method.upper()} {path} added")
            else:
                _compare_operation(
                    base_ops[method], cand_ops[method], base_item, cand_item, path, method, out
                )
    return OpenApiDiffReport(changes=tuple(sorted(out, key=_sort_key)))


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _operations(item: dict) -> dict[str, dict]:
    return {m: item[m] for m in HTTP_METHODS if isinstance(item.get(m), dict)}


def _sort_key(change: OpenApiChange) -> tuple[str, str, str, str, str]:
    return (change.path, change.method, change.location, change.kind, change.message)


def _add(out: list, kind: str, path: str, method: str, location: str, message: str) -> None:
    out.append(
        OpenApiChange(
            kind=kind,
            breaking=kind in BREAKING_KINDS,
            path=path,
            method=method,
            location=location,
            message=message,
        )
    )


def _parameters(item: dict, op: dict) -> dict[tuple[str, str], dict]:
    params: dict[tuple[str, str], dict] = {}
    for param in _list(item.get("parameters")) + _list(op.get("parameters")):
        if isinstance(param, dict) and "name" in param and "in" in param:
            params[(str(param["in"]), str(param["name"]))] = param
    return params


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _compare_operation(
    base_op: dict,
    cand_op: dict,
    base_item: dict,
    cand_item: dict,
    path: str,
    method: str,
    out: list,
) -> None:
    _compare_parameters(
        _parameters(base_item, base_op), _parameters(cand_item, cand_op), path, method, out
    )
    _compare_request_body(base_op, cand_op, path, method, out)
    _compare_responses(base_op, cand_op, path, method, out)


def _compare_parameters(
    base: dict[tuple[str, str], dict],
    cand: dict[tuple[str, str], dict],
    path: str,
    method: str,
    out: list,
) -> None:
    for key in sorted(set(base) | set(cand)):
        location = f"parameters.{key[0]}.{key[1]}"
        if key not in cand:
            if base[key].get("required"):
                _add(out, "required_parameter_removed", path, method, location,
                     f"required parameter {key[1]} ({key[0]}) removed")
            else:
                _add(out, "optional_parameter_removed", path, method, location,
                     f"optional parameter {key[1]} ({key[0]}) removed")
        elif key not in base:
            if cand[key].get("required"):
                _add(out, "required_parameter_added", path, method, location,
                     f"required parameter {key[1]} ({key[0]}) added")
            else:
                _add(out, "optional_parameter_added", path, method, location,
                     f"optional parameter {key[1]} ({key[0]}) added")
        else:
            if cand[key].get("required") and not base[key].get("required"):
                _add(out, "parameter_required", path, method, location,
                     f"parameter {key[1]} ({key[0]}) became required")
            _compare_enum(
                _mapping(base[key].get("schema")),
                _mapping(cand[key].get("schema")),
                path, method, location, out,
            )


def _compare_request_body(base_op: dict, cand_op: dict, path: str, method: str, out: list) -> None:
    base_body = _mapping(base_op.get("requestBody"))
    cand_body = _mapping(cand_op.get("requestBody"))
    if cand_body.get("required") and not base_body.get("required"):
        _add(out, "request_body_required", path, method, "requestBody",
             "request body became required")
    base_content = _mapping(base_body.get("content"))
    cand_content = _mapping(cand_body.get("content"))
    for media in sorted(base_content):
        location = f"requestBody.{media}"
        if media not in cand_content:
            _add(out, "request_media_removed", path, method, location,
                 f"request media type {media} removed")
        else:
            _compare_schema(
                _mapping(_mapping(base_content[media]).get("schema")),
                _mapping(_mapping(cand_content[media]).get("schema")),
                "request", location, path, method, out,
            )


def _compare_responses(base_op: dict, cand_op: dict, path: str, method: str, out: list) -> None:
    base_resp = {str(k): v for k, v in _mapping(base_op.get("responses")).items()}
    cand_resp = {str(k): v for k, v in _mapping(cand_op.get("responses")).items()}
    for status in sorted(set(base_resp) | set(cand_resp)):
        location = f"responses.{status}"
        if status not in cand_resp:
            _add(out, "response_removed", path, method, location,
                 f"response {status} removed")
        elif status not in base_resp:
            _add(out, "response_added", path, method, location,
                 f"response {status} added")
        else:
            base_content = _mapping(_mapping(base_resp[status]).get("content"))
            cand_content = _mapping(_mapping(cand_resp[status]).get("content"))
            for media in sorted(set(base_content) & set(cand_content)):
                _compare_schema(
                    _mapping(_mapping(base_content[media]).get("schema")),
                    _mapping(_mapping(cand_content[media]).get("schema")),
                    "response", f"{location}.{media}", path, method, out,
                )


def _compare_schema(
    base: dict, cand: dict, direction: str, location: str, path: str, method: str, out: list
) -> None:
    """Walk two inline schemas; ``direction`` is ``"request"`` or ``"response"``."""
    _compare_enum(base, cand, path, method, location, out)
    base_props = _mapping(base.get("properties"))
    cand_props = _mapping(cand.get("properties"))
    base_req = set(_list(base.get("required")))
    cand_req = set(_list(cand.get("required")))
    for name in sorted(set(base_props) | set(cand_props)):
        field_loc = f"{location}.{name}"
        if name not in cand_props:
            if direction == "response":
                _add(out, "response_field_removed", path, method, field_loc,
                     f"response property {name} removed")
            else:
                _add(out, "request_field_removed", path, method, field_loc,
                     f"request field {name} removed")
        elif name not in base_props:
            if direction == "request" and name in cand_req:
                _add(out, "request_field_required", path, method, field_loc,
                     f"new required request field {name}")
            elif direction == "request":
                _add(out, "request_field_added", path, method, field_loc,
                     f"optional request field {name} added")
            else:
                _add(out, "response_field_added", path, method, field_loc,
                     f"response property {name} added")
        else:
            if direction == "request" and name in cand_req and name not in base_req:
                _add(out, "request_field_required", path, method, field_loc,
                     f"request field {name} became required")
            _compare_schema(
                _mapping(base_props[name]), _mapping(cand_props[name]),
                direction, field_loc, path, method, out,
            )
    if "items" in base and "items" in cand:
        _compare_schema(
            _mapping(base.get("items")), _mapping(cand.get("items")),
            direction, f"{location}.items", path, method, out,
        )


def _enum_values(schema: dict) -> list | None:
    values = schema.get("enum")
    return values if isinstance(values, list) else None


def _compare_enum(
    base: dict, cand: dict, path: str, method: str, location: str, out: list
) -> None:
    base_vals = _enum_values(base)
    cand_vals = _enum_values(cand)
    if cand_vals is None:
        return  # enum dropped or never present: not a narrowing
    if base_vals is None:
        _add(out, "enum_narrowed", path, method, location, "enum introduced")
        return
    removed = [v for v in base_vals if v not in cand_vals]
    if removed:
        _add(out, "enum_narrowed", path, method, location,
             "enum values removed: " + ", ".join(sorted(repr(v) for v in removed)))
