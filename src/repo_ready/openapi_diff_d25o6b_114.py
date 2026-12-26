"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diffOpenApi` walks a base and a candidate
document and returns an :class:`OpenApiDiffReport` whose ``changes`` are
sorted deterministically and whose ``has_breaking_changes`` is the gate verdict.

Supported subset: ``paths``, HTTP methods, path-level and operation-level
``parameters``, ``requestBody`` and ``responses`` ``content`` schemas
(``type``, ``enum``, ``properties``, ``required``, ``items``).  ``$ref`` is not
resolved.

Breaking (``breaking=True``):
``endpoint_removed``, ``parameter_removed``, ``parameter_added_required``,
``parameter_required``, ``request_body_required``, ``media_type_removed``,
``response_removed``, ``required_added`` (request fields),
``property_removed`` (response properties), ``required_removed`` (response
properties), ``type_narrowed``, ``enum_narrowed``.

Non-breaking: ``endpoint_added``, ``parameter_added``, ``parameter_relaxed``,
``media_type_added``, ``response_added``, ``property_added``,
``required_added`` (response properties), ``required_removed`` (request
fields), ``property_removed`` (request fields), ``type_widened``,
``enum_widened``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")


@dataclass(frozen=True)
class OpenApiChange:
    """One detected difference between base and candidate."""

    kind: str
    path: str
    method: str
    location: str
    detail: str
    breaking: bool


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the breaking-change gate verdict."""

    changes: tuple[OpenApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _methods(item: dict) -> set[str]:
    return {method for method in HTTP_METHODS if method in item}


def _params(item: dict, operation: dict) -> dict:
    """Merge path-level and operation-level parameters keyed by (name, in)."""
    merged: dict = {}
    for source in (item.get("parameters"), operation.get("parameters")):
        if not isinstance(source, list):
            continue
        for param in source:
            if isinstance(param, dict):
                merged[(param.get("name"), param.get("in"))] = param
    return merged


def _is_required(param: dict) -> bool:
    return param.get("required") is True or param.get("in") == "path"


def _type_set(schema: dict) -> frozenset | None:
    declared = schema.get("type")
    if declared is None:
        return None
    if isinstance(declared, str):
        return frozenset([declared])
    if isinstance(declared, list):
        return frozenset(str(item) for item in declared)
    return None


def _required_names(schema: dict) -> set:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


def _schema_findings(old: Any, new: Any, direction: str, location: str) -> list:
    """Return (kind, location, detail, breaking) tuples for two schemas.

    ``direction`` is ``"request"`` or ``"response"``; it decides which field
    changes break clients.
    """
    old = _dict(old)
    new = _dict(new)
    out: list = []

    old_types, new_types = _type_set(old), _type_set(new)
    if old_types != new_types:
        if new_types is None:
            out.append(("type_widened", location, "type removed", False))
        elif old_types is None:
            out.append(("type_narrowed", location, "type added", True))
        else:
            narrowed = sorted(old_types - new_types)
            widened = sorted(new_types - old_types)
            if narrowed:
                out.append(("type_narrowed", location, "removed " + ", ".join(narrowed), True))
            if widened:
                out.append(("type_widened", location, "added " + ", ".join(widened), False))

    old_enum, new_enum = old.get("enum"), new.get("enum")
    if isinstance(old_enum, list) or isinstance(new_enum, list):
        if not isinstance(old_enum, list):
            out.append(("enum_narrowed", location, "enum introduced", True))
        elif not isinstance(new_enum, list):
            out.append(("enum_widened", location, "enum removed", False))
        else:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                detail = "removed " + ", ".join(repr(value) for value in removed)
                out.append(("enum_narrowed", location, detail, True))
            if added:
                detail = "added " + ", ".join(repr(value) for value in added)
                out.append(("enum_widened", location, detail, False))

    old_props = _dict(old.get("properties"))
    new_props = _dict(new.get("properties"))
    old_required = _required_names(old)
    new_required = _required_names(new)
    for name in sorted(set(old_props) | set(new_props), key=str):
        prop_location = f"{location}.properties.{name}"
        if name not in new_props:
            out.append(("property_removed", prop_location, f"{name} removed", direction == "response"))
        elif name not in old_props:
            if name in new_required:
                out.append(("required_added", prop_location, f"{name} added as required", direction == "request"))
            else:
                out.append(("property_added", prop_location, f"{name} added", False))
        else:
            if name in new_required and name not in old_required:
                out.append(("required_added", prop_location, f"{name} became required", direction == "request"))
            elif name in old_required and name not in new_required:
                out.append(("required_removed", prop_location, f"{name} no longer required", direction == "response"))
            out.extend(_schema_findings(old_props[name], new_props[name], direction, prop_location))

    if "items" in old and "items" in new:
        out.extend(_schema_findings(old.get("items"), new.get("items"), direction, f"{location}.items"))
    return out


def _param_findings(old_params: dict, new_params: dict) -> list:
    out: list = []
    for key in sorted(set(old_params) | set(new_params), key=lambda k: (str(k[1]), str(k[0]))):
        name, where = key
        location = f"parameters.{where}.{name}"
        if key not in new_params:
            out.append(("parameter_removed", location, f"{name} removed", True))
        elif key not in old_params:
            if _is_required(new_params[key]):
                out.append(("parameter_added_required", location, f"{name} added as required", True))
            else:
                out.append(("parameter_added", location, f"{name} added", False))
        else:
            old_param, new_param = old_params[key], new_params[key]
            if not _is_required(old_param) and _is_required(new_param):
                out.append(("parameter_required", location, f"{name} became required", True))
            elif _is_required(old_param) and not _is_required(new_param):
                out.append(("parameter_relaxed", location, f"{name} no longer required", False))
            out.extend(_schema_findings(
                _dict(old_param.get("schema")),
                _dict(new_param.get("schema")),
                "request",
                f"{location}.schema",
            ))
    return out


def _content_findings(old_owner: dict, new_owner: dict, direction: str, location: str) -> list:
    old_content = _dict(old_owner.get("content"))
    new_content = _dict(new_owner.get("content"))
    out: list = []
    for media in sorted(set(old_content) | set(new_content), key=str):
        media_location = f"{location}.content.{media}"
        if media not in new_content:
            out.append(("media_type_removed", media_location, f"{media} removed", True))
        elif media not in old_content:
            out.append(("media_type_added", media_location, f"{media} added", False))
        else:
            out.extend(_schema_findings(
                _dict(_dict(old_content[media]).get("schema")),
                _dict(_dict(new_content[media]).get("schema")),
                direction,
                f"{media_location}.schema",
            ))
    return out


def _operation_findings(old_item: dict, new_item: dict, old_op: dict, new_op: dict) -> list:
    out = _param_findings(_params(old_item, old_op), _params(new_item, new_op))

    old_body = _dict(old_op.get("requestBody"))
    new_body = _dict(new_op.get("requestBody"))
    if new_body.get("required") is True and old_body.get("required") is not True:
        out.append(("request_body_required", "requestBody", "request body became required", True))
    out.extend(_content_findings(old_body, new_body, "request", "requestBody"))

    old_responses = _dict(old_op.get("responses"))
    new_responses = _dict(new_op.get("responses"))
    for code in sorted(set(old_responses) | set(new_responses), key=str):
        location = f"responses.{code}"
        if code not in new_responses:
            out.append(("response_removed", location, f"status {code} removed", True))
        elif code not in old_responses:
            out.append(("response_added", location, f"status {code} added", False))
        else:
            out.extend(_content_findings(
                _dict(old_responses[code]), _dict(new_responses[code]), "response", location,
            ))
    return out


def diffOpenApi(base: dict, candidate: dict) -> OpenApiDiffReport:
    """Diff two OpenAPI 3.x documents (dicts) and classify every change.

    Raises ``TypeError`` if either argument is not a dict.
    """
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        raise TypeError("base and candidate must be OpenAPI documents (dict)")

    old_paths = _dict(base.get("paths"))
    new_paths = _dict(candidate.get("paths"))
    changes: list[OpenApiChange] = []
    for path in sorted(set(old_paths) | set(new_paths), key=str):
        old_item = _dict(old_paths.get(path))
        new_item = _dict(new_paths.get(path))
        old_methods = _methods(old_item)
        new_methods = _methods(new_item)
        for method in sorted(old_methods - new_methods):
            changes.append(OpenApiChange(
                "endpoint_removed", path, method, "", f"{method.upper()} {path} removed", True,
            ))
        for method in sorted(new_methods - old_methods):
            changes.append(OpenApiChange(
                "endpoint_added", path, method, "", f"{method.upper()} {path} added", False,
            ))
        for method in sorted(old_methods & new_methods):
            findings = _operation_findings(
                old_item, new_item, _dict(old_item[method]), _dict(new_item[method]),
            )
            for kind, location, detail, breaking in findings:
                changes.append(OpenApiChange(kind, path, method, location, detail, breaking))

    ordered = sorted(changes, key=lambda c: (c.path, c.method, c.location, c.kind, c.detail))
    return OpenApiDiffReport(changes=tuple(ordered))
