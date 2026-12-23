"""Subset OpenAPI 3.x compatibility comparator."""
from __future__ import annotations

from typing import Any

def _record(path: str, kind: str, breaking: bool, message: str) -> dict[str, Any]:
    return {"path": path, "kind": kind, "breaking": breaking, "message": message}

def compare_specs(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    changes: list[dict[str, Any]] = []
    base_paths = base.get("paths", {}) or {}
    candidate_paths = candidate.get("paths", {}) or {}
    methods = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}

    for path in sorted(set(base_paths) | set(candidate_paths)):
        base_item = base_paths.get(path, {})
        candidate_item = candidate_paths.get(path, {})
        for method in sorted((set(base_item) | set(candidate_item)) & methods):
            location = f"paths.{path}.{method}"
            if method not in candidate_item:
                changes.append(_record(location, "removed_endpoint", True, "Endpoint removed"))
            elif method not in base_item:
                changes.append(_record(location, "added_endpoint", False, "Endpoint added"))
            else:
                _compare_operation(base_item[method], candidate_item[method], location, changes)

    changes.sort(key=lambda change: (change["path"], change["kind"], change["message"]))
    return {
        "changes": changes,
        "has_breaking_changes": any(change["breaking"] for change in changes),
    }

def diff_openapi(base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    return compare_specs(base, candidate)

def _compare_operation(
    base: dict[str, Any],
    candidate: dict[str, Any],
    location: str,
    output: list[dict[str, Any]],
) -> None:
    base_params = {
        parameter.get("name"): parameter
        for parameter in base.get("parameters", [])
        if isinstance(parameter, dict)
    }
    candidate_params = {
        parameter.get("name"): parameter
        for parameter in candidate.get("parameters", [])
        if isinstance(parameter, dict)
    }

    for name in sorted(set(base_params) | set(candidate_params)):
        parameter_location = f"{location}.parameters.{name}"
        if name not in candidate_params:
            output.append(_record(parameter_location, "removed_parameter", True, "Parameter removed"))
            continue
        if name not in base_params:
            parameter = candidate_params[name]
            output.append(
                _record(
                    parameter_location,
                    "added_parameter",
                    bool(parameter.get("required")),
                    "Parameter added",
                )
            )
            continue
        if not base_params[name].get("required") and candidate_params[name].get("required"):
            output.append(
                _record(
                    parameter_location,
                    "newly_required_parameter",
                    True,
                    "Parameter became required",
                )
            )
        _compare_schema(
            base_params[name].get("schema", {}),
            candidate_params[name].get("schema", {}),
            parameter_location + ".schema",
            output,
            response=False,
        )

    _compare_request_body(base.get("requestBody"), candidate.get("requestBody"), location, output)

    base_responses = base.get("responses", {}) or {}
    candidate_responses = candidate.get("responses", {}) or {}
    for status in sorted(set(base_responses) | set(candidate_responses), key=str):
        response_location = f"{location}.responses.{status}"
        if status not in candidate_responses:
            output.append(_record(response_location, "removed_response", True, "Response status removed"))
            continue
        if status not in base_responses:
            output.append(_record(response_location, "added_response", False, "Response status added"))
            continue
        _compare_schema(
            _media_schema(base_responses[status]),
            _media_schema(candidate_responses[status]),
            response_location + ".schema",
            output,
            response=True,
        )

def _media_schema(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    content = value.get("content", {})
    if not isinstance(content, dict) or not content:
        return {}
    media = next(iter(content.values()))
    return media.get("schema", {}) if isinstance(media, dict) else {}

def _compare_request_body(
    base: Any,
    candidate: Any,
    location: str,
    output: list[dict[str, Any]],
) -> None:
    body_location = location + ".requestBody"
    if base is None and candidate is not None:
        if candidate.get("required"):
            output.append(
                _record(body_location, "newly_required_request_body", True, "Request body required")
            )
        return
    if base is not None and candidate is None:
        output.append(_record(body_location, "removed_request_body", True, "Request body removed"))
        return
    if base is not None and candidate is not None:
        _compare_schema(
            _media_schema(base),
            _media_schema(candidate),
            body_location + ".schema",
            output,
            response=False,
        )

def _compare_schema(
    base: Any,
    candidate: Any,
    location: str,
    output: list[dict[str, Any]],
    response: bool,
) -> None:
    if not isinstance(base, dict) or not isinstance(candidate, dict):
        return

    base_enum = base.get("enum")
    candidate_enum = candidate.get("enum")
    if (
        isinstance(base_enum, list)
        and isinstance(candidate_enum, list)
        and set(candidate_enum) < set(base_enum)
    ):
        output.append(_record(location, "narrowed_enum", True, "Enum values narrowed"))

    base_properties = base.get("properties", {}) or {}
    candidate_properties = candidate.get("properties", {}) or {}
    base_required = set(base.get("required", []) or [])
    candidate_required = set(candidate.get("required", []) or [])

    for name in sorted(set(base_properties) | set(candidate_properties)):
        property_location = f"{location}.properties.{name}"
        if name not in candidate_properties:
            kind = "removed_response_property" if response else "removed_request_property"
            output.append(_record(property_location, kind, True, "Property removed"))
            continue
        if name not in base_properties:
            required = name in candidate_required
            output.append(
                _record(
                    property_location,
                    "newly_required_field" if required else "added_optional_field",
                    required,
                    "Property added",
                )
            )
            continue
        if name in candidate_required - base_required:
            output.append(
                _record(property_location, "newly_required_field", True, "Property became required")
            )
        _compare_schema(
            base_properties[name],
            candidate_properties[name],
            property_location,
            output,
            response,
        )
