"""Unit tests for repo_ready.openapi_diff_d25o6b_126."""

import copy

import pytest

from repo_ready.openapi_diff_d25o6b_126 import (
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def _json_body(schema: dict, required: bool = False) -> dict:
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _response(schema: dict) -> dict:
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _kinds(report: OpenApiDiffReport) -> list:
    return [(c.kind, c.breaking) for c in report.changes]


def _find(report: OpenApiDiffReport, kind: str) -> list:
    return [c for c in report.changes if c.kind == kind]


BASE_USER = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name"],
}


def _base() -> dict:
    return _spec(
        {
            "/users": {
                "get": {
                    "parameters": [{"in": "query", "name": "limit", "schema": {"type": "integer"}}],
                    "responses": {"200": _response(BASE_USER)},
                },
                "post": {
                    "requestBody": _json_body(BASE_USER),
                    "responses": {"201": _response(BASE_USER)},
                },
            },
            "/users/{id}": {
                "delete": {
                    "parameters": [{"in": "path", "name": "id", "required": True, "schema": {"type": "string"}}],
                    "responses": {"204": {"description": "gone"}},
                },
            },
        }
    )


def test_identical_specs_have_no_changes():
    report = compare_openapi(_base(), _base())
    assert report.changes == ()
    assert report.has_breaking_changes is False
    assert report.breaking_changes == ()


def test_removed_path_is_breaking():
    candidate = _base()
    del candidate["paths"]["/users/{id}"]
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("path_removed", True)]
    assert report.has_breaking_changes is True
    assert report.changes[0].path == "/users/{id}"
    assert report.changes[0].method == ""


def test_removed_method_is_breaking_and_added_path_is_not():
    candidate = _base()
    del candidate["paths"]["/users"]["post"]
    candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
    report = compare_openapi(_base(), candidate)
    assert ("operation_removed", True) in _kinds(report)
    assert ("path_added", False) in _kinds(report)
    removed = _find(report, "operation_removed")[0]
    assert (removed.path, removed.method) == ("/users", "post")
    assert report.has_breaking_changes is True


def test_added_method_is_non_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("operation_added", False)]
    assert report.has_breaking_changes is False


def test_removed_parameter_is_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["get"]["parameters"] = []
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("parameter_removed", True)]


def test_new_required_parameter_is_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["get"]["parameters"].append(
        {"in": "header", "name": "X-Key", "required": True, "schema": {"type": "string"}}
    )
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("parameter_required_added", True)]
    assert report.changes[0].location == "parameter:header:X-Key"


def test_existing_parameter_becoming_required_is_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("parameter_required_added", True)]


def test_parameter_no_longer_required_is_non_breaking():
    base = _base()
    base["paths"]["/users/{id}"]["delete"]["parameters"][0]["required"] = True
    candidate = copy.deepcopy(base)
    candidate["paths"]["/users/{id}"]["delete"]["parameters"][0]["required"] = False
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("parameter_required_removed", False)]


def test_new_optional_parameter_is_non_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["get"]["parameters"].append(
        {"in": "query", "name": "offset", "schema": {"type": "integer"}}
    )
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("parameter_added", False)]


def test_path_level_parameters_are_merged():
    base = _spec({"/a": {"parameters": [{"in": "query", "name": "q"}], "get": {"responses": {}}}})
    candidate = copy.deepcopy(base)
    candidate["paths"]["/a"]["parameters"] = []
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("parameter_removed", True)]


def test_newly_required_request_field_is_breaking():
    candidate = _base()
    candidate["paths"]["/users"]["post"]["requestBody"] = _json_body(
        {**BASE_USER, "required": ["name", "age"]}, required=True
    )
    report = compare_openapi(_base(), candidate)
    kinds = _kinds(report)
    assert ("request_body_required_added", True) in kinds
    required = _find(report, "required_added")
    assert len(required) == 1 and required[0].breaking is True
    assert required[0].location.endswith("properties.age")


def test_additive_optional_request_field_is_non_breaking():
    candidate = _base()
    schema = copy.deepcopy(BASE_USER)
    schema["properties"]["nickname"] = {"type": "string"}
    candidate["paths"]["/users"]["post"]["requestBody"] = _json_body(schema)
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("property_added", False)]
    assert report.has_breaking_changes is False


def test_removed_request_field_is_non_breaking():
    candidate = _base()
    schema = copy.deepcopy(BASE_USER)
    del schema["properties"]["age"]
    candidate["paths"]["/users"]["post"]["requestBody"] = _json_body(schema)
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("property_removed", False)]


def test_request_body_becoming_required_is_breaking():
    base = _base()
    base["paths"]["/users"]["post"]["requestBody"]["required"] = False
    candidate = copy.deepcopy(base)
    candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("request_body_required_added", True)]


def test_removed_response_property_is_breaking():
    candidate = _base()
    schema = copy.deepcopy(BASE_USER)
    del schema["properties"]["age"]
    candidate["paths"]["/users"]["get"]["responses"]["200"] = _response(schema)
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("property_removed", True)]
    assert report.changes[0].location == "response:200[application/json].schema.properties.age"


def test_added_response_property_is_non_breaking():
    candidate = _base()
    schema = copy.deepcopy(BASE_USER)
    schema["properties"]["email"] = {"type": "string"}
    candidate["paths"]["/users"]["get"]["responses"]["200"] = _response(schema)
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("property_added", False)]


def test_response_required_property_dropped_is_breaking():
    candidate = _base()
    schema = copy.deepcopy(BASE_USER)
    schema["required"] = []
    candidate["paths"]["/users"]["get"]["responses"]["200"] = _response(schema)
    report = compare_openapi(_base(), candidate)
    assert _kinds(report) == [("required_removed", True)]


def test_removed_response_status_is_breaking_and_added_status_is_not():
    candidate = _base()
    del candidate["paths"]["/users"]["post"]["responses"]["201"]
    candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
    report = compare_openapi(_base(), candidate)
    assert ("response_removed", True) in _kinds(report)
    assert ("response_added", False) in _kinds(report)
    assert report.has_breaking_changes is True


def test_enum_narrowed_is_breaking_in_request_and_response():
    base = _spec(
        {
            "/t": {
                "post": {
                    "requestBody": _json_body({"type": "string", "enum": ["a", "b", "c"]}),
                    "responses": {"200": _response({"type": "string", "enum": ["a", "b"]})},
                }
            }
        }
    )
    candidate = copy.deepcopy(base)
    candidate["paths"]["/t"]["post"]["requestBody"] = _json_body({"type": "string", "enum": ["a", "b"]})
    candidate["paths"]["/t"]["post"]["responses"]["200"] = _response({"type": "string", "enum": ["a"]})
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("enum_narrowed", True), ("enum_narrowed", True)]
    assert {c.location.split("[")[0] for c in report.changes} == {"request_body", "response:200"}


def test_enum_widened_is_non_breaking():
    base = _spec({"/t": {"get": {"responses": {"200": _response({"type": "string", "enum": ["a"]})}}}})
    candidate = copy.deepcopy(base)
    candidate["paths"]["/t"]["get"]["responses"]["200"] = _response({"type": "string", "enum": ["a", "b"]})
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("enum_widened", False)]


def test_enum_introduced_and_dropped():
    plain = _spec({"/t": {"get": {"responses": {"200": _response({"type": "string"})}}}})
    enumed = _spec({"/t": {"get": {"responses": {"200": _response({"type": "string", "enum": ["x"]})}}}})
    assert _kinds(compare_openapi(plain, enumed)) == [("enum_narrowed", True)]
    assert _kinds(compare_openapi(enumed, plain)) == [("enum_widened", False)]


def test_type_narrowed_and_widened():
    base = _spec({"/t": {"get": {"responses": {"200": _response({"type": ["string", "null"]})}}}})
    candidate = _spec({"/t": {"get": {"responses": {"200": _response({"type": "string"})}}}})
    assert _kinds(compare_openapi(base, candidate)) == [("type_narrowed", True)]
    assert _kinds(compare_openapi(candidate, base)) == [("type_widened", False)]


def test_media_type_removed_is_breaking_and_added_is_not():
    base = _base()
    candidate = copy.deepcopy(base)
    candidate["paths"]["/users"]["get"]["responses"]["200"]["content"] = {
        "application/xml": {"schema": BASE_USER}
    }
    report = compare_openapi(base, candidate)
    assert _kinds(report) == [("media_type_removed", True), ("media_type_added", False)]


def test_nested_schema_diffs_in_objects_arrays_and_maps():
    base = _spec(
        {
            "/o": {
                "get": {
                    "responses": {
                        "200": _response(
                            {
                                "type": "object",
                                "properties": {
                                    "profile": {
                                        "type": "object",
                                        "properties": {
                                            "tags": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "properties": {"id": {"type": "string"}, "kind": {"type": "string"}},
                                                    "required": ["id"],
                                                },
                                            }
                                        },
                                    },
                                    "meta": {
                                        "type": "object",
                                        "additionalProperties": {
                                            "type": "object",
                                            "properties": {"v": {"type": "integer"}},
                                        },
                                    },
                                },
                            }
                        )
                    }
                }
            }
        }
    )
    candidate = copy.deepcopy(base)
    items = candidate["paths"]["/o"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
        "properties"
    ]["profile"]["properties"]["tags"]["items"]
    del items["properties"]["kind"]
    items["required"] = []
    extra = candidate["paths"]["/o"]["get"]["responses"]["200"]["content"]["application/json"]["schema"][
        "properties"
    ]["meta"]["additionalProperties"]["properties"]
    extra["v"]["type"] = "string"

    report = compare_openapi(base, candidate)
    assert sorted(_kinds(report)) == [
        ("property_removed", True),
        ("required_removed", True),
        ("type_narrowed", True),
    ]
    locations = [c.location for c in report.changes]
    assert any(loc.endswith(".items.properties.kind") for loc in locations)
    assert any(loc.endswith("additionalProperties.properties.v") for loc in locations)


def test_report_is_sorted_and_deterministic():
    base = _base()
    candidate = _spec({"/zzz": {"get": {"responses": {}}}})
    first = compare_openapi(base, candidate)
    second = compare_openapi(copy.deepcopy(base), copy.deepcopy(candidate))
    assert first == second
    assert list(first.changes) == sorted(first.changes)
    assert all(isinstance(c, OpenApiChange) for c in first.changes)


def test_missing_or_null_paths_mean_no_endpoints():
    assert compare_openapi({}, {}).changes == ()
    report = compare_openapi(_base(), {"openapi": "3.0.3", "paths": None})
    assert report.has_breaking_changes is True
    assert len(_find(report, "path_removed")) == 2


def test_non_dict_inputs_raise_type_error():
    with pytest.raises(TypeError):
        compare_openapi(None, _base())
    with pytest.raises(TypeError):
        compare_openapi(_base(), ["not", "a", "dict"])
    with pytest.raises(TypeError):
        compare_openapi({"paths": []}, _base())


def test_report_verdict_false_without_breaking_changes():
    candidate = _base()
    candidate["paths"]["/users"]["get"]["parameters"].append({"in": "query", "name": "x"})
    report = compare_openapi(_base(), candidate)
    assert report.has_breaking_changes is False
    assert report.breaking_changes == ()
