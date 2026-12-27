import copy

import pytest

from repo_ready.openapi_diff_d27o9b_089 import OpenApiChange, compare_openapi


def _doc(**paths):
    return {"openapi": "3.0.3", "paths": paths}


def _get(op_extra=None):
    op = {"responses": {"200": {"content": {"application/json": {"schema": {"type": "object"}}}}}}
    if op_extra:
        op.update(op_extra)
    return {"get": op}


def _kinds(report):
    return [c.kind for c in report.changes]


def _base():
    return _doc(
        **{
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                        },
                                        "required": ["id"],
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"title": {"type": "string"}},
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/items": {"get": {"responses": {"200": {"description": "ok"}}}},
        }
    )


def test_identical_documents_have_no_changes():
    report = compare_openapi(_base(), _base())
    assert report.changes == ()
    assert report.has_breaking_changes is False


def test_removed_endpoint_is_breaking():
    cand = _base()
    del cand["paths"]["/items"]
    report = compare_openapi(_base(), cand)
    assert report.has_breaking_changes is True
    assert ("endpoint_removed", "/items", True) in [(c.kind, c.location, c.breaking) for c in report.changes]


def test_removed_operation_is_breaking():
    cand = _base()
    del cand["paths"]["/users"]["post"]
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["operation_removed"]
    assert report.has_breaking_changes is True


def test_removed_response_status_is_breaking():
    cand = _base()
    del cand["paths"]["/users"]["post"]["responses"]["201"]
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["response_removed"]
    assert report.has_breaking_changes is True


def test_added_endpoint_operation_and_response_are_non_breaking():
    cand = _base()
    cand["paths"]["/new"] = _get()
    cand["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "gone"}}}
    cand["paths"]["/items"]["get"]["responses"]["404"] = {"description": "missing"}
    report = compare_openapi(_base(), cand)
    assert set(_kinds(report)) == {"endpoint_added", "operation_added", "response_added"}
    assert report.has_breaking_changes is False


def test_newly_required_parameter_is_breaking():
    cand = _base()
    cand["paths"]["/users"]["get"]["parameters"].append({"name": "token", "in": "header", "required": True})
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["parameter_required_added"]
    assert report.has_breaking_changes is True


def test_optional_parameter_added_is_non_breaking():
    cand = _base()
    cand["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["parameter_added"]
    assert report.has_breaking_changes is False


def test_existing_parameter_made_required_is_breaking_and_relaxed_is_not():
    cand = _base()
    cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
    assert _kinds(compare_openapi(_base(), cand)) == ["parameter_required_added"]

    base = _base()
    base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
    assert _kinds(compare_openapi(base, _base())) == ["parameter_became_optional"]
    assert compare_openapi(base, _base()).has_breaking_changes is False


def test_removed_parameter_is_breaking():
    cand = _base()
    cand["paths"]["/users"]["get"]["parameters"] = []
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["parameter_removed"]
    assert report.has_breaking_changes is True


def test_newly_required_request_field_is_breaking():
    cand = _base()
    schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    schema["required"] = ["title"]
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["request_field_required_added"]
    assert report.has_breaking_changes is True


def test_new_required_body_is_breaking():
    cand = _base()
    cand["paths"]["/users"]["post"]["requestBody"]["required"] = True
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["request_body_required_added"]
    assert report.has_breaking_changes is True


def test_additive_optional_request_field_is_non_breaking():
    cand = _base()
    schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    schema["properties"]["note"] = {"type": "string"}
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["request_field_added"]
    assert report.has_breaking_changes is False


def test_removed_request_field_is_non_breaking():
    cand = _base()
    schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    del schema["properties"]["title"]
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["request_field_removed"]
    assert report.has_breaking_changes is False


def test_removed_response_property_is_breaking():
    cand = _base()
    schema = cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    del schema["properties"]["name"]
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["response_property_removed"]
    assert report.changes[0].location == "GET /users responses/200/application/json/name"
    assert report.has_breaking_changes is True


def test_added_response_property_is_non_breaking():
    cand = _base()
    schema = cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    schema["properties"]["email"] = {"type": "string"}
    report = compare_openapi(_base(), cand)
    assert _kinds(report) == ["response_property_added"]
    assert report.has_breaking_changes is False


def _with_enum(values):
    doc = _base()
    doc["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["name"][
        "enum"
    ] = values
    return doc


def test_narrowed_enum_is_breaking_and_widened_is_not():
    report = compare_openapi(_with_enum(["a", "b"]), _with_enum(["a"]))
    assert _kinds(report) == ["enum_narrowed"]
    assert report.has_breaking_changes is True

    report = compare_openapi(_with_enum(["a"]), _with_enum(["a", "b"]))
    assert _kinds(report) == ["enum_widened"]
    assert report.has_breaking_changes is False


def test_enum_introduced_is_narrowing():
    report = compare_openapi(_base(), _with_enum(["a"]))
    assert _kinds(report) == ["enum_narrowed"]


def test_nested_schema_diff_in_request_items_and_objects():
    def doc(inner_props, inner_required=None):
        inner = {"type": "object", "properties": inner_props}
        if inner_required is not None:
            inner["required"] = inner_required
        return _doc(
            **{
                "/orders": {
                    "post": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "address": inner,
                                            "lines": {"type": "array", "items": {"type": "object", "properties": {"sku": {"type": "string"}}}},
                                        },
                                    }
                                }
                            }
                        },
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            }
        )

    base = doc({"city": {"type": "string"}})
    cand = doc({"city": {"type": "string"}, "zip": {"type": "string"}}, ["zip"])
    report = compare_openapi(base, cand)
    assert _kinds(report) == ["request_field_required_added"]
    assert report.changes[0].location.endswith("/address/zip")

    cand2 = copy.deepcopy(base)
    lines = cand2["paths"]["/orders"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["lines"]
    lines["items"]["properties"]["sku"] = {"type": "integer"}
    report = compare_openapi(base, cand2)
    assert report.has_breaking_changes is False  # type change alone is not classified
    cand3 = copy.deepcopy(base)
    lines = cand3["paths"]["/orders"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["lines"]
    lines["items"]["properties"]["sku"]["enum"] = ["x"]
    report = compare_openapi(base, cand3)
    assert _kinds(report) == ["enum_narrowed"]
    assert report.changes[0].location.endswith("/lines/items/sku")


def test_result_is_sorted_and_deterministic():
    cand = _base()
    del cand["paths"]["/items"]
    cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
    del cand["paths"]["/users"]["post"]["responses"]["201"]
    first = compare_openapi(_base(), cand)
    second = compare_openapi(_base(), cand)
    assert first == second
    keys = [(c.location, c.kind, c.detail) for c in first.changes]
    assert keys == sorted(keys)
    assert all(isinstance(c, OpenApiChange) for c in first.changes)


@pytest.mark.parametrize("base,cand", [(None, {}), ({}, []), ("x", {})])
def test_non_dict_inputs_raise_type_error(base, cand):
    with pytest.raises(TypeError):
        compare_openapi(base, cand)


def test_missing_paths_are_treated_as_empty():
    report = compare_openapi({}, {})
    assert report.changes == ()
    report = compare_openapi({"paths": {"/a": _get()}}, {})
    assert report.has_breaking_changes is True
