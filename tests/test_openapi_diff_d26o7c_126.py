from copy import deepcopy

from repo_ready.openapi_diff_d26o7c_126 import diff_openapi

def spec(paths, **extra):
    return {"openapi": "3.1.0", "paths": paths, **extra}

def content(schema):
    return {"content": {"application/json": {"schema": schema}}}

def response(schema=None):
    result = {"description": "OK"}
    if schema is not None:
        result.update(content(schema))
    return result

def request_spec(schema):
    return spec({
        "/pets": {
            "post": {
                "requestBody": content(schema),
                "responses": {"200": response()},
            },
        },
    })

def test_removed_path_method_and_response_status_are_breaking():
    base = spec({
        "/pets": {
            "get": {"responses": {"404": response(), "200": response()}},
            "delete": {"responses": {"204": response()}},
        },
        "/old": {"get": {"responses": {"200": response()}}},
    })
    candidate = spec({
        "/pets": {
            "get": {"responses": {"201": response(), "200": response()}},
            "head": {"responses": {"200": response()}},
        },
    })

    result = diff_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    assert [
        (change["path"], change["method"], change["kind"], change["breaking"])
        for change in result["changes"]
    ] == [
        ("/old", "get", "endpoint_removed", True),
        ("/pets", "delete", "endpoint_removed", True),
        ("/pets", "get", "response_status_added", False),
        ("/pets", "get", "response_status_removed", True),
        ("/pets", "head", "endpoint_added", False),
    ]

def test_new_required_parameters_and_operation_overrides():
    base = spec({
        "/pets": {
            "parameters": [{"in": "query", "name": "limit"}],
            "get": {"responses": {"200": response()}},
            "post": {
                "parameters": [{"in": "query", "name": "limit", "required": False}],
                "responses": {"200": response()},
            },
        },
    })
    candidate = deepcopy(base)
    path = candidate["paths"]["/pets"]
    path["parameters"][0]["required"] = True
    path["get"]["parameters"] = [
        {"in": "header", "name": "limit", "required": True},
        {"in": "query", "name": "cursor"},
    ]

    result = diff_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    assert [
        (change["method"], change["location"], change["kind"], change["breaking"])
        for change in result["changes"]
    ] == [
        ("get", "/parameters/header/limit", "parameter_added", True),
        ("get", "/parameters/query/cursor", "parameter_added", False),
        ("get", "/parameters/query/limit", "parameter_now_required", True),
    ]

def test_additive_optional_request_and_response_fields_are_non_breaking():
    base = request_spec({"type": "object", "properties": {"name": {"type": "string"}}})
    operation = base["paths"]["/pets"]["post"]
    operation["responses"]["200"] = response({"type": "object", "properties": {}})
    candidate = deepcopy(base)
    new_operation = candidate["paths"]["/pets"]["post"]
    for container in (new_operation["requestBody"], new_operation["responses"]["200"]):
        container["content"]["application/json"]["schema"]["properties"]["note"] = {"type": "string"}

    result = diff_openapi(base, candidate)

    assert result["has_breaking_changes"] is False
    assert [(change["kind"], change["location"]) for change in result["changes"]] == [
        ("property_added", "/requestBody/content/application~1json/schema/properties/note"),
        ("property_added", "/responses/200/content/application~1json/schema/properties/note"),
    ]

def test_nested_request_schema_detects_new_required_fields_and_enum_narrowing():
    old_item = {
        "properties": {"name": {"type": "string"}, "color": {"enum": ["red", "blue"]}},
    }
    new_item = {
        "required": ["name", "tag"],
        "properties": {
            "name": {"type": "string"},
            "color": {"enum": ["blue"]},
            "tag": {"type": "string"},
        },
    }
    base = request_spec({"properties": {"pets": {"type": "array", "items": old_item}}})
    candidate = request_spec({"properties": {"pets": {"type": "array", "items": new_item}}})

    result = diff_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    prefix = "/requestBody/content/application~1json/schema/properties/pets/items/properties"
    assert [(change["kind"], change["location"], change["breaking"]) for change in result["changes"]] == [
        ("enum_narrowed", f"{prefix}/color/enum", True),
        ("property_now_required", f"{prefix}/name", True),
        ("property_now_required", f"{prefix}/tag", True),
    ]

def test_removed_nested_response_property_through_recursive_local_reference():
    ref = {"$ref": "#/components/schemas/Pet~1Node"}
    base = spec(
        {"/pets": {"get": {"responses": {"200": response(ref)}}}},
        components={
            "schemas": {
                "Pet/Node": {
                    "properties": {
                        "child": ref,
                        "pet~name": {"type": "string"},
                    },
                },
            },
        },
    )
    candidate = deepcopy(base)
    del candidate["components"]["schemas"]["Pet/Node"]["properties"]["pet~name"]

    result = diff_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    assert len(result["changes"]) == 1
    change = result["changes"][0]
    assert change["kind"] == "property_removed"
    assert change["location"] == "/responses/200/content/application~1json/schema/properties/pet~0name"

def test_enum_reordering_is_ignored_but_boolean_and_number_are_distinct():
    base = request_spec({"enum": [True, 1, {"x": ["y"]}]})
    reordered = request_spec({"enum": [{"x": ["y"]}, 1.0, True]})
    narrowed = request_spec({"enum": [1, {"x": ["y"]}]})

    assert diff_openapi(base, reordered) == {"changes": [], "has_breaking_changes": False}
    assert [c["kind"] for c in diff_openapi(base, narrowed)["changes"]] == ["enum_narrowed"]
    widened = diff_openapi(narrowed, base)
    assert [c["kind"] for c in widened["changes"]] == ["enum_widened"]
    assert widened["has_breaking_changes"] is False

def test_key_insertion_order_does_not_affect_records_or_mutate_inputs():
    def reverse_keys(value):
        if isinstance(value, dict):
            return {key: reverse_keys(item) for key, item in reversed(tuple(value.items()))}
        if isinstance(value, list):
            return [reverse_keys(item) for item in value]
        return value

    base = spec({"/z": {"get": {"responses": {"200": response()}}}, "/a": {"get": {}}})
    candidate = spec({"/z": {"post": {}}, "/b": {"get": {}, "patch": {}}})
    original_base, original_candidate = deepcopy(base), deepcopy(candidate)

    result = diff_openapi(base, candidate)

    assert result == diff_openapi(reverse_keys(base), reverse_keys(candidate))
    assert base == original_base
    assert candidate == original_candidate
    assert [(change["path"], change["method"]) for change in result["changes"]] == [
        ("/a", "get"), ("/b", "get"), ("/b", "patch"), ("/z", "get"), ("/z", "post"),
    ]
