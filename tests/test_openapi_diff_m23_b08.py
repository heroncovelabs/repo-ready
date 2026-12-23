from copy import deepcopy

from repo_ready.openapi_diff_m23_b08 import compare_openapi

def _spec(paths):
    return {"openapi": "3.1.0", "info": {"title": "Test API", "version": "1"}, "paths": paths}

def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}

def _post(*, request=None, response=None):
    operation = {"responses": {"200": {"description": "OK", **_json(response or {})}}}
    if request is not None:
        operation["requestBody"] = _json(request)
    return operation

def test_removed_path_method_and_response_status_are_breaking():
    base = _spec({
        "/z": {"get": {"responses": {"200": {}}}},
        "/a": {"get": {"responses": {"200": {}, "404": {}}}, "post": _post()},
    })
    candidate = _spec({
        "/a": {"get": {"responses": {"200": {}, "202": {}}}, "put": _post()},
    })

    result = compare_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    assert [
        (c["path"], c["method"], c["location"], c["kind"], c["breaking"])
        for c in result["changes"]
    ] == [
        ("/a", "GET", "/responses/202", "response_status_added", False),
        ("/a", "GET", "/responses/404", "response_status_removed", True),
        ("/a", "POST", "", "endpoint_removed", True),
        ("/a", "PUT", "", "endpoint_added", False),
        ("/z", "GET", "", "endpoint_removed", True),
    ]
    base["paths"] = dict(reversed(list(base["paths"].items())))
    assert compare_openapi(base, candidate) == result

def test_new_required_parameters_and_inherited_overrides():
    limit = {"name": "limit", "in": "query", "schema": {"type": "integer"}}
    base = _spec({
        "/items": {
            "parameters": [limit],
            "get": {"responses": {"200": {}}},
            "post": {"parameters": [limit], "responses": {"200": {}}},
        },
    })
    candidate = deepcopy(base)
    item = candidate["paths"]["/items"]
    item["parameters"] = [{**limit, "required": True}]
    item["get"]["parameters"] = [
        {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}},
        {"name": "filter", "in": "query", "schema": {"type": "string"}},
    ]

    result = compare_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    assert [(c["method"], c["location"], c["kind"], c["breaking"]) for c in result["changes"]] == [
        ("GET", "/parameters/header/tenant", "parameter_required", True),
        ("GET", "/parameters/query/filter", "parameter_added", False),
        ("GET", "/parameters/query/limit", "parameter_required", True),
    ]

def test_additive_optional_request_and_response_fields_pass_gate():
    schema = {"type": "object", "properties": {"id": {"type": "string"}}}
    base = _spec({"/items": {"post": _post(request=schema, response=schema)}})
    expanded = {
        "type": "object",
        "properties": {**schema["properties"], "label": {"type": "string"}},
    }
    candidate = _spec({"/items": {"post": _post(request=expanded, response=expanded)}})

    result = compare_openapi(base, candidate)

    assert result["has_breaking_changes"] is False
    assert [(c["kind"], c["breaking"]) for c in result["changes"]] == [
        ("request_property_added", False),
        ("response_property_added", False),
    ]

def test_nested_array_schema_changes_include_required_enum_and_removed_property():
    def array_schema(properties, required=()):
        return {
            "type": "object",
            "properties": {"items": {
                "type": "array",
                "items": {"type": "object", "properties": properties, "required": list(required)},
            }},
        }

    base_request = array_schema({"mode": {"enum": ["fast", "slow"]}, "id": {"type": "string"}})
    new_request = array_schema({
        "mode": {"enum": ["fast"]}, "id": {"type": "string"}, "name": {"type": "string"},
    }, required=("id", "name"))
    base_response = array_schema({"details/summary": {"type": "string"}})
    new_response = array_schema({})
    base = _spec({"/items": {"post": _post(request=base_request, response=base_response)}})
    candidate = _spec({"/items": {"post": _post(request=new_request, response=new_response)}})

    result = compare_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    body = "/requestBody/content/application~1json/schema/properties/items/items/properties"
    response = "/responses/200/content/application~1json/schema/properties/items/items/properties"
    assert [(c["location"], c["kind"], c["breaking"]) for c in result["changes"]] == [
        (f"{body}/id", "request_property_required", True),
        (f"{body}/mode/enum", "enum_narrowed", True),
        (f"{body}/name", "request_property_required", True),
        (f"{response}/details~1summary", "response_property_removed", True),
    ]

def test_local_recursive_refs_terminate_and_compare_shared_schema_at_each_location():
    ref = {"$ref": "#/components/schemas/Node~1v1"}
    request = {"properties": {"left": ref, "right": ref}}
    base = _spec({"/nodes": {"post": _post(request=request)}})
    base["components"] = {
        "schemas": {"Node/v1": {"properties": {"next": ref, "value": {"enum": [1, True]}}}},
    }
    candidate = deepcopy(base)
    candidate["components"]["schemas"]["Node/v1"]["properties"]["value"]["enum"] = [1.0]

    result = compare_openapi(base, candidate)

    assert result["has_breaking_changes"] is True
    root = "/requestBody/content/application~1json/schema/properties"
    assert [(c["location"], c["kind"]) for c in result["changes"]] == [
        (f"{root}/left/properties/value/enum", "enum_narrowed"),
        (f"{root}/right/properties/value/enum", "enum_narrowed"),
    ]

def test_enum_reordering_and_metadata_changes_are_ignored():
    base = _spec({
        "/items": {"post": _post(request={"enum": [{"a": 1, "b": 2}, "other"]})},
    })
    candidate = deepcopy(base)
    candidate["info"]["title"] = "Renamed"
    operation = candidate["paths"]["/items"]["post"]
    operation["requestBody"] = _json({"enum": ["other", {"b": 2.0, "a": 1}]})

    assert compare_openapi(base, candidate) == {"changes": [], "has_breaking_changes": False}
