import copy

import pytest

from repo_ready.openapi_diff_d27n2_139 import ApiChange, compareOpenApi


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(parameters=None, body=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": {"description": "ok"}}}
    if parameters is not None:
        op["parameters"] = parameters
    if body is not None:
        op["requestBody"] = body
    return op


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _resp(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


def _kinds(report):
    return [(c.kind, c.subject) for c in report.changes]


def _find(report, kind):
    return [c for c in report.changes if c.kind == kind]


def test_identical_documents_have_no_changes():
    doc = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
    report = compareOpenApi(doc, copy.deepcopy(doc))
    assert report.changes == ()
    assert report.has_breaking_changes is False


def test_removed_endpoint_is_breaking():
    base = _doc({"/a": {"get": _op(), "post": _op()}})
    cand = _doc({"/a": {"get": _op()}})
    report = compareOpenApi(base, cand)
    assert report.has_breaking_changes is True
    change = report.changes[0]
    assert change == ApiChange("endpoint_removed", "/a", "post", "", True, "")


def test_removed_path_removes_all_its_methods():
    base = _doc({"/a": {"get": _op(), "put": _op()}})
    report = compareOpenApi(base, _doc())
    assert [(c.method, c.breaking) for c in report.changes] == [("get", True), ("put", True)]


def test_added_endpoint_is_non_breaking():
    report = compareOpenApi(_doc(), _doc({"/b": {"delete": _op()}}))
    assert report.has_breaking_changes is False
    assert _kinds(report) == [("endpoint_added", "")]


def test_newly_required_parameter_is_breaking():
    base = _doc({"/a": {"get": _op(parameters=[])}})
    cand = _doc({"/a": {"get": _op(parameters=[{"name": "page", "in": "query", "required": True}])}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("parameter_required", "query:page")]
    assert report.has_breaking_changes is True


def test_optional_parameter_became_required_is_breaking():
    base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
    cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query", "required": True}])}})
    assert _kinds(compareOpenApi(base, cand)) == [("parameter_required", "query:q")]


def test_new_optional_parameter_is_non_breaking():
    base = _doc({"/a": {"get": _op()}})
    cand = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("parameter_added", "query:q")]
    assert report.has_breaking_changes is False


def test_removed_parameter_is_non_breaking():
    base = _doc({"/a": {"get": _op(parameters=[{"name": "q", "in": "query"}])}})
    report = compareOpenApi(base, _doc({"/a": {"get": _op()}}))
    assert _kinds(report) == [("parameter_removed", "query:q")]
    assert report.has_breaking_changes is False


def test_path_level_parameters_are_inherited_and_path_params_are_required():
    base = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path"}], "get": _op()}})
    cand = _doc({"/a/{id}": {"parameters": [{"name": "id", "in": "path", "required": False}], "get": _op()}})
    assert compareOpenApi(base, cand).changes == ()


def test_parameter_ref_is_resolved():
    components = {"parameters": {"Limit": {"name": "limit", "in": "query", "required": True}}}
    base = _doc({"/a": {"get": _op()}}, components)
    cand = _doc({"/a": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}}, components)
    assert _kinds(compareOpenApi(base, cand)) == [("parameter_required", "query:limit")]


def test_newly_required_request_field_is_breaking():
    base = _doc({"/u": {"post": _op(body=_json_body({"type": "object", "properties": {"name": {"type": "string"}}}))}})
    cand = _doc({"/u": {"post": _op(body=_json_body({
        "type": "object",
        "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
        "required": ["email"],
    }))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("request_field_required", "requestBody.email")]
    assert report.has_breaking_changes is True


def test_additive_optional_request_field_is_non_breaking():
    base = _doc({"/u": {"post": _op(body=_json_body({"type": "object", "properties": {}}))}})
    cand = _doc({"/u": {"post": _op(body=_json_body({
        "type": "object", "properties": {"nick": {"type": "string"}},
    }))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("request_field_added", "requestBody.nick")]
    assert report.has_breaking_changes is False


def test_required_request_field_became_optional_is_non_breaking():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    relaxed = {"type": "object", "properties": {"a": {"type": "string"}}}
    base = _doc({"/u": {"post": _op(body=_json_body(schema))}})
    cand = _doc({"/u": {"post": _op(body=_json_body(relaxed))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("request_field_optional", "requestBody.a")]
    assert report.has_breaking_changes is False


def test_new_required_request_body_is_breaking():
    base = _doc({"/u": {"post": _op()}})
    cand = _doc({"/u": {"post": _op(body=_json_body({"type": "object"}, required=True))}})
    assert _kinds(compareOpenApi(base, cand)) == [("request_body_required", "requestBody")]


def test_optional_request_body_is_non_breaking():
    base = _doc({"/u": {"post": _op()}})
    cand = _doc({"/u": {"post": _op(body=_json_body({"type": "object"}))}})
    assert compareOpenApi(base, cand).changes == ()


def test_removed_response_status_is_breaking_and_added_is_not():
    base = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "404": {"description": "nf"}})}})
    cand = _doc({"/a": {"get": _op(responses={"200": {"description": "ok"}, "500": {"description": "err"}})}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("response_added", "500"), ("response_removed", "404")]
    assert _find(report, "response_removed")[0].breaking is True
    assert _find(report, "response_added")[0].breaking is False


def test_removed_response_property_is_breaking():
    base = _doc({"/a": {"get": _op(responses=_resp({
        "type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
    }))}})
    cand = _doc({"/a": {"get": _op(responses=_resp({
        "type": "object", "properties": {"id": {"type": "integer"}},
    }))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("response_field_removed", "200.name")]
    assert report.has_breaking_changes is True


def test_added_response_property_is_non_breaking():
    base = _doc({"/a": {"get": _op(responses=_resp({"type": "object", "properties": {}}))}})
    cand = _doc({"/a": {"get": _op(responses=_resp({
        "type": "object", "properties": {"extra": {"type": "string"}},
    }))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("response_field_added", "200.extra")]
    assert report.has_breaking_changes is False


def test_guaranteed_response_field_became_optional_is_breaking():
    base = _doc({"/a": {"get": _op(responses=_resp({
        "type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"],
    }))}})
    cand = _doc({"/a": {"get": _op(responses=_resp({
        "type": "object", "properties": {"id": {"type": "integer"}},
    }))}})
    assert _kinds(compareOpenApi(base, cand)) == [("response_field_optional", "200.id")]


def test_narrowed_enum_is_breaking_and_widened_is_not():
    base = _doc({"/a": {"post": _op(body=_json_body({
        "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
    }))}})
    narrowed = _doc({"/a": {"post": _op(body=_json_body({
        "type": "object", "properties": {"color": {"type": "string", "enum": ["red"]}},
    }))}})
    widened = _doc({"/a": {"post": _op(body=_json_body({
        "type": "object", "properties": {"color": {"type": "string", "enum": ["red", "blue", "green"]}},
    }))}})
    narrow_report = compareOpenApi(base, narrowed)
    assert _kinds(narrow_report) == [("enum_narrowed", "requestBody.color")]
    assert narrow_report.has_breaking_changes is True
    wide_report = compareOpenApi(base, widened)
    assert _kinds(wide_report) == [("enum_widened", "requestBody.color")]
    assert wide_report.has_breaking_changes is False


def test_enum_introduced_is_breaking_and_dropped_is_not():
    plain = _doc({"/a": {"get": _op(responses=_resp({"type": "string"}))}})
    enumerated = _doc({"/a": {"get": _op(responses=_resp({"type": "string", "enum": ["x"]}))}})
    assert _kinds(compareOpenApi(plain, enumerated)) == [("enum_narrowed", "200")]
    assert _kinds(compareOpenApi(enumerated, plain)) == [("enum_widened", "200")]


def test_type_change_is_breaking():
    base = _doc({"/a": {"get": _op(responses=_resp({"type": "string"}))}})
    cand = _doc({"/a": {"get": _op(responses=_resp({"type": "integer"}))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("type_changed", "200")]
    assert report.changes[0].detail == "string -> integer"


def test_nested_schema_diff_reports_deep_required_field():
    def schema(required):
        return {
            "type": "object",
            "properties": {
                "user": {
                    "type": "object",
                    "properties": {
                        "address": {
                            "type": "object",
                            "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                            "required": required,
                        },
                    },
                },
            },
        }

    base = _doc({"/a": {"post": _op(body=_json_body(schema([])))}})
    cand = _doc({"/a": {"post": _op(body=_json_body(schema(["zip"])))}})
    report = compareOpenApi(base, cand)
    assert _kinds(report) == [("request_field_required", "requestBody.user.address.zip")]
    assert report.has_breaking_changes is True


def test_nested_array_items_and_additional_properties_are_diffed():
    base = _doc({"/a": {"get": _op(responses=_resp({
        "type": "array",
        "items": {"type": "object", "properties": {"id": {"type": "integer"}, "tag": {"type": "string"}}},
    }))}})
    cand = _doc({"/a": {"get": _op(responses=_resp({
        "type": "array",
        "items": {"type": "object", "properties": {"id": {"type": "integer"}}},
    }))}})
    assert _kinds(compareOpenApi(base, cand)) == [("response_field_removed", "200.[].tag")]

    base_map = _doc({"/m": {"get": _op(responses=_resp({
        "type": "object", "additionalProperties": {"type": "object", "properties": {"a": {"type": "string"}}},
    }))}})
    cand_map = _doc({"/m": {"get": _op(responses=_resp({
        "type": "object", "additionalProperties": {"type": "object", "properties": {}},
    }))}})
    assert _kinds(compareOpenApi(base_map, cand_map)) == [("response_field_removed", "200.*.a")]


def test_schema_ref_is_resolved_and_cycles_terminate():
    components = {"schemas": {"Node": {
        "type": "object",
        "properties": {"next": {"$ref": "#/components/schemas/Node"}, "v": {"type": "string"}},
    }}}
    base = _doc({"/n": {"post": _op(body=_json_body({"$ref": "#/components/schemas/Node"}))}}, components)
    cand_components = copy.deepcopy(components)
    cand_components["schemas"]["Node"]["required"] = ["v"]
    cand = _doc({"/n": {"post": _op(body=_json_body({"$ref": "#/components/schemas/Node"}))}}, cand_components)
    assert _kinds(compareOpenApi(base, cand)) == [("request_field_required", "requestBody.v")]


def test_output_is_sorted_and_independent_of_key_order():
    base = _doc({
        "/b": {"get": _op(), "put": _op()},
        "/a": {"get": _op(), "delete": _op()},
    })
    cand = _doc({})
    report = compareOpenApi(base, cand)
    keys = [(c.path, c.method) for c in report.changes]
    assert keys == sorted(keys)
    reversed_base = _doc({
        "/a": {"delete": _op(), "get": _op()},
        "/b": {"put": _op(), "get": _op()},
    })
    assert compareOpenApi(reversed_base, cand).changes == report.changes


def test_non_mapping_documents_raise_type_error():
    with pytest.raises(TypeError):
        compareOpenApi("not a doc", _doc())
    with pytest.raises(TypeError):
        compareOpenApi(_doc(), None)
    with pytest.raises(TypeError):
        compareOpenApi(_doc({"/a": {}}) | {"paths": []}, _doc())


def test_unresolved_or_remote_ref_raises_value_error():
    base = _doc({"/a": {"get": _op(responses=_resp({"$ref": "#/components/schemas/Missing"}))}})
    with pytest.raises(ValueError):
        compareOpenApi(base, _doc({"/a": {"get": _op(responses=_resp({"type": "object"}))}}))
    remote = _doc({"/a": {"get": _op(responses=_resp({"$ref": "other.yaml#/Thing"}))}})
    with pytest.raises(ValueError):
        compareOpenApi(remote, _doc({"/a": {"get": _op(responses=_resp({"type": "object"}))}}))
