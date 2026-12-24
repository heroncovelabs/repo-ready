"""Tests for the OpenAPI 3.x compatibility comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_d08 import compare_openapi_specs


def _spec(operation, path="/users", method="post", **extra):
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}, **extra}


def _body(schema, required=False):
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema, status="200"):
    return {"responses": {status: {"content": {"application/json": {"schema": schema}}}}}


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required)}


def _summary(base, candidate):
    result = compare_openapi_specs(base, candidate)
    return [(c.location, c.kind, c.breaking) for c in result.changes]


STRING = {"type": "string"}


def test_identical_documents_have_no_changes():
    spec = _spec(_response(_object({"id": STRING})))
    result = compare_openapi_specs(spec, spec)
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_and_added_endpoints_are_sorted():
    base = {"paths": {"/b": {"delete": {}, "get": {}}, "/a": {"get": {}}}}
    candidate = {"paths": {"/b": {"get": {}}, "/c": {"get": {}}}}
    result = compare_openapi_specs(base, candidate)
    assert [(c.path, c.method, c.kind, c.breaking) for c in result.changes] == [
        ("/a", "get", "endpoint_removed", True),
        ("/b", "delete", "endpoint_removed", True),
        ("/c", "get", "endpoint_added", False),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "GET /a: endpoint removed"


def test_parameter_changes():
    def parameter(name, required=False):
        return {"name": name, "in": "query", "required": required}

    base = _spec({"parameters": [parameter("a"), parameter("d", True), parameter("e")]})
    candidate = _spec(
        {"parameters": [parameter("a", True), parameter("b", True), parameter("c"),
                        parameter("d")]}
    )
    assert _summary(base, candidate) == [
        ("parameter.query.a", "parameter_became_required", True),
        ("parameter.query.b", "required_parameter_added", True),
        ("parameter.query.c", "optional_parameter_added", False),
        ("parameter.query.d", "parameter_became_optional", False),
        ("parameter.query.e", "parameter_removed", False),
    ]


def test_path_level_ref_parameter_is_resolved():
    base = {"paths": {"/a": {"get": {}}}}
    candidate = {
        "paths": {"/a": {"parameters": [{"$ref": "#/components/parameters/Id"}], "get": {}}},
        "components": {"parameters": {"Id": {"name": "id", "in": "path"}}},
    }
    assert _summary(base, candidate) == [
        ("parameter.path.id", "required_parameter_added", True)
    ]


def test_additive_optional_fields_are_not_breaking():
    base = _spec({**_body(_object({})), **_response(_object({}))})
    candidate = _spec(
        {**_body(_object({"nick": STRING})), **_response(_object({"age": STRING}))}
    )
    assert _summary(base, candidate) == [
        ("request.application/json.nick", "request_field_added", False),
        ("response.200.application/json.age", "response_field_added", False),
    ]
    assert compare_openapi_specs(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking():
    base = _spec(_body(_object({"a": STRING})))
    candidate = _spec(_body(_object({"a": STRING, "b": STRING}, ["a", "b"])))
    assert _summary(base, candidate) == [
        ("request.application/json.a", "request_field_required", True),
        ("request.application/json.b", "request_field_required", True),
    ]


def test_nested_schema_diffs_through_refs_and_arrays():
    def spec(item):
        return _spec(
            _response({"type": "array", "items": {"$ref": "#/components/schemas/Item"}}),
            components={"schemas": {"Item": item}},
        )

    base = spec(_object({"owner": _object({"id": STRING, "name": STRING})}))
    candidate = spec(_object({"owner": _object({"id": {"type": "integer"}})}))
    assert _summary(base, candidate) == [
        ("response.200.application/json[].owner.id", "type_changed", True),
        ("response.200.application/json[].owner.name", "response_field_removed", True),
    ]


def test_all_of_members_are_compared():
    base = _spec(_response({"allOf": [_object({"a": STRING}), _object({"b": STRING})]}))
    candidate = _spec(_response(_object({"a": STRING})))
    assert ("response.200.application/json.b", "response_field_removed", True) in _summary(
        base, candidate
    )


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (["a", "b"], ["a"], [("enum_narrowed", True)]),
        (["a"], ["a", "b"], [("enum_widened", False)]),
        (None, ["a"], [("enum_narrowed", True)]),
        (["a"], None, [("enum_widened", False)]),
        (["a", "b"], ["b", "a"], []),
    ],
)
def test_enum_changes(old, new, expected):
    def spec(values):
        schema = dict(STRING) if values is None else {**STRING, "enum": values}
        return _spec(_body(schema))

    result = compare_openapi_specs(spec(old), spec(new))
    assert [(c.kind, c.breaking) for c in result.changes] == expected


def test_status_codes_and_media_types():
    base = _spec({"responses": {"200": {"content": {"text/plain": {}}}, "404": {}}})
    candidate = _spec({"responses": {200: {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response.200.text/plain", "response_media_type_removed", True),
        ("response.201", "response_status_added", False),
        ("response.404", "response_status_removed", True),
    ]


@pytest.mark.parametrize(("required", "kind"), [
    (True, "required_request_body_added"),
    (False, "optional_request_body_added"),
])
def test_added_request_body(required, kind):
    candidate = _spec(_body(_object({"a": STRING}, ["a"]), required))
    assert _summary(_spec({}), candidate) == [("request", kind, required)]


def test_read_only_required_field_is_ignored_in_requests():
    base = _spec(_body(_object({})))
    candidate = _spec(_body(_object({"id": {"readOnly": True}}, ["id"])))
    assert _summary(base, candidate) == []


def test_recursive_schema_terminates():
    node = _object({"next": {"$ref": "#/components/schemas/Node"}})
    spec = _spec(
        _response({"$ref": "#/components/schemas/Node"}),
        components={"schemas": {"Node": node}},
    )
    assert _summary(spec, spec) == []


def test_removed_response_items_report_their_properties():
    base = _spec(_response({"type": "array", "items": _object({"id": STRING})}))
    candidate = _spec(_response({"type": "array"}))
    assert _summary(base, candidate) == [
        ("response.200.application/json[].id", "response_field_removed", True)
    ]


def test_added_request_items_constraints_are_breaking():
    base = _spec(_body({"type": "array"}))
    items = _object({"id": {**STRING, "enum": ["a"]}}, ["id"])
    candidate = _spec(_body({"type": "array", "items": items}))
    assert _summary(base, candidate) == [
        ("request.application/json[].id", "request_field_required", True)
    ]
    scalar = _spec(_body({"type": "array", "items": {"enum": ["a"]}}))
    assert _summary(base, scalar) == [("request.application/json[]", "enum_narrowed", True)]


def test_recursive_items_removed_on_one_side_terminates():
    node = {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}
    base = _spec(
        _response({"$ref": "#/components/schemas/Node"}),
        components={"schemas": {"Node": node}},
    )
    assert _summary(base, _spec(_response({"type": "array"}))) == []


def _ref_spec(schema, target, version="3.1.0", build=_body):
    return {
        **_spec(build(schema), components={"schemas": {"X": target}}),
        "openapi": version,
    }


REF = {"$ref": "#/components/schemas/X"}


@pytest.mark.parametrize(
    ("target", "sibling", "expected"),
    [
        (
            _object({"a": STRING}),
            {"required": ["a"]},
            ("request.application/json.a", "request_field_required", True),
        ),
        (STRING, {"enum": ["a"]}, ("request.application/json", "enum_narrowed", True)),
    ],
)
def test_ref_siblings_apply_in_openapi_31(target, sibling, expected):
    base = _ref_spec(REF, target)
    candidate = _ref_spec({**REF, **sibling}, target)
    assert _summary(base, candidate) == [expected]


def test_removed_ref_sibling_property_is_breaking():
    target = _object({})
    base = _ref_spec({**REF, "properties": {"a": STRING}}, target, build=_response)
    candidate = _ref_spec(REF, target, build=_response)
    assert _summary(base, candidate) == [
        ("response.200.application/json.a", "response_field_removed", True)
    ]


def test_ref_siblings_are_ignored_in_openapi_30():
    base = _ref_spec(REF, STRING, "3.0.3")
    candidate = _ref_spec({**REF, "enum": ["a"]}, STRING, "3.0.3")
    assert _summary(base, candidate) == []


def test_header_names_are_case_insensitive():
    def spec(name, required=True):
        return _spec({"parameters": [{"name": name, "in": "header", "required": required}]})

    assert _summary(spec("X-Request-Id"), spec("x-request-id")) == []
    assert _summary(spec("X-Request-Id", False), spec("x-request-id")) == [
        ("parameter.header.x-request-id", "parameter_became_required", True)
    ]


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_mapping_document_raises_type_error(bad):
    with pytest.raises(TypeError, match="candidate must be a mapping"):
        compare_openapi_specs({}, bad)


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ({"parameters": {}}, "must be an array"),
        ({"parameters": [{"name": "a"}]}, "needs string"),
        ({"responses": []}, "must be an object"),
        (_body({"$ref": "other.json#/A"}), "only local"),
        (_body({"$ref": "#/components/schemas/Missing"}), "unresolved"),
        (_body({"$ref": "#/paths/~1users/post/requestBody/content/application~1json/schema"}),
         "circular"),
    ],
)
def test_malformed_documents_raise_value_error(operation, message):
    spec = _spec(operation)
    with pytest.raises(ValueError, match=message):
        compare_openapi_specs(spec, spec)
