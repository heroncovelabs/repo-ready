"""Tests for the OpenAPI 3.x subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_b08 import compare_openapi


def doc(operation=None, path="/users", method="post", **extra):
    paths = {} if operation is None else {path: {method: operation}}
    return {"openapi": "3.0.3", "paths": paths, **extra}


def body(schema, required=True):
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def response(schema, code="200"):
    return {"responses": {code: {"content": {"application/json": {"schema": schema}}}}}


def obj(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required)}


STRING = {"type": "string"}


def summary(base, candidate):
    result = compare_openapi(base, candidate)
    return [(c.kind, c.location, c.breaking) for c in result.changes]


def test_identical_documents_have_no_changes():
    document = doc(body(obj(["a"], a=STRING)))
    result = compare_openapi(document, document)
    assert result.changes == ()
    assert result.has_breaking_changes is False


@pytest.mark.parametrize("candidate", [doc(), doc({}, method="get")])
def test_removed_endpoint_is_breaking(candidate):
    result = compare_openapi(doc({}), candidate)
    assert result.has_breaking_changes is True
    assert ("endpoint_removed", "post") in [(c.kind, c.method) for c in result.changes]


def test_added_endpoint_is_not_breaking():
    result = compare_openapi(doc(), doc({}))
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_parameters_new_required_optional_and_became_required():
    base = doc({"parameters": [{"name": "a", "in": "query"}]})
    candidate = doc(
        {
            "parameters": [
                {"name": "a", "in": "query", "required": True},
                {"name": "b", "in": "header", "required": True},
                {"name": "c", "in": "query"},
            ]
        }
    )
    assert summary(base, candidate) == [
        ("required_parameter_added", "parameter header b", True),
        ("required_parameter_added", "parameter query a", True),
        ("optional_parameter_added", "parameter query c", False),
    ]


def test_parameter_enum_narrowed():
    def with_enum(values):
        return doc(
            {"parameters": [{"name": "s", "in": "query", "schema": {"enum": values}}]}
        )

    assert summary(with_enum(["a", "b"]), with_enum(["a"])) == [
        ("enum_narrowed", "parameter query s", True)
    ]
    assert summary(with_enum(["a"]), with_enum(["a", "b"])) == []


def test_additive_optional_fields_are_not_breaking():
    base = doc({**body(obj(a=STRING)), **response(obj(a=STRING))})
    candidate = doc({**body(obj(a=STRING, b=STRING)), **response(obj(a=STRING, b=STRING))})
    result = compare_openapi(base, candidate)
    assert [c.kind for c in result.changes] == [
        "optional_request_field_added",
        "response_property_added",
    ]
    assert result.has_breaking_changes is False


def test_newly_required_request_fields():
    base = doc(body(obj(a=STRING)))
    candidate = doc(body(obj(["a", "b"], a=STRING, b=STRING)))
    assert summary(base, candidate) == [
        ("request_field_required", "request application/json $.a", True),
        ("request_field_required", "request application/json $.b", True),
    ]


def test_read_only_field_is_not_a_required_request_field():
    candidate = doc(body(obj(["id"], id={"type": "string", "readOnly": True})))
    assert summary(doc(body(obj())), candidate) == [
        ("optional_request_field_added", "request application/json $.id", False)
    ]


def test_dropping_read_only_makes_a_required_field_newly_required():
    base = doc(body(obj(["id"], id={"type": "string", "readOnly": True})))
    candidate = doc(body(obj(["id"], id=STRING)))
    assert summary(base, candidate) == [
        ("request_field_required", "request application/json $.id", True)
    ]
    assert summary(base, base) == []


@pytest.mark.parametrize(
    ("keyword", "suffix"), [("items", "[]"), ("additionalProperties", "{}")]
)
def test_newly_declared_child_schema_is_compared(keyword, suffix):
    base = doc(body({}))
    required = doc(body({keyword: obj(["a"], a={})}))
    assert summary(base, required) == [
        ("request_field_required", f"request application/json ${suffix}.a", True)
    ]
    narrowed = doc(body({keyword: {"enum": ["x"]}}))
    assert summary(base, narrowed) == [
        ("enum_narrowed", f"request application/json ${suffix}", True)
    ]


@pytest.mark.parametrize("keyword", ["items", "additionalProperties"])
def test_replacing_a_false_child_schema_is_not_breaking(keyword):
    base = doc(body({keyword: False}))
    candidate = doc(body({keyword: {**obj(["a"], a={}), "enum": [{}]}}))
    assert summary(base, candidate) == []


@pytest.mark.parametrize("value", [True, False])
def test_boolean_schemas_can_be_compared(value):
    document = doc(
        {
            "parameters": [{"name": "q", "in": "query", "schema": value}],
            **body(obj(["a"], a=value)),
            **response(value),
        },
        openapi="3.1.0",
    )
    assert summary(document, document) == []


def test_new_optional_body_is_not_breaking_but_required_one_is():
    schema = obj(["a"], a=STRING)
    assert compare_openapi(doc({}), doc(body(schema, False))).has_breaking_changes is False
    assert summary(doc({}), doc(body(schema))) == [
        ("request_body_required", "request", True),
        ("request_field_required", "request application/json $.a", True),
    ]


def test_nested_schema_diffs_through_refs_arrays_and_all_of():
    def document(user):
        schema = obj(users={"type": "array", "items": {"$ref": "#/components/schemas/U"}})
        return doc(response(schema), components={"schemas": {"U": user}})

    base = document({"allOf": [obj(id=STRING), obj(role={"enum": ["x", "y"]})]})
    candidate = document(obj(role={"enum": ["x"]}))
    assert summary(base, candidate) == [
        ("response_property_removed", "response 200 application/json $.users[].id", True),
        ("enum_narrowed", "response 200 application/json $.users[].role", True),
    ]


def test_recursive_schema_terminates():
    def document(extra):
        node = obj(next={"$ref": "#/components/schemas/N"}, **extra)
        schema = {"$ref": "#/components/schemas/N"}
        return doc(response(schema), components={"schemas": {"N": node}})

    assert summary(document({"v": STRING}), document({})) == [
        ("response_property_removed", "response 200 application/json $.v", True)
    ]


def test_removed_response_content_removes_properties():
    candidate = doc({"responses": {"200": {}}})
    assert summary(doc(response(obj(a=STRING))), candidate) == [
        ("response_property_removed", "response 200 application/json $.a", True)
    ]


def test_response_status_codes():
    result = compare_openapi(doc(response({}, "200")), doc(response({}, "201")))
    assert [(c.kind, c.breaking) for c in result.changes] == [
        ("response_status_removed", True),
        ("response_status_added", False),
    ]


def test_changes_are_sorted_independently_of_input_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"post": {}, "get": {}}}}
    result = compare_openapi(base, {"paths": {}})
    assert [(c.path, c.method) for c in result.changes] == [
        ("/a", "get"),
        ("/a", "post"),
        ("/b", "get"),
    ]
    assert result.to_dict()["has_breaking_changes"] is True


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_mapping_document_raises_type_error(bad):
    with pytest.raises(TypeError):
        compare_openapi(bad, doc())


@pytest.mark.parametrize(
    "bad",
    [
        {"swagger": "2.0"},
        {"openapi": "2.0"},
        {"paths": []},
        doc({"parameters": [{"name": "a"}]}),
        doc({"parameters": [{"$ref": "#/components/missing"}]}),
        doc({"parameters": [{"$ref": "other.json#/a"}]}),
    ],
)
def test_malformed_document_raises_value_error(bad):
    with pytest.raises(ValueError):
        compare_openapi(bad, bad)
