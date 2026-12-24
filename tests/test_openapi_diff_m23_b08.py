"""Tests for repo_ready.openapi_diff_m23_b08."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_b08 import compare_openapi


def _doc(operation: dict, path: str = "/users", method: str = "post") -> dict:
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}}


def _request(schema: dict, required: bool = True) -> dict:
    content = {"application/json": {"schema": schema}}
    return _doc({"requestBody": {"required": required, "content": content}})


def _response(schema: dict) -> dict:
    content = {"application/json": {"schema": schema}}
    return _doc({"responses": {"200": {"content": content}}})


def _object(*names: str, required: tuple = ()) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(required),
    }


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = compare_openapi(base, candidate)
    return [(c.kind, c.location, c.breaking) for c in result.changes]


REQUEST = "request.body[application/json]"
RESPONSE = "response[200].body[application/json]"


def test_identical_documents_have_no_changes():
    document = _request(_object("a", required=("a",)))
    result = compare_openapi(document, document)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_path_and_method_are_breaking():
    base = {"paths": {"/b": {"get": {}, "delete": {}}, "/a": {"get": {}}}}
    candidate = {"paths": {"/b": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.kind, c.path, c.method) for c in result.changes] == [
        ("endpoint_removed", "/a", "get"),
        ("endpoint_removed", "/b", "delete"),
    ]
    assert result.has_breaking_changes is True


def test_added_endpoint_is_non_breaking():
    result = compare_openapi({"paths": {}}, _doc({}))
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_changes_are_sorted_by_path_then_method_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"post": {}, "get": {}}}}
    result = compare_openapi(base, {})
    assert [(c.path, c.method) for c in result.changes] == [
        ("/a", "get"),
        ("/a", "post"),
        ("/b", "get"),
    ]


def test_new_and_newly_required_parameters_are_breaking():
    base = _doc({"parameters": [{"name": "limit", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "limit", "in": "query", "required": True},
                {"name": "tenant", "in": "header", "required": True},
                {"name": "page", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("required_parameter_added", "parameter.header.tenant", True),
        ("required_parameter_added", "parameter.query.limit", True),
        ("optional_parameter_added", "parameter.query.page", False),
    ]


def test_path_level_parameter_reference_is_resolved():
    base = {"paths": {"/a": {"get": {}}}}
    candidate = {
        "paths": {"/a": {"parameters": [{"$ref": "#/components/parameters/Q"}], "get": {}}},
        "components": {"parameters": {"Q": {"name": "q", "in": "query", "required": True}}},
    }
    assert _summary(base, candidate) == [
        ("required_parameter_added", "parameter.query.q", True)
    ]


def test_parameter_enum_narrowed():
    def build(values: list) -> dict:
        return _doc({"parameters": [{"name": "s", "in": "query", "schema": {"enum": values}}]})

    assert _summary(build(["a", "b"]), build(["a"])) == [
        ("enum_narrowed", "parameter.query.s", True)
    ]
    assert _summary(build(["a"]), build(["a", "b"])) == [
        ("enum_widened", "parameter.query.s", False)
    ]


def test_additive_optional_request_field_is_non_breaking():
    base = _request(_object("a"))
    candidate = _request(_object("a", "b"))
    assert _summary(base, candidate) == [("request_field_added", f"{REQUEST}.b", False)]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking():
    base = _request(_object("a"))
    candidate = _request(_object("a", "b", required=("a", "b")))
    assert _summary(base, candidate) == [
        ("request_field_required", f"{REQUEST}.a", True),
        ("request_field_required", f"{REQUEST}.b", True),
    ]


def test_request_body_becoming_required_or_added():
    schema = _object("a")
    assert _summary(_request(schema, False), _request(schema, True)) == [
        ("request_body_required", "request.body", True)
    ]
    assert _summary(_doc({}), _request(schema, False)) == [
        ("request_body_added", "request.body", False)
    ]


def test_removed_response_property_is_breaking_and_added_is_not():
    assert _summary(_response(_object("a", "b")), _response(_object("a", "c"))) == [
        ("response_property_removed", f"{RESPONSE}.b", True),
        ("response_property_added", f"{RESPONSE}.c", False),
    ]


def test_response_status_codes():
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {"200": {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response_status_added", "response[201]", False),
        ("response_status_removed", "response[404]", True),
    ]


def test_removed_media_type_is_breaking():
    base = _response(_object("a"))
    candidate = _doc({"responses": {"200": {}}})
    assert _summary(base, candidate) == [("response_media_type_removed", RESPONSE, True)]


def test_nested_schema_diff_through_refs_arrays_and_all_of():
    def build(user: dict) -> dict:
        schema = {
            "type": "object",
            "properties": {
                "users": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
            },
        }
        document = _response(schema)
        document["components"] = {"schemas": {"User": user}}
        return document

    base = build({"properties": {"address": _object("city", "zip")}})
    candidate = build({"allOf": [{"properties": {"address": _object("city")}}]})
    assert _summary(base, candidate) == [
        ("response_property_removed", f"{RESPONSE}.users[].address.zip", True)
    ]


def test_nested_enum_narrowed_and_added():
    base = _request({"properties": {"a": {"enum": [1, 2]}, "b": {"type": "string"}}})
    candidate = _request({"properties": {"a": {"enum": [2]}, "b": {"enum": ["x"]}}})
    assert _summary(base, candidate) == [
        ("enum_narrowed", f"{REQUEST}.a", True),
        ("enum_narrowed", f"{REQUEST}.b", True),
    ]


def test_recursive_schema_terminates():
    def build(*names: str) -> dict:
        document = _response({"$ref": "#/components/schemas/Node"})
        node = _object(*names)
        node["properties"]["next"] = {"$ref": "#/components/schemas/Node"}
        document["components"] = {"schemas": {"Node": node}}
        return document

    assert _summary(build("a", "b"), build("a")) == [
        ("response_property_removed", f"{RESPONSE}.b", True)
    ]


def _with_user(schema: dict, version: str, user: dict) -> dict:
    document = _request(schema)
    document["openapi"] = version
    document["components"] = {"schemas": {"U": user}}
    return document


@pytest.mark.parametrize(
    ("sibling", "expected"),
    [
        ({"required": ["a"]}, ("request_field_required", f"{REQUEST}.a", True)),
        ({"enum": ["x"]}, ("enum_narrowed", REQUEST, True)),
    ],
)
def test_keywords_beside_ref_apply_in_31_but_not_30(sibling, expected):
    ref = {"$ref": "#/components/schemas/U"}

    def build(schema: dict, version: str) -> dict:
        return _with_user(schema, version, _object("a"))

    assert _summary(build(ref, "3.1.0"), build({**ref, **sibling}, "3.1.0")) == [expected]
    assert _summary(build(ref, "3.0.3"), build({**ref, **sibling}, "3.0.3")) == []


def test_read_only_required_property_is_not_required_in_30_requests():
    ref = {"$ref": "#/components/schemas/U"}
    user = _object("a", "id", required=("id",))
    user["properties"]["id"]["readOnly"] = True

    def build(version: str, schema: dict) -> dict:
        return _with_user(ref, version, schema)

    base = build("3.0.3", _object("a"))
    assert _summary(base, build("3.0.3", user)) == [
        ("request_field_added", f"{REQUEST}.id", False)
    ]
    assert _summary(build("3.1.0", _object("a")), build("3.1.0", user)) == [
        ("request_field_required", f"{REQUEST}.id", True)
    ]


def test_dropping_read_only_from_a_required_property_is_breaking():
    base = _request(_object("id", required=("id",)))
    base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
        "schema"
    ]["properties"]["id"]["readOnly"] = True
    candidate = _request(_object("id", required=("id",)))
    assert _summary(base, candidate) == [("request_field_required", f"{REQUEST}.id", True)]


def test_to_dict():
    result = compare_openapi(_doc({}), {})
    assert result.to_dict() == {
        "changes": [
            {
                "kind": "endpoint_removed",
                "path": "/users",
                "method": "post",
                "location": "",
                "breaking": True,
                "message": "POST /users: endpoint removed",
            }
        ],
        "has_breaking_changes": True,
    }


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_dict_document_raises_type_error(bad):
    with pytest.raises(TypeError):
        compare_openapi(bad, {})


@pytest.mark.parametrize(
    "document",
    [
        {"paths": []},
        {"paths": {"/a": {"get": 1}}},
        _doc({"parameters": {}}),
        _doc({"parameters": [{"name": "q"}]}),
        _request({"$ref": "#/components/schemas/Missing"}),
        _request({"$ref": "other.json#/A"}),
    ],
)
def test_malformed_document_raises_value_error(document):
    with pytest.raises(ValueError):
        compare_openapi(document, document)
