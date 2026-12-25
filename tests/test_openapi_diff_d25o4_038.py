from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d25o4_038 import compare_openapi


def _doc(operation: dict, method: str = "post", **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": {"/users": {method: operation}}, **extra}


def _body(schema: dict, required: bool = True) -> dict:
    content = {"application/json": {"schema": schema}}
    return {"requestBody": {"required": required, "content": content}}


def _response(schema: dict, status: str = "200") -> dict:
    content = {"application/json": {"schema": schema}}
    return {"responses": {status: {"content": content}}}


def _object(*names: str, required: tuple[str, ...] = ()) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(required),
    }


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    return [
        (change.kind, change.location, change.breaking)
        for change in compare_openapi(base, candidate).changes
    ]


REQUEST = "requestBody.application/json"
RESPONSE = "responses.200.application/json"


def test_identical_documents_have_no_changes() -> None:
    document = _doc({**_body(_object("a")), **_response(_object("b"))})
    result = compare_openapi(document, document)
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_and_added_endpoints_are_sorted() -> None:
    base = {"paths": {"/b": {"post": {}, "get": {}}, "/a": {"get": {}}}}
    candidate = {"paths": {"/b": {"post": {}}, "/c": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method, c.kind, c.breaking) for c in result.changes] == [
        ("/a", "get", "endpoint_removed", True),
        ("/b", "get", "endpoint_removed", True),
        ("/c", "get", "endpoint_added", False),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "GET /a: endpoint removed"


def test_newly_required_parameters_are_breaking() -> None:
    base = _doc({"parameters": [{"name": "limit", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "limit", "in": "query", "required": True},
                {"name": "X-Tenant", "in": "header", "required": True},
                {"name": "page", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameter_required", "parameters.header.X-Tenant", True),
        ("parameter_required", "parameters.query.limit", True),
        ("parameter_added", "parameters.query.page", False),
    ]


def test_additive_optional_fields_are_non_breaking() -> None:
    base = _doc({**_body(_object("a")), **_response(_object("id"))})
    candidate = _doc({**_body(_object("a", "b")), **_response(_object("id", "x"))})
    assert _summary(base, candidate) == [
        ("request_property_added", f"{REQUEST}.properties.b", False),
        ("response_property_added", f"{RESPONSE}.properties.x", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking() -> None:
    base = _doc(_body(_object("a")))
    candidate = _doc(_body(_object("a", "b", required=("a", "b"))))
    assert _summary(base, candidate) == [
        ("request_property_required", f"{REQUEST}.properties.a", True),
        ("request_property_required", f"{REQUEST}.properties.b", True),
    ]


def test_new_request_body_depends_on_whether_it_is_required() -> None:
    schema = _object("a", required=("a",))
    assert _summary(_doc({}), _doc(_body(schema, required=False))) == [
        ("request_body_added", "requestBody", False)
    ]
    assert _summary(_doc({}), _doc(_body(schema))) == [
        ("request_body_required", "requestBody", True),
        ("request_property_required", f"{REQUEST}.properties.a", True),
    ]


def test_removed_response_property_and_status_are_breaking() -> None:
    base = _doc(
        {"responses": {**_response(_object("id", "name"))["responses"], "404": {}}}
    )
    candidate = _doc(_response(_object("id")))
    assert _summary(base, candidate) == [
        ("response_property_removed", f"{RESPONSE}.properties.name", True),
        ("response_status_removed", "responses.404", True),
    ]


def test_added_response_status_is_non_breaking() -> None:
    assert _summary(_doc({"responses": {}}), _doc({"responses": {201: {}}})) == [
        ("response_status_added", "responses.201", False)
    ]


def test_removed_response_media_type_reports_its_properties() -> None:
    base = _doc(_response(_object("id")))
    candidate = _doc({"responses": {"200": {}}})
    assert _summary(base, candidate) == [
        ("response_media_type_removed", RESPONSE, True),
        ("response_property_removed", f"{RESPONSE}.properties.id", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "kind", "breaking"),
    [
        ({"enum": ["a", "b"]}, {"enum": ["a"]}, "enum_narrowed", True),
        ({}, {"enum": ["a"]}, "enum_narrowed", True),
        ({"enum": ["a"]}, {"enum": ["a", "b"]}, "enum_widened", False),
        ({"enum": ["a"]}, {}, "enum_widened", False),
        ({"enum": [1]}, {"enum": [True]}, "enum_narrowed", True),
    ],
)
def test_enum_changes(old: dict, new: dict, kind: str, breaking: bool) -> None:
    base = _doc({"parameters": [{"name": "s", "in": "query", "schema": old}]})
    candidate = _doc({"parameters": [{"name": "s", "in": "query", "schema": new}]})
    assert _summary(base, candidate) == [(kind, "parameters.query.s", breaking)]


def test_nested_diffs_through_refs_items_and_all_of() -> None:
    def document(user: dict) -> dict:
        schema = {
            "type": "array",
            "items": {"allOf": [{"$ref": "#/components/schemas/User"}]},
        }
        return _doc(_response(schema), components={"schemas": {"User": user}})

    base = document(
        {"properties": {"address": _object("city", "zip")}}
    )
    candidate = document({"properties": {"address": _object("city")}})
    assert _summary(base, candidate) == [
        (
            "response_property_removed",
            f"{RESPONSE}.items.properties.address.properties.zip",
            True,
        )
    ]


def test_recursive_schema_terminates() -> None:
    def document(*names: str) -> dict:
        node = _object(*names)
        node["properties"]["child"] = {"$ref": "#/components/schemas/Node"}
        return _doc(
            _response({"$ref": "#/components/schemas/Node"}),
            components={"schemas": {"Node": node}},
        )

    assert _summary(document("a", "b"), document("a")) == [
        ("response_property_removed", f"{RESPONSE}.properties.b", True)
    ]


def _referencing(siblings: dict, version: str = "3.1.0") -> dict:
    document = _doc(
        _body({"$ref": "#/components/schemas/Alias", **siblings}),
        components={
            "schemas": {
                "Alias": {"$ref": "#/components/schemas/User"},
                "User": _object("email"),
            }
        },
    )
    document["openapi"] = version
    return document


@pytest.mark.parametrize(
    ("siblings", "expected"),
    [
        (
            {"required": ["email"]},
            ("request_property_required", f"{REQUEST}.properties.email", True),
        ),
        (
            {"properties": {"age": {}}},
            ("request_property_added", f"{REQUEST}.properties.age", False),
        ),
        ({"enum": ["a"]}, ("enum_narrowed", REQUEST, True)),
        (
            {"allOf": [{"required": ["id"]}]},
            ("request_property_required", f"{REQUEST}.properties.id", True),
        ),
        ({"items": {"enum": ["a"]}}, ("enum_narrowed", f"{REQUEST}.items", True)),
    ],
)
def test_ref_siblings_apply_in_openapi_3_1(siblings: dict, expected: tuple) -> None:
    assert _summary(_referencing({}), _referencing(siblings)) == [expected]


def test_ref_siblings_are_ignored_in_openapi_3_0() -> None:
    base = _referencing({}, "3.0.3")
    candidate = _referencing({"required": ["email"]}, "3.0.3")
    assert _summary(base, candidate) == []


@pytest.mark.parametrize("version", ["3.0.3", "3.1.0"])
def test_circular_ref_raises_value_error(version: str) -> None:
    document = _doc(
        _body({"$ref": "#/components/schemas/Loop"}),
        components={"schemas": {"Loop": {"$ref": "#/components/schemas/Loop"}}},
    )
    document["openapi"] = version
    with pytest.raises(ValueError, match="circular"):
        compare_openapi(document, document)


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_mapping_document_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        compare_openapi(bad, {})
    with pytest.raises(TypeError):
        compare_openapi({}, bad)


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "a"}]},
        _body({"$ref": "other.yaml#/User"}),
        _body({"$ref": "#/components/schemas/Missing"}),
        _body({"required": True}),
        _body({"enum": "a"}),
    ],
)
def test_malformed_input_raises_value_error(operation: dict) -> None:
    with pytest.raises(ValueError):
        compare_openapi(_doc(operation), _doc(operation))
