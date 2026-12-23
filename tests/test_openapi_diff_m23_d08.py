"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_d08 import diff_openapi


def _doc(operation: dict, path: str = "/users", method: str = "post", **extra) -> dict:
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}, **extra}


def _body(schema: dict, required: bool = False) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema: dict) -> dict:
    return {"responses": {"200": {"content": {"application/json": {"schema": schema}}}}}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    return [(c.kind, c.location, c.breaking) for c in diff_openapi(base, candidate).changes]


REQUEST = "request.body[application/json]"
RESPONSE = "response.200[application/json]"


def test_identical_documents_have_no_changes():
    document = _doc(_body({"type": "object", "properties": {"a": {"type": "string"}}}))
    result = diff_openapi(document, document)
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_paths_and_methods_are_breaking_and_additions_are_not():
    base = {"paths": {"/b": {"get": {}, "delete": {}}, "/a": {"get": {}}}}
    candidate = {"paths": {"/b": {"get": {}, "post": {}}}}
    result = diff_openapi(base, candidate)
    assert [(c.path, c.method, c.kind, c.breaking) for c in result.changes] == [
        ("/a", "get", "endpoint_removed", True),
        ("/b", "post", "endpoint_added", False),
        ("/b", "delete", "endpoint_removed", True),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "GET /a: endpoint removed"


def test_parameter_changes():
    base = _doc(
        {
            "parameters": [
                {"name": "limit", "in": "query"},
                {"name": "old", "in": "query"},
            ]
        }
    )
    candidate = _doc(
        {
            "parameters": [
                {"name": "limit", "in": "query", "required": True},
                {"name": "page", "in": "query"},
                {"$ref": "#/components/parameters/Tenant"},
            ]
        },
        components={
            "parameters": {"Tenant": {"name": "X-Tenant", "in": "header", "required": True}}
        },
    )
    assert _summary(base, candidate) == [
        ("parameter_became_required", "parameter.header.X-Tenant", True),
        ("parameter_became_required", "parameter.query.limit", True),
        ("parameter_removed", "parameter.query.old", True),
        ("parameter_added", "parameter.query.page", False),
    ]


def test_path_level_parameter_and_narrowed_parameter_enum():
    def document(values):
        parameter = {"name": "sort", "in": "query", "schema": {"enum": values}}
        return {"paths": {"/a": {"parameters": [parameter], "get": {}}}}

    result = diff_openapi(document(["asc", "desc"]), document(["asc"]))
    assert [(c.kind, c.location) for c in result.changes] == [
        ("enum_narrowed", "parameter.query.sort")
    ]
    assert result.changes[0].message == (
        'GET /a parameter.query.sort: enum narrowed: removed "desc"'
    )


def test_additive_optional_fields_are_non_breaking():
    old = {"type": "object", "properties": {"a": {"type": "string"}}}
    new = {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
    base = _doc({**_body(old), **_response(old)})
    candidate = _doc({**_body(new), **_response(new)})
    assert _summary(base, candidate) == [
        ("request_property_added", f"{REQUEST}.b", False),
        ("response_property_added", f"{RESPONSE}.b", False),
    ]
    assert diff_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking():
    old = {"properties": {"a": {}}}
    new = {"properties": {"a": {}, "b": {}}, "required": ["a", "b", "c"]}
    assert _summary(_doc(_body(old)), _doc(_body(new))) == [
        ("request_property_became_required", f"{REQUEST}.a", True),
        ("request_property_became_required", f"{REQUEST}.b", True),
        ("request_property_became_required", f"{REQUEST}.c", True),
    ]


def test_nested_schema_diffs_through_refs_and_arrays():
    def document(item):
        schema = {
            "type": "object",
            "properties": {"items": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}},
        }
        return _doc(_response(schema), components={"schemas": {"I": item}})

    old = {"properties": {"id": {}, "state": {"enum": ["on", "off"]}}}
    new = {"properties": {"state": {"enum": ["on", "idle"]}}}
    assert _summary(document(old), document(new)) == [
        ("response_property_removed", f"{RESPONSE}.items[].id", True),
        ("enum_narrowed", f"{RESPONSE}.items[].state", True),
        ("enum_widened", f"{RESPONSE}.items[].state", False),
    ]


def test_additional_properties_and_type_changes():
    old = {"additionalProperties": {"type": "integer"}}
    new = {"additionalProperties": {"type": "string"}}
    assert _summary(_doc(_response(old)), _doc(_response(new))) == [
        ("type_changed", RESPONSE + "{}", True)
    ]


@pytest.mark.parametrize(
    "open_schema",
    [{}, {"additionalProperties": True}, {"additionalProperties": {"type": "string"}}],
)
def test_closing_and_opening_objects(open_schema):
    closed = {"additionalProperties": False}
    kind = "additional_properties_closed"
    assert _summary(_doc(_body(open_schema)), _doc(_body(closed))) == [(kind, REQUEST, True)]
    assert _summary(_doc(_response(open_schema)), _doc(_response(closed))) == [
        (kind, RESPONSE, False)
    ]
    assert _summary(_doc(_body(closed)), _doc(_body(open_schema))) == [
        ("additional_properties_opened", REQUEST, False)
    ]
    assert _summary(_doc(_body(closed)), _doc(_body(closed))) == []


@pytest.mark.parametrize("new", [{}, {"required": []}])
def test_relaxing_an_undeclared_requirement_is_not_a_removal(new):
    assert _summary(_doc(_body({"required": ["c"]})), _doc(_body(new))) == []


def test_removed_request_property_is_breaking():
    old = {"properties": {"c": {}}, "required": ["c"]}
    assert _summary(_doc(_body(old)), _doc(_body({}))) == [
        ("request_property_removed", f"{REQUEST}.c", True)
    ]


def test_enum_added_and_removed():
    free, limited = {}, {"enum": [1, 2]}
    assert _summary(_doc(_body(free)), _doc(_body(limited))) == [("enum_narrowed", REQUEST, True)]
    assert _summary(_doc(_body(limited)), _doc(_body(free))) == [("enum_widened", REQUEST, False)]


def test_recursive_schema_terminates():
    def document(properties):
        node = {"properties": {"child": {"$ref": "#/components/schemas/Node"}, **properties}}
        return _doc(
            _response({"$ref": "#/components/schemas/Node"}),
            components={"schemas": {"Node": node}},
        )

    assert _summary(document({"name": {}}), document({})) == [
        ("response_property_removed", f"{RESPONSE}.name", True)
    ]


def test_read_only_and_write_only_direction():
    old = {"properties": {}}
    new = {"properties": {"id": {"readOnly": True}}, "required": ["id"]}
    assert _summary(_doc(_body(old)), _doc(_body(new))) == []
    secret = {"properties": {"password": {"writeOnly": True}}}
    assert _summary(_doc(_response(old)), _doc(_response(secret))) == []


def test_response_status_codes():
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {200: {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response_added", "response.201", False),
        ("response_removed", "response.404", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ({}, _body({}), ("request_body_added", "request.body", False)),
        ({}, _body({}, True), ("request_body_became_required", "request.body", True)),
        (_body({}), _body({}, True), ("request_body_became_required", "request.body", True)),
        (_body({}), {}, ("request_body_removed", "request.body", True)),
    ],
)
def test_request_body_changes(old, new, expected):
    assert _summary(_doc(old), _doc(new)) == [expected]


def test_media_type_changes():
    base = _doc({"requestBody": {"content": {"application/json": {}}}})
    candidate = _doc({"requestBody": {"content": {"text/plain": {}}}})
    assert _summary(base, candidate) == [
        ("media_type_removed", REQUEST, True),
        ("media_type_added", "request.body[text/plain]", False),
    ]


def test_output_does_not_depend_on_key_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"get": {}}}}
    reordered = {"paths": {"/a": {"get": {}}, "/b": {"get": {}}}}
    assert diff_openapi(base, {}) == diff_openapi(reordered, {})


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_mapping_document_raises_type_error(bad):
    with pytest.raises(TypeError):
        diff_openapi(bad, {})
    with pytest.raises(TypeError):
        diff_openapi({}, bad)


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "a"}]},
        {"responses": []},
        _body({"required": "a"}),
        _body({"enum": "a"}),
        _body({"type": 1}),
        _body({"$ref": "other.json#/A"}),
        _body({"$ref": "#/components/missing"}),
    ],
)
def test_malformed_input_raises_value_error(operation):
    with pytest.raises(ValueError):
        diff_openapi(_doc(operation), _doc(operation))


def test_circular_ref_raises_value_error():
    document = _doc(
        _body({"$ref": "#/components/A"}), components={"A": {"$ref": "#/components/A"}}
    )
    with pytest.raises(ValueError, match="circular"):
        diff_openapi(document, document)
