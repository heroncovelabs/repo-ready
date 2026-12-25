from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d25o2_114 import compare_openapi


def _doc(operation: dict, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": {"/users": {"post": operation}}, **extra}


def _body(schema: dict, required: bool = True) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema: dict, code: str = "200") -> dict:
    return {"responses": {code: {"content": {"application/json": {"schema": schema}}}}}


def _summary(base: dict, candidate: dict) -> list[tuple[str, bool, str]]:
    result = compare_openapi(base, candidate)
    return [(c.kind, c.breaking, c.location) for c in result.changes]


REQ = "request.body[application/json]"
RES = "response[200][application/json]"


def test_identical_documents_have_no_changes() -> None:
    document = _doc(_body({"type": "object"}))
    result = compare_openapi(document, document)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_path_and_operation_are_breaking() -> None:
    base = {"paths": {"/a": {"get": {}}, "/b": {"get": {}, "delete": {}}}}
    candidate = {"paths": {"/b": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.kind, c.path, c.method, c.breaking) for c in result.changes] == [
        ("path_removed", "/a", None, True),
        ("operation_removed", "/b", "delete", True),
    ]
    assert result.has_breaking_changes is True


def test_added_path_and_operation_are_non_breaking_and_sorted() -> None:
    base = {"paths": {"/b": {}}}
    candidate = {"paths": {"/b": {"post": {}, "get": {}}, "/a": {}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method) for c in result.changes] == [
        ("/a", None),
        ("/b", "get"),
        ("/b", "post"),
    ]
    assert result.has_breaking_changes is False


def test_newly_required_and_optional_parameters() -> None:
    base = _doc({"parameters": [{"name": "a", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "a", "in": "query", "required": True},
                {"name": "b", "in": "header", "required": True},
                {"name": "c", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameter_required", True, "parameter[header:b]"),
        ("parameter_required", True, "parameter[query:a]"),
        ("optional_parameter_added", False, "parameter[query:c]"),
    ]


def test_parameter_enum_narrowed() -> None:
    def document(values: list) -> dict:
        parameter = {"name": "s", "in": "query", "schema": {"enum": values}}
        return _doc({"parameters": [parameter]})

    assert _summary(document(["a", "b"]), document(["a"])) == [
        ("enum_narrowed", True, "parameter[query:s]")
    ]
    assert _summary(document(["a"]), document(["a", "b"])) == [
        ("enum_widened", False, "parameter[query:s]")
    ]


def test_additive_optional_fields_are_non_breaking() -> None:
    base = _doc(_body({"properties": {"a": {}}}))
    candidate = _doc(
        _body({"properties": {"a": {}, "b": {"required": ["x"], "properties": {"x": {}}}}})
    )
    assert _summary(base, candidate) == [("optional_field_added", False, f"{REQ}.b")]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields() -> None:
    base = _doc(_body({"properties": {"a": {}}}))
    candidate = _doc(_body({"required": ["a", "b"], "properties": {"a": {}, "b": {}}}))
    assert _summary(base, candidate) == [
        ("request_field_required", True, f"{REQ}.a"),
        ("request_field_required", True, f"{REQ}.b"),
    ]


def _shared(schema: dict) -> dict:
    ref = {"$ref": "#/components/schemas/U"}
    return _doc(
        {**_body(ref), **_response(ref)}, components={"schemas": {"U": schema}}
    )


def test_required_read_only_field_only_affects_responses() -> None:
    base = _shared({"properties": {}})
    candidate = _shared(
        {"required": ["id"], "properties": {"id": {"readOnly": True}}}
    )
    assert _summary(base, candidate) == [
        ("response_property_added", False, f"{RES}.id")
    ]


def test_removed_write_only_property_only_affects_requests() -> None:
    base = _shared({"properties": {"password": {"allOf": [{"writeOnly": True}]}}})
    candidate = _shared({"properties": {}})
    assert _summary(base, candidate) == [
        ("request_field_removed", False, f"{REQ}.password")
    ]


def test_dropping_read_only_from_required_field_is_breaking_for_requests() -> None:
    def document(read_only: bool) -> dict:
        field = {"readOnly": read_only}
        return _doc(_body({"required": ["id"], "properties": {"id": field}}))

    assert _summary(document(True), document(False)) == [
        ("request_field_required", True, f"{REQ}.id")
    ]


def test_nested_request_diff_through_ref_items_and_all_of() -> None:
    def document(item: dict) -> dict:
        schema = {"properties": {"list": {"items": {"$ref": "#/components/schemas/I"}}}}
        return _doc(_body(schema), components={"schemas": {"I": {"allOf": [item]}}})

    base = document({"properties": {"kind": {"enum": [1, 2]}}})
    candidate = document({"required": ["id"], "properties": {"kind": {"enum": [1]}}})
    assert _summary(base, candidate) == [
        ("request_field_required", True, f"{REQ}.list[].id"),
        ("enum_narrowed", True, f"{REQ}.list[].kind"),
    ]


def test_nested_response_property_removed_and_added() -> None:
    base = _doc(_response({"properties": {"u": {"properties": {"name": {}}}}}))
    candidate = _doc(_response({"properties": {"u": {"properties": {"nick": {}}}}}))
    assert _summary(base, candidate) == [
        ("response_property_removed", True, f"{RES}.u.name"),
        ("response_property_added", False, f"{RES}.u.nick"),
    ]


def test_response_status_codes() -> None:
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {200: {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response_status_added", False, "response[201]"),
        ("response_status_removed", True, "response[404]"),
    ]


def test_removed_response_content_is_breaking() -> None:
    base = _doc(_response({}))
    candidate = _doc({"responses": {"200": {}}})
    assert _summary(base, candidate) == [("media_type_removed", True, RES)]


def test_request_body_requiredness() -> None:
    empty = _doc({})
    optional = _doc(_body({}, required=False))
    required = _doc(_body({}))
    assert _summary(empty, optional) == [
        ("optional_request_body_added", False, "request.body")
    ]
    assert _summary(empty, required) == [("request_body_required", True, "request.body")]
    assert _summary(optional, required) == [("request_body_required", True, "request.body")]


def test_recursive_schema_terminates() -> None:
    def document(properties: dict) -> dict:
        node = {"properties": {"child": {"$ref": "#/components/schemas/N"}, **properties}}
        return _doc(
            _response({"$ref": "#/components/schemas/N"}),
            components={"schemas": {"N": node}},
        )

    assert _summary(document({"v": {}}), document({})) == [
        ("response_property_removed", True, f"{RES}.v")
    ]


def test_result_is_independent_of_declaration_order() -> None:
    base = _doc(_response({"properties": {"a": {}, "b": {}}}))
    reordered = _doc(_response({"properties": {"b": {}, "a": {}}}))
    empty = _doc(_response({}))
    assert compare_openapi(base, empty) == compare_openapi(reordered, empty)
    assert compare_openapi(base, empty).to_dict()["has_breaking_changes"] is True


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_dict_document_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError):
        compare_openapi(bad, {})
    with pytest.raises(TypeError):
        compare_openapi({}, bad)


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "a"}]},
        _body({"$ref": "other.json#/A"}),
        _body({"$ref": "#/components/schemas/Missing"}),
        _body({"properties": []}),
    ],
)
def test_malformed_input_raises_value_error(operation: dict) -> None:
    document = _doc(operation)
    with pytest.raises(ValueError):
        compare_openapi(document, document)
