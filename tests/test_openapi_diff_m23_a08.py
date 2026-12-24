"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_a08 import compare_openapi

JSON = "application/json"


def _doc(operation: dict, path: str = "/users", method: str = "post", **extra) -> dict:
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}, **extra}


def _request(schema: dict) -> dict:
    return _doc({"requestBody": {"content": {JSON: {"schema": schema}}}})


def _response(schema: dict) -> dict:
    return _doc({"responses": {"200": {"content": {JSON: {"schema": schema}}}}})


def _object(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = compare_openapi(base, candidate)
    return [(c.location, c.kind, c.breaking) for c in result.changes]


STRING = {"type": "string"}


def test_identical_documents_have_no_changes():
    doc = _response(_object({"id": STRING}))
    result = compare_openapi(doc, doc)
    assert result.to_dict() == {"has_breaking_changes": False, "changes": []}


def test_removed_path_and_method_are_breaking_and_additions_are_not():
    base = {"paths": {"/a": {"get": {}, "delete": {}}, "/b": {"get": {}}}}
    candidate = {"paths": {"/a": {"get": {}}, "/c": {"put": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method, c.kind, c.breaking) for c in result.changes] == [
        ("/a", "delete", "endpoint_removed", True),
        ("/b", "get", "endpoint_removed", True),
        ("/c", "put", "endpoint_added", False),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "DELETE /a: endpoint was removed"


def test_newly_required_and_optional_parameters():
    base = _doc({"parameters": [{"name": "q", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "t", "in": "header", "required": True},
                {"name": "z", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameters.header.t", "required_parameter_added", True),
        ("parameters.query.q", "required_parameter_added", True),
        ("parameters.query.z", "optional_parameter_added", False),
    ]


def test_path_level_parameter_and_narrowed_parameter_enum():
    def doc(values):
        parameter = {"name": "s", "in": "query", "schema": {"enum": values}}
        return {"paths": {"/a": {"parameters": [parameter], "get": {}}}}

    result = compare_openapi(doc(["b", "a"]), doc(["a"]))
    assert [c.message for c in result.changes] == [
        'GET /a parameters.query.s: enum values removed: "b"'
    ]
    assert result.has_breaking_changes is True


def test_additive_optional_fields_are_not_breaking():
    base = _request(_object({"a": STRING}))
    candidate = _request(_object({"a": STRING, "b": STRING}))
    result = compare_openapi(base, candidate)
    assert _summary(base, candidate) == [
        (f"requestBody.{JSON}.b", "optional_field_added", False)
    ]
    assert result.has_breaking_changes is False


def test_newly_required_request_fields():
    base = _request(_object({"a": STRING}))
    candidate = _request(_object({"a": STRING, "b": STRING}, ["a", "b"]))
    assert _summary(base, candidate) == [
        (f"requestBody.{JSON}.a", "required_field_added", True),
        (f"requestBody.{JSON}.b", "required_field_added", True),
    ]


def test_read_only_required_field_is_ignored_in_requests():
    base = _request(_object({}))
    candidate = _request(_object({"id": {"type": "string", "readOnly": True}}, ["id"]))
    assert _summary(base, candidate) == []


def test_required_field_losing_read_only_is_newly_required():
    base = _request(_object({"id": {"type": "string", "readOnly": True}}, ["id"]))
    candidate = _request(_object({"id": STRING}, ["id"]))
    assert _summary(base, candidate) == [
        (f"requestBody.{JSON}.id", "required_field_added", True)
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is True


def test_nested_schema_diffs_through_refs_arrays_and_all_of():
    def doc(item):
        schema = _object({"items": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}})
        return {**_response(schema), "components": {"schemas": {"I": item}}}

    base = doc(
        {"allOf": [_object({"id": STRING}), _object({"state": {"enum": ["x", "y"]}})]}
    )
    candidate = doc({"allOf": [_object({"state": {"enum": ["x"]}})]})
    prefix = f"responses.200.{JSON}.items[]"
    assert _summary(base, candidate) == [
        (f"{prefix}.id", "response_property_removed", True),
        (f"{prefix}.state", "enum_narrowed", True),
    ]


def test_recursive_schema_terminates():
    def doc(extra):
        node = _object({"next": {"$ref": "#/components/schemas/N"}, **extra})
        return {
            **_response({"$ref": "#/components/schemas/N"}),
            "components": {"schemas": {"N": node}},
        }

    assert _summary(doc({"v": STRING}), doc({})) == [
        (f"responses.200.{JSON}.v", "response_property_removed", True)
    ]


def test_response_property_addition_and_enum_widening_are_safe():
    base = _response(_object({"a": {"enum": [1]}}))
    candidate = _response(_object({"a": {"enum": [1, 2]}, "b": STRING}))
    assert _summary(base, candidate) == [
        (f"responses.200.{JSON}.a", "enum_widened", False),
        (f"responses.200.{JSON}.b", "response_property_added", False),
    ]


def test_new_enum_and_type_change_are_breaking():
    base = _request(_object({"a": STRING, "b": STRING}))
    candidate = _request(
        _object({"a": {"type": "string", "enum": ["k"]}, "b": {"type": "integer"}})
    )
    assert _summary(base, candidate) == [
        (f"requestBody.{JSON}.a", "enum_narrowed", True),
        (f"requestBody.{JSON}.b", "type_changed", True),
    ]


def test_response_status_codes():
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {"200": {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("responses.201", "response_added", False),
        ("responses.404", "response_removed", True),
    ]


def test_request_body_becoming_required_and_media_type_removed():
    base = _doc({"requestBody": {"content": {JSON: {}, "text/plain": {}}}})
    candidate = _doc({"requestBody": {"required": True, "content": {JSON: {}}}})
    assert _summary(base, candidate) == [
        ("requestBody", "request_body_required", True),
        ("requestBody.text/plain", "media_type_removed", True),
    ]


def test_result_does_not_depend_on_key_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"get": {}}}}
    reordered = {"paths": {"/a": {"get": {}}, "/b": {"get": {}}}}
    empty = {"paths": {}}
    assert compare_openapi(base, empty) == compare_openapi(reordered, empty)
    assert [c.path for c in compare_openapi(base, empty).changes] == ["/a", "/b"]


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_dict_document_raises_type_error(bad):
    with pytest.raises(TypeError):
        compare_openapi(bad, {})


@pytest.mark.parametrize(
    "document",
    [
        {"paths": []},
        {"paths": {"/a": 1}},
        _request({"$ref": "#/components/schemas/Missing"}),
        _request({"$ref": "other.json#/A"}),
        _request({"required": "a"}),
        _doc({"parameters": [{"name": "q"}]}),
    ],
)
def test_malformed_documents_raise_value_error(document):
    with pytest.raises(ValueError):
        compare_openapi(document, document)
