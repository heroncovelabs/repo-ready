"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d24e1_056 import diff_openapi


def _doc(operation: dict, path: str = "/users", method: str = "post") -> dict:
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}}


def _body(schema: dict, required: bool = False) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema: dict, code: str = "200") -> dict:
    return {"responses": {code: {"content": {"application/json": {"schema": schema}}}}}


def _object(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = diff_openapi(base, candidate)
    return [(c.location, c.kind, c.breaking) for c in result.changes]


STRING = {"type": "string"}
REQUEST = "request.body[application/json]"
RESPONSE = "response[200][application/json]"


def test_identical_documents_have_no_changes() -> None:
    document = _doc(_response(_object({"id": STRING})))
    result = diff_openapi(document, document)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_path_and_method_are_breaking() -> None:
    base = {"paths": {"/a": {"get": {}, "delete": {}}, "/b": {"get": {}}}}
    candidate = {"paths": {"/a": {"get": {}}}}
    result = diff_openapi(base, candidate)
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "delete", "endpoint_removed"),
        ("/b", "get", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True


def test_added_endpoint_is_non_breaking() -> None:
    result = diff_openapi({"paths": {}}, {"paths": {"/a": {"get": {}}}})
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_newly_required_and_optional_parameters() -> None:
    base = _doc({"parameters": [{"name": "q", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "tenant", "in": "header", "required": True},
                {"name": "page", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameter.header.tenant", "parameter_required", True),
        ("parameter.query.page", "optional_parameter_added", False),
        ("parameter.query.q", "parameter_required", True),
    ]


def test_path_level_parameter_ref_and_narrowed_enum() -> None:
    def document(values: list) -> dict:
        return {
            "paths": {
                "/a": {"parameters": [{"$ref": "#/components/parameters/S"}], "get": {}}
            },
            "components": {
                "parameters": {
                    "S": {"name": "s", "in": "query", "schema": {"enum": values}}
                }
            },
        }

    assert _summary(document(["a", "b"]), document(["a"])) == [
        ("parameter.query.s", "enum_narrowed", True)
    ]
    assert _summary(document(["a"]), document(["a", "b"])) == [
        ("parameter.query.s", "enum_widened", False)
    ]


def test_additive_optional_fields_are_non_breaking() -> None:
    old = _object({"id": STRING})
    new = _object({"id": STRING, "nick": STRING})
    base = _doc({**_body(old), **_response(old)})
    candidate = _doc({**_body(new), **_response(new)})
    result = diff_openapi(base, candidate)
    assert [(c.location, c.kind) for c in result.changes] == [
        (f"{REQUEST}.nick", "optional_property_added"),
        (f"{RESPONSE}.nick", "optional_property_added"),
    ]
    assert result.has_breaking_changes is False


def test_newly_required_request_fields_are_breaking() -> None:
    base = _doc(_body(_object({"a": STRING})))
    candidate = _doc(_body(_object({"a": STRING, "b": STRING}, ["a", "b"])))
    assert _summary(base, candidate) == [
        (f"{REQUEST}.a", "request_property_required", True),
        (f"{REQUEST}.b", "request_property_required", True),
    ]


def test_read_only_required_field_is_not_a_request_field() -> None:
    base = _doc(_body(_object({})))
    candidate = _doc(_body(_object({"id": {"readOnly": True}}, ["id"])))
    assert _summary(base, candidate) == []


def test_nested_schema_diffs_through_refs_and_arrays() -> None:
    def document(item: dict) -> dict:
        schema = _object({"items": {"type": "array", "items": {"$ref": "#/x/Item"}}})
        return {**_doc(_response(schema)), "x": {"Item": item}}

    base = document(_object({"id": STRING, "state": {"enum": ["on", "off"]}}))
    candidate = document(_object({"state": {"enum": ["on"]}}))
    assert _summary(base, candidate) == [
        (f"{RESPONSE}.items[].id", "response_property_removed", True),
        (f"{RESPONSE}.items[].state", "enum_narrowed", True),
    ]


def test_recursive_schema_terminates() -> None:
    def document(extra: dict) -> dict:
        node = _object({"next": {"$ref": "#/x/Node"}, **extra})
        return {**_doc(_response({"$ref": "#/x/Node"})), "x": {"Node": node}}

    assert _summary(document({"v": STRING}), document({})) == [
        (f"{RESPONSE}.v", "response_property_removed", True)
    ]


@pytest.mark.parametrize("schema", [STRING, {}])
def test_removed_response_property_still_listed_as_required(schema: dict) -> None:
    base = _doc(_response(_object({"id": schema}, ["id"])))
    candidate = _doc(_response(_object({}, ["id"])))
    assert _summary(base, candidate) == [
        (f"{RESPONSE}.id", "response_property_removed", True)
    ]


def test_removed_request_property_that_becomes_required() -> None:
    base = _doc(_body(_object({"id": STRING})))
    candidate = _doc(_body(_object({}, ["id"])))
    assert _summary(base, candidate) == [
        (f"{REQUEST}.id", "request_property_removed", False),
        (f"{REQUEST}.id", "request_property_required", True),
    ]


@pytest.mark.parametrize("reverse", [False, True])
def test_recursive_array_on_one_side_terminates(reverse: bool) -> None:
    components = {"Node": {"type": "array", "items": {"$ref": "#/x/Node"}}}
    plain = {**_doc(_response({})), "x": components}
    recursive = {**_doc(_response({"$ref": "#/x/Node"})), "x": components}
    base, candidate = (recursive, plain) if reverse else (plain, recursive)
    kind = "type_widened" if reverse else "type_narrowed"
    assert _summary(base, candidate) == [(RESPONSE, kind, not reverse)]


def test_type_change_is_breaking() -> None:
    base = _doc(_response({"type": "string"}))
    candidate = _doc(_response({"type": "integer"}))
    assert _summary(base, candidate) == [(RESPONSE, "type_narrowed", True)]


def test_response_status_codes() -> None:
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {200: {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response[201]", "response_status_added", False),
        ("response[404]", "response_status_removed", True),
    ]


@pytest.mark.parametrize(
    ("before", "after", "kind", "breaking"),
    [
        ({}, _body({}, True), "request_body_required", True),
        ({}, _body({}), "optional_request_body_added", False),
        (_body({}), _body({}, True), "request_body_required", True),
        (_body({}), {}, "request_body_removed", False),
    ],
)
def test_request_body_changes(
    before: dict, after: dict, kind: str, breaking: bool
) -> None:
    assert _summary(_doc(before), _doc(after)) == [("request.body", kind, breaking)]


def test_result_does_not_depend_on_key_order() -> None:
    base = {"paths": {"/b": {"get": {}}, "/a": {"post": {}, "get": {}}}}
    reordered = {"paths": {"/a": {"get": {}, "post": {}}, "/b": {"get": {}}}}
    first = diff_openapi(base, {})
    assert first == diff_openapi(reordered, {})
    assert [(c.path, c.method) for c in first.changes] == [
        ("/a", "get"),
        ("/a", "post"),
        ("/b", "get"),
    ]
    assert first.to_dict()["has_breaking_changes"] is True


def test_non_mapping_document_raises_type_error() -> None:
    with pytest.raises(TypeError):
        diff_openapi([], {})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "document",
    [
        {"paths": []},
        _doc({"parameters": {}}),
        _doc({"parameters": [{"name": "q"}]}),
        _doc(_body({"$ref": "other.json#/A"})),
        _doc(_body({"$ref": "#/missing"})),
        _doc(_body({"required": True})),
        _doc(_body({"enum": "a"})),
    ],
)
def test_malformed_documents_raise_value_error(document: dict) -> None:
    with pytest.raises(ValueError):
        diff_openapi(document, document)
