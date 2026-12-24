"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import copy

import pytest

from repo_ready.openapi_diff_m23_c08 import BREAKING, NON_BREAKING, compare_openapi


def _doc(operation: dict | None = None, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": {"/users": {"post": operation or {}}}, **extra}


def _body(schema: dict, required: bool = False) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema: dict, status: object = "200") -> dict:
    return {"responses": {status: {"content": {"application/json": {"schema": schema}}}}}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, str]]:
    result = compare_openapi(base, candidate)
    return [(c.kind, c.severity, c.location) for c in result.changes]


REQUEST = "requestBody.application/json"
RESPONSE = "responses.200.application/json"


def test_identical_documents_pass_the_gate() -> None:
    doc = _doc(_body({"type": "object"}))
    result = compare_openapi(doc, copy.deepcopy(doc))
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_paths_and_methods_are_breaking_and_sorted() -> None:
    base = {"paths": {"/b": {"delete": {}, "get": {}}, "/a": {"get": {}}}}
    candidate = {"paths": {"/b": {"get": {}}, "/c": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method, c.kind, c.severity) for c in result.changes] == [
        ("/a", "get", "endpoint_removed", BREAKING),
        ("/b", "delete", "endpoint_removed", BREAKING),
        ("/c", "get", "endpoint_added", NON_BREAKING),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "GET /a: endpoint was removed"


def test_added_endpoint_alone_is_not_breaking() -> None:
    result = compare_openapi({}, _doc())
    assert result.has_breaking_changes is False
    assert [c.kind for c in result.changes] == ["endpoint_added"]


def test_parameter_changes() -> None:
    base = _doc({"parameters": [
        {"name": "limit", "in": "query"},
        {"name": "old", "in": "query"},
        {"name": "X-Id", "in": "header"},
    ]})
    candidate = _doc({"parameters": [
        {"name": "limit", "in": "query", "required": True},
        {"name": "x-id", "in": "header"},
        {"$ref": "#/components/parameters/Tenant"},
        {"name": "page", "in": "query"},
    ]}, components={"parameters": {"Tenant": {"name": "t", "in": "query", "required": True}}})
    assert _summary(base, candidate) == [
        ("required_parameter_added", BREAKING, "parameters.query.limit"),
        ("parameter_removed", NON_BREAKING, "parameters.query.old"),
        ("optional_parameter_added", NON_BREAKING, "parameters.query.page"),
        ("required_parameter_added", BREAKING, "parameters.query.t"),
    ]


def test_parameter_enum_narrowed() -> None:
    def doc(values: list) -> dict:
        return _doc({"parameters": [{"name": "s", "in": "query", "schema": {"enum": values}}]})

    result = compare_openapi(doc(["a", "b"]), doc(["a"]))
    assert result.has_breaking_changes is True
    assert result.changes[0].message == (
        'POST /users: enum removed values "b" at parameters.query.s'
    )
    assert compare_openapi(doc(["a"]), doc(["a", "b"])).changes == ()


def test_additive_optional_fields_are_non_breaking() -> None:
    old = {"properties": {"a": {}}}
    new = {"properties": {"a": {}, "b": {"required": ["c"], "properties": {"c": {}}}}}
    base = _doc({**_body(old), **_response(old)})
    candidate = _doc({**_body(new), **_response(new)})
    assert _summary(base, candidate) == [
        ("request_field_added", NON_BREAKING, f"{REQUEST}.b"),
        ("response_property_added", NON_BREAKING, f"{RESPONSE}.b"),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking() -> None:
    base = _doc(_body({"properties": {"a": {}}}))
    candidate = _doc(_body({"required": ["a", "b"], "properties": {"a": {}, "b": {}}}))
    assert _summary(base, candidate) == [
        ("request_field_required", BREAKING, f"{REQUEST}.a"),
        ("request_field_required", BREAKING, f"{REQUEST}.b"),
    ]


def test_nested_schema_diffs_through_refs_arrays_and_all_of() -> None:
    def doc(item: dict) -> dict:
        schema = {"properties": {"list": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}}}
        return _doc(
            {**_body(schema), **_response(schema)},
            components={"schemas": {"I": {"allOf": [item]}}},
        )

    base = doc({"properties": {"id": {}, "kind": {"enum": [1, 2]}}})
    candidate = doc({"required": ["kind"], "properties": {"kind": {"enum": [1.0]}}})
    assert _summary(base, candidate) == [
        ("request_field_removed", NON_BREAKING, f"{REQUEST}.list[].id"),
        ("enum_narrowed", BREAKING, f"{REQUEST}.list[].kind"),
        ("request_field_required", BREAKING, f"{REQUEST}.list[].kind"),
        ("response_property_removed", BREAKING, f"{RESPONSE}.list[].id"),
        ("enum_narrowed", BREAKING, f"{RESPONSE}.list[].kind"),
    ]


def test_recursive_schema_terminates() -> None:
    def doc(extra: dict) -> dict:
        node = {"properties": {"next": {"$ref": "#/components/schemas/N"}, **extra}}
        return _doc(
            _response({"$ref": "#/components/schemas/N"}),
            components={"schemas": {"N": node}},
        )

    assert _summary(doc({"v": {}}), doc({})) == [
        ("response_property_removed", BREAKING, f"{RESPONSE}.v")
    ]


def test_response_status_codes() -> None:
    base = _doc({"responses": {200: {}, "404": {}}})
    candidate = _doc({"responses": {"200": {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response_status_added", NON_BREAKING, "responses.201"),
        ("response_status_removed", BREAKING, "responses.404"),
    ]


@pytest.mark.parametrize("value", ["team", {"get": {}}])
def test_specification_extensions_are_ignored(value: object) -> None:
    plain = _doc({"responses": {"200": {}}})
    extended = _doc({"responses": {"200": {}, "x-internal": value}})
    extended["paths"]["x-owner"] = value
    for base, candidate in ((plain, extended), (extended, plain), (extended, extended)):
        result = compare_openapi(base, candidate)
        assert result.changes == ()
        assert result.has_breaking_changes is False


def test_removed_schema_and_media_type() -> None:
    base = _doc(_response({"properties": {"a": {}}}))
    no_schema = _doc({"responses": {"200": {"content": {"application/json": {}}}}})
    no_content = _doc({"responses": {"200": {}}})
    assert _summary(base, no_schema) == [
        ("response_property_removed", BREAKING, f"{RESPONSE}.a")
    ]
    assert _summary(base, no_content) == [("media_type_removed", BREAKING, RESPONSE)]


@pytest.mark.parametrize(
    ("base", "candidate", "expected"),
    [
        ({}, _body({}, True), ("request_body_required", BREAKING, "requestBody")),
        (_body({}), _body({}, True), ("request_body_required", BREAKING, "requestBody")),
        ({}, _body({}), ("request_body_added", NON_BREAKING, "requestBody")),
        (_body({}), {}, ("request_body_removed", NON_BREAKING, "requestBody")),
    ],
)
def test_request_body_changes(base: dict, candidate: dict, expected: tuple) -> None:
    assert _summary(_doc(base), _doc(candidate)) == [expected]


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
        {"parameters": [{"$ref": "other.yaml#/a"}]},
        {"responses": []},
        _body({"$ref": "#/components/schemas/Missing"}),
        _body({"required": "a"}),
    ],
)
def test_malformed_input_raises_value_error(operation: dict) -> None:
    with pytest.raises(ValueError):
        compare_openapi(_doc(operation), _doc(operation))


def test_circular_parameter_ref_raises_value_error() -> None:
    doc = _doc(
        {"parameters": [{"$ref": "#/components/parameters/A"}]},
        components={"parameters": {"A": {"$ref": "#/components/parameters/A"}}},
    )
    with pytest.raises(ValueError, match="circular"):
        compare_openapi(doc, doc)
