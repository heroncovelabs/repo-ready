"""Tests for the OpenAPI breaking / non-breaking comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d25o5_062 import compare_openapi


def _doc(operation: dict, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": {"/users": {"post": operation}}, **extra}


def _body(schema: dict, required: bool = False) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def _response(schema: dict) -> dict:
    return {"responses": {"200": {"content": {"application/json": {"schema": schema}}}}}


def _object(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = compare_openapi(base, candidate)
    return [(c.location, c.kind, c.breaking) for c in result.changes]


STRING = {"type": "string"}
REQ = "request[application/json]"
RES = "response.200[application/json]"


def test_identical_and_empty_documents() -> None:
    document = _doc(_body(_object({"a": STRING})))
    assert compare_openapi(document, document).to_dict() == {
        "changes": [],
        "has_breaking_changes": False,
    }
    assert compare_openapi({}, {}).changes == ()


def test_removed_path_and_method_are_breaking_and_sorted() -> None:
    base = {"paths": {"/b": {"get": {}}, "/a": {"delete": {}, "get": {}}}}
    candidate = {"paths": {"/a": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "delete", "endpoint_removed"),
        ("/b", "get", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "DELETE /a: endpoint removed"


def test_added_endpoint_is_not_breaking() -> None:
    result = compare_openapi({}, {"paths": {"/a": {"get": {}}}})
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_parameter_changes() -> None:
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
                {"name": "token", "in": "header", "required": True},
                {"name": "page", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameter.header.token", "required_parameter_added", True),
        ("parameter.query.limit", "parameter_became_required", True),
        ("parameter.query.old", "parameter_removed", False),
        ("parameter.query.page", "optional_parameter_added", False),
    ]


def test_path_level_parameter_ref_and_enum_narrowing() -> None:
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

    result = compare_openapi(document(["x", "y"]), document(["x"]))
    assert [(c.location, c.kind) for c in result.changes] == [
        ("parameter.query.s", "enum_narrowed")
    ]
    assert result.changes[0].message == (
        'GET /a parameter.query.s: enum narrowed, removed ["y"]'
    )
    assert result.has_breaking_changes is True


def test_enum_widened_and_introduced() -> None:
    narrow = _doc(_body({"enum": ["a"]}))
    wide = _doc(_body({"enum": ["a", "b"]}))
    free = _doc(_body({}))
    assert _summary(narrow, wide) == [(REQ, "enum_widened", False)]
    assert _summary(narrow, free) == [(REQ, "enum_widened", False)]
    assert _summary(free, narrow) == [(REQ, "enum_narrowed", True)]


def test_newly_required_request_fields() -> None:
    base = _doc(_body(_object({"a": STRING})))
    candidate = _doc(_body(_object({"a": STRING, "b": STRING}, ["a", "b"])))
    assert _summary(base, candidate) == [
        (f"{REQ}.a", "request_field_became_required", True),
        (f"{REQ}.b", "required_request_field_added", True),
    ]


def test_additive_optional_fields_are_not_breaking() -> None:
    base = _doc({**_body(_object({})), **_response(_object({}))})
    added = _object({"n": _object({"x": STRING}, ["x"])})
    candidate = _doc({**_body(added), **_response(added)})
    assert _summary(base, candidate) == [
        (f"{REQ}.n", "optional_request_field_added", False),
        (f"{RES}.n", "response_property_added", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_nested_diffs_through_objects_arrays_maps_and_all_of() -> None:
    def document(item: dict, mapped: dict) -> dict:
        schema = {
            "allOf": [
                _object({"list": {"type": "array", "items": item}}),
                {"type": "object", "additionalProperties": mapped},
            ]
        }
        return _doc(_response(schema))

    base = document(_object({"id": STRING, "gone": STRING}), {"type": "string"})
    candidate = document(_object({"id": {"type": "integer"}}), {"type": "integer"})
    assert _summary(base, candidate) == [
        (f"{RES}.list[].gone", "response_property_removed", True),
        (f"{RES}.list[].id", "type_changed", True),
        (f"{RES}{{}}", "type_changed", True),
    ]


def test_recursive_schema_terminates() -> None:
    def document(properties: dict) -> dict:
        node = _object({**properties, "next": {"$ref": "#/components/schemas/Node"}})
        return _doc(
            _response({"$ref": "#/components/schemas/Node"}),
            components={"schemas": {"Node": node}},
        )

    assert _summary(document({"v": STRING}), document({})) == [
        (f"{RES}.v", "response_property_removed", True)
    ]


def test_response_status_codes() -> None:
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {200: {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response.201", "response_added", False),
        ("response.404", "response_removed", True),
    ]


def test_request_body_presence_and_requiredness() -> None:
    none = _doc({})
    optional = _doc(_body({}))
    required = _doc(_body({}, required=True))
    assert _summary(none, required) == [("request", "required_request_body_added", True)]
    assert _summary(none, optional) == [("request", "optional_request_body_added", False)]
    assert _summary(optional, required) == [
        ("request", "request_body_became_required", True)
    ]
    assert _summary(optional, none) == [("request", "request_body_removed", False)]


def test_media_type_changes() -> None:
    base = _doc({"requestBody": {"content": {"application/json": {}}}})
    candidate = _doc({"requestBody": {"content": {"text/plain": {}}}})
    assert _summary(base, candidate) == [
        (REQ, "media_type_removed", True),
        ("request[text/plain]", "media_type_added", False),
    ]


def test_read_only_fields_are_required_in_responses_only() -> None:
    read_only = {"type": "string", "readOnly": True}

    def document(schema: dict) -> dict:
        return _doc({**_body(schema), **_response(schema)})

    added = document(_object({"id": read_only}, ["id"]))
    assert _summary(document(_object({})), added) == [
        (f"{REQ}.id", "optional_request_field_added", False),
        (f"{RES}.id", "response_property_added", False),
    ]
    assert _summary(document(_object({"id": read_only})), added) == []


def test_dropping_read_only_from_a_required_field_is_breaking() -> None:
    base = _doc(_body(_object({"id": {"readOnly": True}}, ["id"])))
    candidate = _doc(_body(_object({"id": {}}, ["id"])))
    assert _summary(base, candidate) == [
        (f"{REQ}.id", "request_field_became_required", True)
    ]


def test_nested_changes_under_read_only_field_ignore_requests() -> None:
    def document(required: list) -> dict:
        meta = {**_object({"a": STRING}, required), "readOnly": True}
        return _doc(_body(_object({"meta": meta})))

    assert _summary(document([]), document(["a"])) == []


def _ref_document(version: str, siblings: dict) -> dict:
    user = _object({"email": {"enum": ["a", "b"]}})
    return {
        **_doc(_body({"$ref": "#/components/schemas/User", **siblings})),
        "openapi": version,
        "components": {"schemas": {"User": user}},
    }


def test_ref_siblings_apply_in_openapi_31() -> None:
    siblings = {"required": ["email"], "properties": {"email": {"enum": ["a"]}}}
    base = _ref_document("3.1.0", {})
    candidate = _ref_document("3.1.0", siblings)
    assert _summary(base, candidate) == [
        (f"{REQ}.email", "enum_narrowed", True),
        (f"{REQ}.email", "request_field_became_required", True),
    ]


def test_ref_siblings_are_ignored_in_openapi_30() -> None:
    base = _ref_document("3.0.3", {})
    candidate = _ref_document("3.0.3", {"required": ["email"]})
    assert _summary(base, candidate) == []


def test_header_names_ignore_case() -> None:
    def document(name: str, location: str = "header") -> dict:
        return _doc({"parameters": [{"name": name, "in": location, "required": True}]})

    assert _summary(document("X-Token"), document("x-token")) == []
    assert _summary(document("Q", "query"), document("q", "query")) == [
        ("parameter.query.Q", "parameter_removed", False),
        ("parameter.query.q", "required_parameter_added", True),
    ]


@pytest.mark.parametrize("document", [None, [], "{}"])
def test_non_mapping_document_is_rejected(document: object) -> None:
    with pytest.raises(TypeError):
        compare_openapi(document, {})
    with pytest.raises(TypeError):
        compare_openapi({}, document)


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "a"}]},
        {"responses": []},
        _body({"$ref": "other.yaml#/A"}),
        _body({"$ref": "#/components/schemas/Missing"}),
        _body({"properties": []}),
    ],
)
def test_malformed_input_is_rejected(operation: dict) -> None:
    with pytest.raises(ValueError):
        compare_openapi(_doc(operation), _doc(operation))


def test_circular_ref_is_rejected() -> None:
    document = _doc(
        _body({"$ref": "#/components/schemas/A"}),
        components={"schemas": {"A": {"$ref": "#/components/schemas/A"}}},
    )
    with pytest.raises(ValueError, match="circular"):
        compare_openapi(document, document)
