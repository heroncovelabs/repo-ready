"""Tests for repo_ready.openapi_diff_d25o4_014."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d25o4_014 import compare_openapi


def _doc(operation: dict, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": {"/users": {"post": operation}}, **extra}


def _body(schema: dict, required: bool = False) -> dict:
    content = {"application/json": {"schema": schema}}
    return {"requestBody": {"required": required, "content": content}}


def _response(schema: dict, code: str = "200") -> dict:
    return {"responses": {code: {"content": {"application/json": {"schema": schema}}}}}


def _object(required: list | None = None, **properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = compare_openapi(base, candidate)
    return [(c.location, c.kind, c.breaking) for c in result.changes]


REQUEST = "request.application/json"
RESPONSE = "response.200.application/json"


def test_identical_documents_have_no_changes() -> None:
    doc = _doc(_body(_object(a={})))
    result = compare_openapi(doc, doc)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_paths_and_methods_are_breaking_and_sorted() -> None:
    base = {"paths": {"/b": {"get": {}}, "/a": {"post": {}, "get": {}}}}
    result = compare_openapi(base, {"paths": {"/a": {"get": {}}}})
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "post", "endpoint_removed"),
        ("/b", "get", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True


def test_added_endpoint_is_not_breaking() -> None:
    result = compare_openapi({}, {"paths": {"/a": {"get": {}}}})
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_parameters() -> None:
    base = _doc({"parameters": [{"name": "q", "in": "query"}]})
    candidate = _doc(
        {
            "parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "token", "in": "header", "required": True},
                {"name": "page", "in": "query"},
            ]
        }
    )
    assert _summary(base, candidate) == [
        ("parameter.header.token", "required_parameter_added", True),
        ("parameter.query.page", "optional_parameter_added", False),
        ("parameter.query.q", "required_parameter_added", True),
    ]


def test_parameter_enum_narrowed() -> None:
    def doc(values: list) -> dict:
        return _doc({"parameters": [{"name": "s", "in": "query", "schema": {"enum": values}}]})

    assert _summary(doc(["a", "b"]), doc(["a"])) == [
        ("parameter.query.s", "enum_narrowed", True)
    ]
    assert _summary(doc(["a"]), doc(["a", "b"])) == [
        ("parameter.query.s", "enum_widened", False)
    ]


def test_enum_added_is_narrowing_and_bool_differs_from_int() -> None:
    assert _summary(_doc(_body({})), _doc(_body({"enum": ["a"]}))) == [
        (REQUEST, "enum_narrowed", True)
    ]
    assert _summary(_doc(_body({"enum": [1]})), _doc(_body({"enum": [True]}))) == [
        (REQUEST, "enum_narrowed", True)
    ]


def test_additive_optional_fields_are_not_breaking() -> None:
    base = _doc({**_body(_object(a={})), **_response(_object(a={}))})
    candidate = _doc({**_body(_object(a={}, b={})), **_response(_object(a={}, c={}))})
    assert _summary(base, candidate) == [
        (f"{REQUEST}.b", "optional_field_added", False),
        (f"{RESPONSE}.c", "response_field_added", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking() -> None:
    base = _doc(_body(_object(a={})))
    candidate = _doc(_body(_object(["a", "b"], a={}, b={})))
    assert _summary(base, candidate) == [
        (f"{REQUEST}.a", "required_field_added", True),
        (f"{REQUEST}.b", "required_field_added", True),
    ]


def test_read_only_required_field_is_ignored_in_requests() -> None:
    candidate = _doc(_body(_object(["id"], id={"readOnly": True})))
    assert _summary(_doc(_body(_object())), candidate) == []


@pytest.mark.parametrize("new_id", [{}, {"readOnly": False}])
def test_required_field_that_stops_being_read_only_is_breaking(new_id: dict) -> None:
    base = _doc(_body(_object(["id"], id={"readOnly": True})))
    candidate = _doc(_body(_object(["id"], id=new_id)))
    assert _summary(base, candidate) == [(f"{REQUEST}.id", "required_field_added", True)]


@pytest.mark.parametrize("location", ["query", "header", "cookie"])
@pytest.mark.parametrize("required", [True, False])
def test_removed_parameter_is_breaking(location: str, required: bool) -> None:
    base = _doc({"parameters": [{"name": "p", "in": location, "required": required}]})
    result = compare_openapi(base, _doc({}))
    assert [(c.location, c.kind, c.breaking) for c in result.changes] == [
        (f"parameter.{location}.p", "parameter_removed", True)
    ]
    assert result.has_breaking_changes is True


def test_parameter_moved_to_path_level_is_not_removed() -> None:
    parameter = {"name": "q", "in": "query"}
    candidate = {"paths": {"/users": {"parameters": [parameter], "post": {}}}}
    assert _summary(_doc({"parameters": [parameter]}), candidate) == []


def test_nested_schema_diffs_through_refs_arrays_and_all_of() -> None:
    def doc(user: dict) -> dict:
        schema = {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
        return _doc(_response(schema), components={"schemas": {"User": user}})

    base = doc(_object(profile=_object(name={}, role={"enum": ["a", "b"]})))
    candidate = doc({"allOf": [_object(profile=_object(role={"enum": ["a"]}))]})
    assert _summary(base, candidate) == [
        (f"{RESPONSE}.[].profile.name", "response_field_removed", True),
        (f"{RESPONSE}.[].profile.role", "enum_narrowed", True),
    ]


def test_recursive_schema_terminates() -> None:
    def doc(node: dict) -> dict:
        ref = {"$ref": "#/components/schemas/Node"}
        return _doc(_response(ref), components={"schemas": {"Node": node}})

    child = {"$ref": "#/components/schemas/Node"}
    base = doc(_object(child=child, value={}))
    candidate = doc(_object(child=child))
    assert _summary(base, candidate) == [(f"{RESPONSE}.value", "response_field_removed", True)]


def test_response_status_codes() -> None:
    base = _doc({"responses": {"200": {}, "404": {}}})
    candidate = _doc({"responses": {"200": {}, "201": {}}})
    assert _summary(base, candidate) == [
        ("response.201", "response_added", False),
        ("response.404", "response_removed", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "kind", "breaking"),
    [
        ({}, _body({}), "request_body_added", False),
        ({}, _body({}, required=True), "request_body_required", True),
        (_body({}), _body({}, required=True), "request_body_required", True),
    ],
)
def test_request_body(old: dict, new: dict, kind: str, breaking: bool) -> None:
    assert _summary(_doc(old), _doc(new)) == [("request", kind, breaking)]


def test_removed_media_type_is_breaking() -> None:
    assert _summary(_doc(_body({})), _doc({})) == [(REQUEST, "media_type_removed", True)]


def test_order_is_independent_of_input_order() -> None:
    base = _doc(_response(_object(a={}, b={})))
    reordered = _doc(_response(_object(b={}, a={})))
    candidate = _doc(_response(_object()))
    assert compare_openapi(base, candidate) == compare_openapi(reordered, candidate)


def test_non_mapping_document_raises_type_error() -> None:
    with pytest.raises(TypeError, match="candidate"):
        compare_openapi({}, [])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "document",
    [
        {"paths": []},
        _doc({"parameters": {}}),
        _doc({"parameters": [{"name": "q"}]}),
        _doc({"requestBody": {"$ref": "other.yaml#/x"}}),
        _doc({"requestBody": {"$ref": "#/components/missing"}}),
    ],
)
def test_malformed_documents_raise_value_error(document: dict) -> None:
    with pytest.raises(ValueError):
        compare_openapi(document, document)
