"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_d08 import compare_openapi_specs


def spec(operation: dict, path: str = "/users", method: str = "post") -> dict:
    return {"openapi": "3.0.3", "paths": {path: {method: operation}}}


def body(schema: dict, required: bool = False) -> dict:
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def response(schema: dict) -> dict:
    return {"responses": {"200": {"content": {"application/json": {"schema": schema}}}}}


def obj(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


STRING = {"type": "string"}
REQ = "request.body[application/json]"
RES = "response.200[application/json]"


def summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    report = compare_openapi_specs(base, candidate)
    return [(c.kind, c.location, c.breaking) for c in report.changes]


def test_identical_specs_have_no_changes() -> None:
    document = spec(body(obj({"a": STRING})))
    assert compare_openapi_specs(document, document).to_dict() == {
        "changes": [],
        "has_breaking_changes": False,
    }


def test_removed_path_and_method_are_breaking_and_sorted() -> None:
    base = {"paths": {"/b": {"get": {}}, "/a": {"delete": {}, "get": {}}}}
    candidate = {"paths": {"/a": {"get": {}}}}
    report = compare_openapi_specs(base, candidate)
    assert [(c.kind, c.path, c.method) for c in report.changes] == [
        ("endpoint_removed", "/a", "delete"),
        ("endpoint_removed", "/b", "get"),
    ]
    assert report.has_breaking_changes is True
    assert report.changes[0].message == "DELETE /a: endpoint was removed"


def test_added_endpoint_is_not_breaking() -> None:
    report = compare_openapi_specs({}, spec({}))
    assert [c.kind for c in report.changes] == ["endpoint_added"]
    assert report.has_breaking_changes is False


def test_newly_required_and_optional_parameters() -> None:
    base = spec({"parameters": [{"name": "q", "in": "query"}]})
    candidate = spec(
        {
            "parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "new", "in": "query", "required": True},
                {"name": "opt", "in": "query"},
            ]
        }
    )
    assert summary(base, candidate) == [
        ("parameter_required", "request.query.new", True),
        ("parameter_added", "request.query.opt", False),
        ("parameter_required", "request.query.q", True),
    ]


def test_removed_parameter_and_header_case() -> None:
    base = spec(
        {"parameters": [{"name": "X-Id", "in": "header"}, {"name": "q", "in": "query"}]}
    )
    candidate = spec({"parameters": [{"name": "x-id", "in": "header"}]})
    assert summary(base, candidate) == [("parameter_removed", "request.query.q", True)]


def test_additive_optional_fields_are_not_breaking() -> None:
    base = spec({**body(obj({})), **response(obj({}))})
    candidate = spec({**body(obj({"a": STRING})), **response(obj({"b": STRING}))})
    assert summary(base, candidate) == [
        ("request_field_added", f"{REQ}.a", False),
        ("response_property_added", f"{RES}.b", False),
    ]
    assert compare_openapi_specs(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields() -> None:
    base = spec(body(obj({"a": STRING})))
    candidate = spec(body(obj({"a": STRING, "b": STRING}, ["a", "b"])))
    assert summary(base, candidate) == [
        ("request_field_required", f"{REQ}.a", True),
        ("request_field_required", f"{REQ}.b", True),
    ]


def test_nested_schema_diffs_through_arrays_and_refs() -> None:
    def document(item: dict) -> dict:
        result = spec(
            response(obj({"items": {"type": "array", "items": {"$ref": "#/c/Item"}}}))
        )
        result["c"] = {"Item": item}
        return result

    base = document(obj({"id": STRING, "state": {"type": "string", "enum": ["a", "b"]}}))
    candidate = document(obj({"state": {"type": "string", "enum": ["a"]}}))
    assert summary(base, candidate) == [
        ("response_property_removed", f"{RES}.items[].id", True),
        ("enum_narrowed", f"{RES}.items[].state", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "kind", "breaking"),
    [
        ({"enum": [1, 2]}, {"enum": [1]}, "enum_narrowed", True),
        ({}, {"enum": [1]}, "enum_narrowed", True),
        ({"enum": [1]}, {"enum": [1, 2]}, "enum_widened", False),
        ({"enum": [1]}, {}, "enum_widened", False),
        ({"type": "integer"}, {"type": "number"}, "type_changed", False),
        ({"type": "number"}, {"type": "integer"}, "type_changed", True),
    ],
)
def test_request_value_changes(old: dict, new: dict, kind: str, breaking: bool) -> None:
    assert summary(spec(body(old)), spec(body(new))) == [(kind, REQ, breaking)]


@pytest.mark.parametrize(
    ("old", "new", "breaking"),
    [
        ({"enum": ["a"]}, {"enum": ["a", "b"]}, True),
        ({"enum": ["a"]}, {}, True),
    ],
)
def test_response_enum_widening_is_breaking(old: dict, new: dict, breaking: bool) -> None:
    base, candidate = spec(response(old)), spec(response(new))
    assert summary(base, candidate) == [("enum_widened", RES, breaking)]
    assert compare_openapi_specs(base, candidate).has_breaking_changes is breaking


@pytest.mark.parametrize(
    ("keyword", "suffix"), [("items", "[]"), ("additionalProperties", ".*")]
)
def test_adding_a_subschema_constraint(keyword: str, suffix: str) -> None:
    loose, tight = {}, {keyword: STRING}
    assert summary(spec(body(loose)), spec(body(tight))) == [
        ("type_changed", REQ + suffix, True)
    ]
    assert summary(spec(body(tight)), spec(body(loose))) == [
        ("type_changed", REQ + suffix, False)
    ]
    assert summary(spec(response(tight)), spec(response(loose))) == [
        ("type_changed", RES + suffix, True)
    ]


@pytest.mark.parametrize("open_schema", [{}, {"additionalProperties": True}])
def test_closing_and_opening_additional_properties(open_schema: dict) -> None:
    closed = {"additionalProperties": False}
    location = f"{REQ}.*"
    assert summary(spec(body(open_schema)), spec(body(closed))) == [
        ("schema_closed", location, True)
    ]
    assert summary(spec(body(closed)), spec(body(open_schema))) == [
        ("schema_opened", location, False)
    ]
    assert summary(spec(response(open_schema)), spec(response(closed))) == [
        ("schema_closed", f"{RES}.*", False)
    ]
    assert summary(spec(response(closed)), spec(response(open_schema))) == [
        ("schema_opened", f"{RES}.*", True)
    ]
    assert summary(spec(body(closed)), spec(body(closed))) == []


def test_recursive_items_against_unconstrained_schema_terminates() -> None:
    candidate = spec(body({"$ref": "#/c/List"}))
    candidate["c"] = {"List": {"items": {"$ref": "#/c/List"}}}
    assert summary(spec(body({})), candidate) == []


def test_request_body_requirement_and_removal() -> None:
    assert summary(spec({}), spec(body({}, True))) == [
        ("request_body_required", "request.body", True)
    ]
    assert summary(spec({}), spec(body({}))) == [
        ("request_body_added", "request.body", False)
    ]
    assert summary(spec(body({})), spec({})) == [
        ("request_body_removed", "request.body", True)
    ]


def test_response_status_codes() -> None:
    base = spec({"responses": {"200": {}, "404": {}}})
    candidate = spec({"responses": {200: {}, "201": {}}})
    assert summary(base, candidate) == [
        ("response_status_added", "response.201", False),
        ("response_status_removed", "response.404", True),
    ]


def test_read_only_required_field_is_ignored_in_requests() -> None:
    base = spec(body(obj({})))
    candidate = spec(body(obj({"id": {"type": "string", "readOnly": True}}, ["id"])))
    assert summary(base, candidate) == []


def test_recursive_schema_terminates() -> None:
    def document(extra: dict) -> dict:
        result = spec(response({"$ref": "#/c/Node"}))
        result["c"] = {"Node": obj({"next": {"$ref": "#/c/Node"}, **extra})}
        return result

    assert summary(document({"v": STRING}), document({})) == [
        ("response_property_removed", f"{RES}.v", True)
    ]


@pytest.mark.parametrize(("base", "candidate"), [([], {}), ({}, "text")])
def test_non_mapping_document_raises(base: object, candidate: object) -> None:
    with pytest.raises(TypeError):
        compare_openapi_specs(base, candidate)


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "q"}]},
        {"responses": []},
        body({"$ref": "#/missing"}),
        body({"$ref": "other.json#/A"}),
        body({"enum": "a"}),
    ],
)
def test_malformed_input_raises(operation: dict) -> None:
    document = spec(operation)
    with pytest.raises(ValueError):
        compare_openapi_specs(document, document)
