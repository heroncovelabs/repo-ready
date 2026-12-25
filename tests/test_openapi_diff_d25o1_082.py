from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d25o1_082 import compare_openapi


def doc(paths: dict, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": paths, **extra}


def body(schema: dict, required: bool = False) -> dict:
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def reply(schema: dict) -> dict:
    return {"200": {"content": {"application/json": {"schema": schema}}}}


def obj(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def post(**operation: object) -> dict:
    return doc({"/u": {"post": operation}})


def summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    return [(c.kind, c.location, c.breaking) for c in compare_openapi(base, candidate).changes]


STRING = {"type": "string"}
REQ = "request[application/json]"
RES = "response.200[application/json]"


def test_identical_documents_have_no_changes() -> None:
    spec = post(requestBody=body(obj({"a": STRING})), responses=reply(obj({"a": STRING})))
    result = compare_openapi(spec, spec)
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_path_and_method_are_breaking() -> None:
    base = doc({"/a": {"get": {}}, "/b": {"get": {}, "delete": {}}})
    result = compare_openapi(base, doc({"/b": {"get": {}}}))
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "get", "endpoint_removed"),
        ("/b", "delete", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "GET /a: endpoint was removed"


def test_added_endpoint_is_not_breaking() -> None:
    result = compare_openapi(doc({}), doc({"/a": {"get": {}}}))
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_parameters_newly_required() -> None:
    base = post(parameters=[{"name": "old", "in": "query"}])
    candidate = post(
        parameters=[
            {"name": "old", "in": "query", "required": True},
            {"name": "new", "in": "query", "required": True},
            {"name": "opt", "in": "query"},
        ]
    )
    assert summary(base, candidate) == [
        ("required_parameter_added", "parameter.query.new", True),
        ("parameter_became_required", "parameter.query.old", True),
        ("optional_parameter_added", "parameter.query.opt", False),
    ]


def test_additive_optional_fields_are_not_breaking() -> None:
    base = post(requestBody=body(obj({})), responses=reply(obj({})))
    candidate = post(requestBody=body(obj({"q": STRING})), responses=reply(obj({"r": STRING})))
    assert summary(base, candidate) == [
        ("request_field_added", f"{REQ}.q", False),
        ("response_property_added", f"{RES}.r", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields() -> None:
    base = post(requestBody=body(obj({"a": STRING})))
    candidate = post(requestBody=body(obj({"a": STRING, "b": STRING}, ["a", "b"])))
    assert summary(base, candidate) == [
        ("request_field_required", f"{REQ}.a", True),
        ("request_field_required", f"{REQ}.b", True),
    ]


def test_nested_schema_diffs_through_refs_and_arrays() -> None:
    def spec(item: dict) -> dict:
        schema = obj({"items": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}})
        return doc(
            {"/u": {"get": {"responses": reply(schema)}}},
            components={"schemas": {"I": item}},
        )

    base = spec(obj({"id": STRING, "state": {"type": "string", "enum": ["a", "b"]}}))
    candidate = spec(obj({"state": {"type": "string", "enum": ["a"]}}))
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
def test_request_enum_and_type_changes(old: dict, new: dict, kind: str, breaking: bool) -> None:
    base = post(requestBody=body(old))
    assert summary(base, post(requestBody=body(new))) == [(kind, REQ, breaking)]


def test_response_status_codes() -> None:
    base = post(responses={"200": {}, "404": {}})
    candidate = post(responses={200: {}, "201": {}})
    assert summary(base, candidate) == [
        ("response_status_added", "response.201", False),
        ("response_status_removed", "response.404", True),
    ]


def test_removed_response_media_type_reports_properties() -> None:
    base = post(responses=reply(obj({"a": STRING})))
    assert summary(base, post(responses={"200": {}})) == [
        ("media_type_removed", RES, True),
        ("response_property_removed", f"{RES}.a", True),
    ]


def test_request_body_becoming_required_is_breaking() -> None:
    assert summary(post(), post(requestBody=body({}, True))) == [
        ("request_body_required", "request", True)
    ]
    assert summary(post(), post(requestBody=body({}))) == [
        ("request_body_added", "request", False)
    ]


def test_read_only_field_is_not_a_required_request_field() -> None:
    candidate = obj({"id": {"type": "string", "readOnly": True}}, ["id"])
    assert summary(post(requestBody=body(obj({}))), post(requestBody=body(candidate))) == []


def test_recursive_schema_terminates() -> None:
    node = obj({"next": {"$ref": "#/components/schemas/N"}})
    base = doc(
        {"/u": {"get": {"responses": reply({"$ref": "#/components/schemas/N"})}}},
        components={"schemas": {"N": node}},
    )
    assert summary(base, base) == []
    flat = doc({"/u": {"get": {"responses": reply(obj({}))}}})
    assert summary(base, flat) == [("response_property_removed", f"{RES}.next", True)]


def test_order_does_not_depend_on_input_order() -> None:
    first = doc({"/a": {"get": {}}, "/b": {"get": {}}})
    second = doc({"/b": {"get": {}}, "/a": {"get": {}}})
    assert compare_openapi(first, doc({})) == compare_openapi(second, doc({}))


def test_all_of_members_are_merged() -> None:
    def spec(extra: dict) -> dict:
        schema = {"allOf": [{"$ref": "#/components/schemas/Base"}, extra]}
        return doc(
            {"/u": {"get": {"responses": reply(schema)}}},
            components={"schemas": {"Base": obj({"id": STRING})}},
        )

    base = spec(obj({"name": STRING}))
    assert summary(base, spec(obj({}))) == [("response_property_removed", f"{RES}.name", True)]
    assert summary(base, base) == []


def test_all_of_request_required_and_enum() -> None:
    base = post(requestBody=body({"allOf": [obj({"a": {"enum": [1, 2]}})]}))
    candidate = post(requestBody=body({"allOf": [obj({"a": {"enum": [1]}}, ["a"])]}))
    assert summary(base, candidate) == [
        ("enum_narrowed", f"{REQ}.a", True),
        ("request_field_required", f"{REQ}.a", True),
    ]


@pytest.mark.parametrize("keyword", ["oneOf", "anyOf"])
def test_changes_inside_alternatives(keyword: str) -> None:
    def spec(values: list, required: list) -> dict:
        cat = obj({"mood": {"type": "string", "enum": values}}, required)
        return post(requestBody=body({keyword: [cat, {"type": "string"}]}))

    assert summary(spec(["a", "b"], []), spec(["a"], ["mood"])) == [
        ("enum_narrowed", f"{REQ}.mood", True),
        ("request_field_required", f"{REQ}.mood", True),
    ]


def test_reordered_alternatives_are_unchanged() -> None:
    first = post(requestBody=body({"anyOf": [STRING, {"type": "null"}]}))
    second = post(requestBody=body({"anyOf": [{"type": "null"}, STRING]}))
    assert summary(first, second) == []


def test_removed_and_added_alternatives() -> None:
    one = {"oneOf": [STRING]}
    two = {"oneOf": [STRING, {"type": "integer"}]}
    assert summary(post(requestBody=body(two)), post(requestBody=body(one))) == [
        ("variant_removed", REQ, True)
    ]
    assert summary(post(responses=reply(one)), post(responses=reply(two))) == [
        ("variant_added", RES, True)
    ]


def test_recursive_all_of_terminates() -> None:
    node = {"allOf": [obj({"next": {"$ref": "#/components/schemas/N"}})]}
    spec = doc(
        {"/u": {"get": {"responses": reply({"$ref": "#/components/schemas/N"})}}},
        components={"schemas": {"N": node}},
    )
    assert summary(spec, spec) == []


def test_renamed_path_variable_is_the_same_endpoint() -> None:
    def spec(name: str) -> dict:
        parameter = {"name": name, "in": "path", "required": True, "schema": STRING}
        return doc({f"/users/{{{name}}}": {"get": {"parameters": [parameter]}}})

    result = compare_openapi(spec("id"), spec("userId"))
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_renamed_path_still_reports_other_changes() -> None:
    base = doc({"/u/{id}": {"get": {}, "delete": {}}})
    result = compare_openapi(base, doc({"/u/{key}": {"get": {}}}))
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/u/{key}", "delete", "endpoint_removed")
    ]


def test_non_mapping_document_is_rejected() -> None:
    with pytest.raises(TypeError, match="candidate"):
        compare_openapi(doc({}), [])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "schema",
    [{"$ref": "other.json#/A"}, {"$ref": "#/missing"}, {"enum": "a"}, {"required": "a"}],
)
def test_malformed_schema_is_rejected(schema: dict) -> None:
    spec = post(requestBody=body(schema))
    with pytest.raises(ValueError):
        compare_openapi(spec, spec)
