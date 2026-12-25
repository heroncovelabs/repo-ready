"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_d24e1_083 import compare_openapi


def _doc(paths: dict, **extra: object) -> dict:
    return {"openapi": "3.0.3", "paths": paths, **extra}


def _body(schema: dict, required: bool = False) -> dict:
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _request(schema: dict) -> dict:
    return _doc({"/u": {"post": {"requestBody": _body(schema)}}})


def _response(schema: dict) -> dict:
    content = {"application/json": {"schema": schema}}
    return _doc({"/u": {"get": {"responses": {"200": {"content": content}}}}})


def _summary(base: dict, candidate: dict) -> list[tuple[str, str, bool]]:
    result = compare_openapi(base, candidate)
    return [(c.kind, c.location, c.breaking) for c in result.changes]


def _obj(properties: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


STR = {"type": "string"}
REQ = "request[application/json]"
RES = "response[200][application/json]"


def test_identical_documents_have_no_changes() -> None:
    doc = _response(_obj({"id": STR}))
    result = compare_openapi(doc, doc)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_paths_and_methods_are_breaking() -> None:
    base = _doc({"/b": {"get": {}, "delete": {}}, "/a": {"get": {}}})
    result = compare_openapi(base, _doc({"/b": {"get": {}}}))
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "get", "endpoint_removed"),
        ("/b", "delete", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True


def test_added_endpoint_is_non_breaking_and_serialisable() -> None:
    result = compare_openapi(_doc({}), _doc({"/a": {"get": {}}}))
    assert result.to_dict() == {
        "changes": [
            {
                "path": "/a",
                "method": "get",
                "location": "",
                "kind": "endpoint_added",
                "breaking": False,
                "message": "GET /a: endpoint was added",
            }
        ],
        "has_breaking_changes": False,
    }


def test_parameter_changes() -> None:
    def doc(*parameters: dict) -> dict:
        return _doc({"/u": {"get": {"parameters": list(parameters)}}})

    base = doc({"name": "a", "in": "query"}, {"name": "gone", "in": "query"})
    candidate = doc(
        {"name": "a", "in": "query", "required": True},
        {"name": "b", "in": "header", "required": True},
        {"name": "c", "in": "query"},
    )
    assert _summary(base, candidate) == [
        ("required_parameter_added", "parameter[header:b]", True),
        ("required_parameter_added", "parameter[query:a]", True),
        ("parameter_added", "parameter[query:c]", False),
        ("parameter_removed", "parameter[query:gone]", False),
    ]


def test_path_level_parameter_ref_and_enum_narrowing() -> None:
    def doc(values: list) -> dict:
        return _doc(
            {"/u": {"parameters": [{"$ref": "#/components/parameters/S"}], "get": {}}},
            components={
                "parameters": {"S": {"name": "s", "in": "query", "schema": {"enum": values}}}
            },
        )

    result = compare_openapi(doc(["a", "b"]), doc(["a"]))
    assert [(c.kind, c.location) for c in result.changes] == [
        ("enum_narrowed", "parameter[query:s]")
    ]
    assert result.changes[0].message.endswith('enum values removed: "b"')


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ({}, {"enum": ["a"]}, [("enum_narrowed", REQ, True)]),
        ({"enum": ["a"]}, {}, [("enum_widened", REQ, False)]),
        ({"enum": ["a"]}, {"enum": ["a", "b"]}, [("enum_widened", REQ, False)]),
        ({"enum": [1, 2]}, {"enum": [2, 1]}, []),
        (
            {"enum": [1]},
            {"enum": [True]},
            [("enum_narrowed", REQ, True), ("enum_widened", REQ, False)],
        ),
    ],
)
def test_enum_changes(old: dict, new: dict, expected: list) -> None:
    assert _summary(_request(old), _request(new)) == expected


def test_additive_optional_fields_are_non_breaking() -> None:
    base = _obj({"id": STR})
    candidate = _obj({"id": STR, "nick": STR})
    assert _summary(_request(base), _request(candidate)) == [
        ("request_field_added", f"{REQ}.nick", False)
    ]
    assert _summary(_response(base), _response(candidate)) == [
        ("response_property_added", f"{RES}.nick", False)
    ]
    assert compare_openapi(_request(base), _request(candidate)).has_breaking_changes is False


def test_newly_required_request_fields() -> None:
    base = _request(_obj({"a": STR}))
    candidate = _request(_obj({"a": STR, "b": STR}, ["a", "b"]))
    assert _summary(base, candidate) == [
        ("request_field_required", f"{REQ}.a", True),
        ("request_field_required", f"{REQ}.b", True),
    ]


def test_nested_schema_diffs_through_refs_arrays_and_all_of() -> None:
    def doc(item: dict) -> dict:
        document = _response(
            _obj({"items": {"type": "array", "items": {"$ref": "#/components/schemas/I"}}})
        )
        document["components"] = {"schemas": {"I": {"allOf": [item]}}}
        return document

    base = doc(_obj({"id": STR, "meta": _obj({"tag": STR})}))
    candidate = doc(_obj({"meta": _obj({})}))
    assert _summary(base, candidate) == [
        ("response_property_removed", f"{RES}.items[].id", True),
        ("response_property_removed", f"{RES}.items[].meta.tag", True),
    ]


def test_nested_required_field_in_additional_properties() -> None:
    def schema(required: list) -> dict:
        return {"additionalProperties": _obj({"x": STR}, required)}

    assert _summary(_request(schema([])), _request(schema(["x"]))) == [
        ("request_field_required", f"{REQ}{{*}}.x", True)
    ]


def test_recursive_schema_terminates() -> None:
    def doc(properties: dict) -> dict:
        document = _response({"$ref": "#/components/schemas/N"})
        node = _obj({"next": {"$ref": "#/components/schemas/N"}, **properties})
        document["components"] = {"schemas": {"N": node}}
        return document

    assert _summary(doc({"v": STR}), doc({})) == [
        ("response_property_removed", f"{RES}.v", True)
    ]


def test_response_status_codes_and_media_types() -> None:
    def doc(responses: dict) -> dict:
        return _doc({"/u": {"get": {"responses": responses}}})

    base = doc({"200": {"content": {"text/plain": {}}}, "404": {}})
    candidate = doc({200: {"content": {"text/csv": {}}}, "201": {}})
    assert _summary(base, candidate) == [
        ("media_type_added", "response[200][text/csv]", False),
        ("media_type_removed", "response[200][text/plain]", True),
        ("response_status_added", "response[201]", False),
        ("response_status_removed", "response[404]", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (None, _body({}), [("request_body_added", "request", False)]),
        (None, _body({}, True), [("request_body_required", "request", True)]),
        (_body({}), _body({}, True), [("request_body_required", "request", True)]),
        (_body({}), None, [("request_body_removed", "request", False)]),
    ],
)
def test_request_body_changes(old: dict | None, new: dict | None, expected: list) -> None:
    def doc(body: dict | None) -> dict:
        return _doc({"/u": {"post": {"requestBody": body} if body else {}}})

    assert _summary(doc(old), doc(new)) == expected


def test_output_does_not_depend_on_input_order() -> None:
    first = _doc({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
    second = _doc({"/b": {"get": {}}, "/a": {"post": {}, "get": {}}})
    assert compare_openapi(first, _doc({})) == compare_openapi(second, _doc({}))


@pytest.mark.parametrize(
    ("sibling", "expected"),
    [
        ({"required": ["a"]}, ("request_field_required", f"{REQ}.a", True)),
        ({"enum": ["x"]}, ("enum_narrowed", REQ, True)),
    ],
)
def test_ref_siblings_apply_except_in_openapi_30(sibling: dict, expected: tuple) -> None:
    def doc(version: str, extra: dict) -> dict:
        document = _request({"$ref": "#/components/schemas/X", **extra})
        document["openapi"] = version
        document["components"] = {"schemas": {"X": {"properties": {"a": STR}}}}
        return document

    assert _summary(doc("3.1.0", {}), doc("3.1.0", sibling)) == [expected]
    assert _summary(doc("3.0.3", {}), doc("3.0.3", sibling)) == []


def test_read_only_properties_are_not_required_in_requests() -> None:
    read_only = {"type": "string", "readOnly": True}
    base = _obj({"a": STR})
    candidate = _obj({"a": STR, "id": read_only}, ["id"])
    assert _summary(_request(base), _request(candidate)) == [
        ("request_field_added", f"{REQ}.id", False)
    ]


def test_read_only_contents_are_compared_only_in_responses() -> None:
    def schema(required: list, values: list) -> dict:
        meta = _obj({"v": {"enum": values}}, required)
        return _obj({"meta": {**meta, "readOnly": True}}, ["meta"])

    base, candidate = schema([], ["a", "b"]), schema(["v"], ["a"])
    assert _summary(_request(base), _request(candidate)) == []
    assert _summary(_response(base), _response(candidate)) == [
        ("enum_narrowed", f"{RES}.meta.v", True)
    ]


def test_dropping_read_only_makes_a_required_field_breaking() -> None:
    base = _obj({"id": {"readOnly": True}}, ["id"])
    candidate = _obj({"id": {}}, ["id"])
    assert _summary(_request(base), _request(candidate)) == [
        ("request_field_required", f"{REQ}.id", True)
    ]


def test_specification_extensions_are_skipped() -> None:
    base = _doc({"x-note": "text", "/u": {"get": {"responses": {"x-foo": "bar"}}}})
    candidate = _doc({"/u": {"get": {"responses": {}}}})
    assert _summary(base, candidate) == []
    assert _summary(candidate, base) == []


def test_non_mapping_document_is_rejected() -> None:
    with pytest.raises(TypeError, match="candidate"):
        compare_openapi(_doc({}), [])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        ({"$ref": "other.json#/A"}, "only local"),
        ({"$ref": "#/components/schemas/Missing"}, "unresolved"),
        ({"properties": []}, "'properties' must be an object"),
        ({"enum": "a"}, "'enum' must be an array"),
    ],
)
def test_malformed_schemas_are_rejected(schema: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        compare_openapi(_request(schema), _request(schema))
