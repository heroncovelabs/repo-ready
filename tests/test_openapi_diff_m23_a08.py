from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_a08 import compare_openapi

JSON = "application/json"


def doc(operation=None, method="post", path="/users", **extra):
    return {"openapi": "3.0.3", "paths": {path: {method: operation or {}}}, **extra}


def body(schema, required=False):
    return {"requestBody": {"required": required, "content": {JSON: {"schema": schema}}}}


def response(schema, status="200"):
    return {"responses": {status: {"content": {JSON: {"schema": schema}}}}}


def obj(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required)}


def records(base, candidate):
    return [(c.location, c.kind, c.breaking) for c in compare_openapi(base, candidate).changes]


STRING = {"type": "string"}
REQ = f"request.{JSON}"
RES = f"response.200.{JSON}"


def test_identical_documents_have_no_changes():
    document = doc({**body(obj(a=STRING)), **response(obj(b=STRING))})
    result = compare_openapi(document, document)
    assert result.changes == ()
    assert result.has_breaking_changes is False


def test_removed_path_and_operation_are_breaking():
    base = {"paths": {"/a": {"get": {}}, "/b": {"get": {}, "delete": {}}}}
    candidate = {"paths": {"/b": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", None, "path_removed"),
        ("/b", "delete", "operation_removed"),
    ]
    assert result.has_breaking_changes is True


def test_added_path_and_operation_are_not_breaking():
    base = {"paths": {"/a": {"get": {}}}}
    candidate = {"paths": {"/a": {"get": {}, "post": {}}, "/b": {"get": {}}}}
    result = compare_openapi(base, candidate)
    assert [c.kind for c in result.changes] == ["operation_added", "path_added"]
    assert result.has_breaking_changes is False


def test_new_and_newly_required_parameters():
    base = doc({"parameters": [{"name": "q", "in": "query"}]})
    candidate = doc(
        {
            "parameters": [
                {"name": "q", "in": "query", "required": True},
                {"name": "t", "in": "header", "required": True},
                {"name": "o", "in": "query"},
            ]
        }
    )
    assert records(base, candidate) == [
        ("parameter.header.t", "required_parameter_added", True),
        ("parameter.query.o", "optional_parameter_added", False),
        ("parameter.query.q", "required_parameter_added", True),
    ]


def test_parameter_enum_narrowed_and_ref_resolution():
    def make(values):
        return doc(
            {"parameters": [{"$ref": "#/components/parameters/S"}]},
            components={
                "parameters": {"S": {"name": "s", "in": "query", "schema": {"enum": values}}}
            },
        )

    result = compare_openapi(make(["a", "b"]), make(["a"]))
    assert [(c.location, c.kind) for c in result.changes] == [
        ("parameter.query.s", "enum_narrowed")
    ]
    assert result.changes[0].message == (
        'POST /users parameter.query.s: enum narrowed (removed ["b"])'
    )


def test_additive_optional_fields_are_not_breaking():
    base = doc({**body(obj(a=STRING)), **response(obj(a=STRING))})
    candidate = doc(
        {**body(obj(a=STRING, b=STRING)), **response(obj(a=STRING, c=STRING))}
    )
    assert records(base, candidate) == [
        (f"{REQ}.b", "optional_property_added", False),
        (f"{RES}.c", "response_property_added", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


def test_newly_required_request_fields_are_breaking():
    base = doc(body(obj(a=STRING)))
    candidate = doc(body(obj(["a", "b"], a=STRING, b=STRING)))
    assert records(base, candidate) == [
        (f"{REQ}.a", "required_property_added", True),
        (f"{REQ}.b", "required_property_added", True),
    ]


def test_read_only_field_is_not_required_in_requests():
    candidate = doc(body(obj(["id"], id={"type": "string", "readOnly": True})))
    assert compare_openapi(doc(body(obj())), candidate).has_breaking_changes is False


def test_new_read_only_required_property_is_still_recorded():
    candidate = doc(body(obj(["id"], id={"type": "string", "readOnly": True})))
    assert records(doc(body(obj())), candidate) == [
        (f"{REQ}.id", "optional_property_added", False)
    ]


def ref_doc(version, **siblings):
    schema = {"$ref": "#/components/schemas/U", **siblings}
    components = {"schemas": {"U": obj(name=STRING)}}
    return doc(body(schema), components=components) | {"openapi": version}


@pytest.mark.parametrize(
    ("siblings", "expected"),
    [
        ({"required": ["name"]}, (f"{REQ}.name", "required_property_added", True)),
        ({"enum": [{}]}, (REQ, "enum_narrowed", True)),
        ({"properties": {"age": STRING}}, (f"{REQ}.age", "optional_property_added", False)),
    ],
)
def test_ref_siblings_apply_in_3_1_only(siblings, expected):
    assert records(ref_doc("3.1.0"), ref_doc("3.1.0", **siblings)) == [expected]
    assert records(ref_doc("3.0.3"), ref_doc("3.0.3", **siblings)) == []


def test_read_only_next_to_ref_is_honoured_in_3_1():
    def make(required):
        schema = obj(required, id={"$ref": "#/components/schemas/Id", "readOnly": True})
        return doc(body(schema), components={"schemas": {"Id": STRING}}) | {"openapi": "3.1.0"}

    assert records(make([]), make(["id"])) == []


def test_header_names_are_case_insensitive():
    def make(name, required=True):
        return doc({"parameters": [{"name": name, "in": "header", "required": required}]})

    assert records(make("X-Id"), make("x-id")) == []
    assert records(make("X-Id", False), make("x-id")) == [
        ("parameter.header.x-id", "required_parameter_added", True)
    ]


def test_query_names_remain_case_sensitive():
    base = doc({"parameters": [{"name": "Id", "in": "query"}]})
    candidate = doc({"parameters": [{"name": "id", "in": "query"}]})
    assert records(base, candidate) == [
        ("parameter.query.Id", "parameter_removed", False),
        ("parameter.query.id", "optional_parameter_added", False),
    ]


def test_request_body_becoming_mandatory():
    candidate = doc(body(obj(["a"], a=STRING), required=True))
    assert records(doc(), candidate) == [
        ("request", "request_body_required", True),
        (f"{REQ}.a", "required_property_added", True),
    ]
    optional = doc(body(obj(["a"], a=STRING)))
    assert records(doc(), optional) == [("request", "request_body_added", False)]


def test_removed_response_property_and_status_code():
    base = doc({"responses": {"200": response(obj(a=STRING))["responses"]["200"], "404": {}}})
    candidate = doc({"responses": {**response(obj())["responses"], 201: {}}})
    assert records(base, candidate) == [
        (f"{RES}.a", "response_property_removed", True),
        ("response.201", "response_added", False),
        ("response.404", "response_removed", True),
    ]


def test_removed_response_media_type_is_breaking():
    assert records(doc(response(obj())), doc({"responses": {"200": {}}})) == [
        (RES, "media_type_removed", True)
    ]


def test_nested_schema_diffs_through_arrays_maps_refs_and_all_of():
    def make(item, extra):
        schema = obj(
            items={"type": "array", "items": {"$ref": "#/components/schemas/Item"}},
            meta={"additionalProperties": extra},
        )
        return doc(
            response({"allOf": [schema]}),
            components={"schemas": {"Item": item}},
        )

    base = make(obj(id=STRING, tag={"enum": ["x"]}), obj(v=STRING))
    candidate = make(obj(tag={"enum": ["x", "y"]}), obj())
    assert records(base, candidate) == [
        (f"{RES}.items[].id", "response_property_removed", True),
        (f"{RES}.items[].tag", "enum_widened", False),
        (f"{RES}.meta.*.v", "response_property_removed", True),
    ]


def test_adding_an_enum_is_narrowing_and_keeps_value_types():
    assert records(doc(body(STRING)), doc(body({"enum": ["a"]}))) == [
        (REQ, "enum_narrowed", True)
    ]
    assert records(doc(body({"enum": [1]})), doc(body({"enum": [True]}))) == [
        (REQ, "enum_narrowed", True),
        (REQ, "enum_widened", False),
    ]


def test_recursive_schema_terminates():
    def make(**extra):
        node = obj(child={"$ref": "#/components/schemas/Node"}, **extra)
        return doc(
            response({"$ref": "#/components/schemas/Node"}),
            components={"schemas": {"Node": node}},
        )

    assert records(make(a=STRING), make()) == [
        (f"{RES}.a", "response_property_removed", True)
    ]


def test_output_is_independent_of_declaration_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"get": {}}}}
    reordered = {"paths": {"/a": {"get": {}}, "/b": {"get": {}}}}
    result = compare_openapi(base, {"paths": {}})
    assert result == compare_openapi(reordered, {"paths": {}})
    assert [c.path for c in result.changes] == ["/a", "/b"]
    assert result.to_dict()["has_breaking_changes"] is True


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_mapping_document_raises_type_error(bad):
    with pytest.raises(TypeError):
        compare_openapi(bad, {})


@pytest.mark.parametrize(
    "operation",
    [
        {"parameters": {}},
        {"parameters": [{"name": "q"}]},
        body({"$ref": "#/components/schemas/Missing"}),
        body({"$ref": "other.yaml#/A"}),
        body({"required": "a"}),
        body({"enum": "a"}),
    ],
)
def test_malformed_input_raises_value_error(operation):
    with pytest.raises(ValueError):
        compare_openapi(doc(operation), doc(operation))
