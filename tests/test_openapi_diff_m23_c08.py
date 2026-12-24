"""Tests for the OpenAPI subset comparator."""

from __future__ import annotations

import pytest

from repo_ready.openapi_diff_m23_c08 import compare_openapi


def doc(operation=None, path="/users", method="post", **extra):
    return {"openapi": "3.0.3", "paths": {path: {method: operation or {}}}, **extra}


def body(schema, required=False):
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        }
    }


def reply(schema, status="200"):
    return {"responses": {status: {"content": {"application/json": {"schema": schema}}}}}


def obj(required=(), **properties):
    return {"type": "object", "properties": properties, "required": list(required)}


STRING = {"type": "string"}
REQUEST = "request[application/json]"
RESPONSE = "response[200][application/json]"


def summary(base, candidate):
    result = compare_openapi(base, candidate)
    return [(c.kind, c.location, c.breaking) for c in result.changes]


def test_identical_documents_have_no_changes():
    spec = doc({**body(obj(a=STRING)), **reply(obj(b=STRING))})
    result = compare_openapi(spec, spec)
    assert result.to_dict() == {"changes": [], "has_breaking_changes": False}


def test_removed_path_and_method_are_breaking():
    base = {"paths": {"/a": {"get": {}, "post": {}}, "/b": {"delete": {}}}}
    result = compare_openapi(base, {"paths": {"/a": {"get": {}}}})
    assert [(c.path, c.method, c.kind) for c in result.changes] == [
        ("/a", "post", "endpoint_removed"),
        ("/b", "delete", "endpoint_removed"),
    ]
    assert result.has_breaking_changes is True
    assert result.changes[0].message == "POST /a: endpoint was removed"


def test_added_endpoint_is_not_breaking():
    result = compare_openapi({"paths": {}}, doc())
    assert [c.kind for c in result.changes] == ["endpoint_added"]
    assert result.has_breaking_changes is False


def test_changes_are_sorted_by_path_then_method_order():
    base = {"paths": {"/b": {"get": {}}, "/a": {"delete": {}, "get": {}}}}
    result = compare_openapi(base, {"paths": {}})
    assert [(c.path, c.method) for c in result.changes] == [
        ("/a", "get"),
        ("/a", "delete"),
        ("/b", "get"),
    ]


def test_parameter_changes():
    def params(*entries):
        return doc({"parameters": list(entries)})

    base = params({"name": "q", "in": "query"}, {"name": "old", "in": "query"})
    candidate = params(
        {"name": "q", "in": "query", "required": True},
        {"name": "id", "in": "header", "required": True},
        {"name": "page", "in": "query"},
    )
    assert summary(base, candidate) == [
        ("required_parameter_added", "parameter.header.id", True),
        ("parameter_removed", "parameter.query.old", False),
        ("optional_parameter_added", "parameter.query.page", False),
        ("required_parameter_added", "parameter.query.q", True),
    ]


def test_path_level_parameter_ref_and_narrowed_enum():
    def spec(values):
        parameter = {"name": "sort", "in": "query", "schema": {"enum": values}}
        return {
            "paths": {"/a": {"parameters": [{"$ref": "#/components/parameters/S"}], "get": {}}},
            "components": {"parameters": {"S": parameter}},
        }

    result = compare_openapi(spec(["asc", "desc"]), spec(["asc"]))
    assert [(c.kind, c.breaking) for c in result.changes] == [("enum_narrowed", True)]
    assert result.changes[0].message.endswith('enum values removed: "desc"')
    assert summary(spec(["asc"]), spec(["asc", "desc"])) == [
        ("enum_widened", "parameter.query.sort", False)
    ]


def test_additive_optional_fields_are_not_breaking():
    base = doc({**body(obj(a=STRING)), **reply(obj(a=STRING))})
    candidate = doc({**body(obj(a=STRING, b=STRING)), **reply(obj(a=STRING, b=STRING))})
    assert summary(base, candidate) == [
        ("optional_request_field_added", f"{REQUEST}.b", False),
        ("response_property_added", f"{RESPONSE}.b", False),
    ]
    assert compare_openapi(base, candidate).has_breaking_changes is False


@pytest.mark.parametrize(
    "before",
    [obj(a=STRING), obj()],
    ids=["optional-becomes-required", "new-required-field"],
)
def test_newly_required_request_field_is_breaking(before):
    assert summary(doc(body(before)), doc(body(obj(["a"], a=STRING)))) == [
        ("required_request_field_added", f"{REQUEST}.a", True)
    ]


def test_nested_schema_diffs_through_refs_arrays_and_all_of():
    def spec(item):
        return doc(
            reply({"type": "array", "items": {"$ref": "#/components/schemas/Item"}}),
            components={"schemas": {"Item": item}},
        )

    base = spec(obj(owner=obj(name=STRING, mail=STRING)))
    candidate = spec({"allOf": [obj(owner=obj(name=STRING))]})
    assert summary(base, candidate) == [
        ("response_property_removed", f"{RESPONSE}[].owner.mail", True)
    ]


def test_recursive_schema_terminates():
    def spec(extra):
        node = obj(child={"$ref": "#/components/schemas/Node"}, **extra)
        return doc(
            reply({"$ref": "#/components/schemas/Node"}),
            components={"schemas": {"Node": node}},
        )

    assert summary(spec({"v": STRING}), spec({})) == [
        ("response_property_removed", f"{RESPONSE}.v", True)
    ]


def test_removed_response_schema_reports_removed_properties():
    assert summary(doc(reply(obj(a=STRING))), doc(reply({}))) == [
        ("type_changed", RESPONSE, True),
        ("response_property_removed", f"{RESPONSE}.a", True),
    ]


@pytest.mark.parametrize(
    ("old", "new", "request_breaks", "response_breaks"),
    [({}, {"type": "integer"}, True, False), ({"type": "string"}, {}, False, True)],
    ids=["type-added", "type-removed"],
)
def test_adding_or_removing_type(old, new, request_breaks, response_breaks):
    assert summary(doc(body(old)), doc(body(new))) == [
        ("type_changed", REQUEST, request_breaks)
    ]
    assert summary(doc(reply(old)), doc(reply(new))) == [
        ("type_changed", RESPONSE, response_breaks)
    ]


@pytest.mark.parametrize("extra", [{}, {"additionalProperties": True},
                                   {"additionalProperties": STRING}])
def test_closing_and_opening_objects(extra):
    opened = {**obj(), **extra}
    closed = {**obj(), "additionalProperties": False}
    assert summary(doc(body(opened)), doc(body(closed))) == [
        ("additional_properties_closed", REQUEST, True)
    ]
    assert summary(doc(body(closed)), doc(body(opened))) == [
        ("additional_properties_opened", REQUEST, False)
    ]
    assert summary(doc(reply(opened)), doc(reply(closed))) == [
        ("additional_properties_closed", RESPONSE, False)
    ]


def test_removing_field_from_closed_request_object_is_breaking():
    base = {**obj(a=STRING), "additionalProperties": False}
    candidate = {**obj(), "additionalProperties": False}
    assert summary(doc(body(base)), doc(body(candidate))) == [
        ("request_field_removed", f"{REQUEST}.a", True)
    ]


def test_response_status_codes():
    base = doc({"responses": {200: {}, "404": {}}})
    candidate = doc({"responses": {"200": {}, "201": {}}})
    assert summary(base, candidate) == [
        ("response_status_added", "response[201]", False),
        ("response_status_removed", "response[404]", True),
    ]


def test_request_body_becoming_required_or_added():
    assert summary(doc(), doc(body(obj(), required=True))) == [
        ("request_body_required", "request", True)
    ]
    assert summary(doc(), doc(body(obj(["a"], a=STRING)))) == [
        ("request_body_added", "request", False)
    ]


@pytest.mark.parametrize(
    ("old", "new", "request_breaks", "response_breaks"),
    [("integer", "number", False, True), ("number", "integer", True, False)],
)
def test_type_change_depends_on_direction(old, new, request_breaks, response_breaks):
    base, candidate = {"type": old}, {"type": new}
    assert summary(doc(body(base)), doc(body(candidate))) == [
        ("type_changed", REQUEST, request_breaks)
    ]
    assert summary(doc(reply(base)), doc(reply(candidate))) == [
        ("type_changed", RESPONSE, response_breaks)
    ]


def test_read_only_required_field_does_not_affect_requests():
    candidate = obj(["id"], id={"type": "string", "readOnly": True})
    assert summary(doc(body(obj())), doc(body(candidate))) == []


@pytest.mark.parametrize("bad", [None, [], "{}"])
def test_non_dict_documents_raise_type_error(bad):
    with pytest.raises(TypeError, match="candidate must be a dict"):
        compare_openapi({}, bad)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"paths": []}, "paths must be an object"),
        (doc({"parameters": {}}), "parameters must be an array"),
        (doc({"parameters": [{"name": "q"}]}), "string 'name' and 'in'"),
        (doc(body({"$ref": "other.json#/A"})), "only local"),
        (doc(body({"$ref": "#/components/schemas/Missing"})), "unresolved"),
        (doc({"requestBody": {"$ref": "#/x"}}, x={"$ref": "#/x"}), "circular"),
    ],
)
def test_malformed_documents_raise_value_error(spec, message):
    with pytest.raises(ValueError, match=message):
        compare_openapi(spec, spec)
