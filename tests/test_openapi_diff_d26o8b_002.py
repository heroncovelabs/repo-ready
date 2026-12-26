import copy
import json
import unittest

import pytest

from repo_ready.openapi_diff_d26o8b_002 import (
    HTTP_METHODS,
    ApiChange,
    OpenApiDiff,
    compare_openapi,
)

JSON = "application/json"
BODY = "/requestBody/content/application~1json/schema"
REPLY = "/responses/200/content/application~1json/schema"


def _spec(paths, version="3.0.3", **extra):
    return {"openapi": version, "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _operation(operation, version="3.0.3", **extra):
    return _spec({"/a": {"post": operation}}, version, **extra)


def _content(schema):
    return {"content": {JSON: {"schema": schema}}}


def _object(required=(), **properties):
    return {"type": "object", "required": list(required), "properties": properties}


def _brief(diff):
    return [(c.location, c.kind, c.breaking) for c in diff.changes]


def _request(old, new, version="3.0.3", **extra):
    """Diff two request schemas as (location below the schema, kind, breaking)."""
    diff = compare_openapi(
        *(_operation({"requestBody": _content(s)}, version, **extra) for s in (old, new))
    )
    return [(loc.removeprefix(BODY), kind, breaking) for loc, kind, breaking in _brief(diff)]


def _response(old, new, version="3.0.3", **extra):
    """Diff two response schemas as (location below the schema, kind, breaking)."""
    diff = compare_openapi(
        *(_operation({"responses": {"200": _content(s)}}, version, **extra) for s in (old, new))
    )
    return [(loc.removeprefix(REPLY), kind, breaking) for loc, kind, breaking in _brief(diff)]


def _parameters(old, new):
    return _brief(compare_openapi(_operation({"parameters": old}), _operation({"parameters": new})))


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class TestEndpoints(unittest.TestCase):
    def test_identical_and_empty_documents(self) -> None:
        spec = _operation({"requestBody": _content(_object(["n"], n=STRING))})
        for document in (spec, _spec({}), {"openapi": "3.1.0"}):
            diff = compare_openapi(document, copy.deepcopy(document))
            self.assertEqual(diff, OpenApiDiff(()))
            self.assertIs(diff.has_breaking_changes, False)

    def test_removed_path_reports_each_endpoint(self) -> None:
        base = _spec({"/a": {"get": {}, "post": {}}, "/b": {"get": {}}})
        diff = compare_openapi(base, _spec({"/b": {"get": {}}}))
        self.assertEqual(
            diff.changes,
            (
                ApiChange("/a", "get", "", "endpoint_removed", True, "GET /a was removed"),
                ApiChange("/a", "post", "", "endpoint_removed", True, "POST /a was removed"),
            ),
        )
        self.assertIs(diff.has_breaking_changes, True)

    def test_removed_method_of_kept_path(self) -> None:
        diff = compare_openapi(_spec({"/a": {"get": {}, "put": {}}}), _spec({"/a": {"get": {}}}))
        self.assertEqual([(c.method, c.kind) for c in diff.changes], [("put", "endpoint_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_every_method_is_compared(self) -> None:
        base = _spec({"/a": {method: {} for method in reversed(HTTP_METHODS)}})
        diff = compare_openapi(base, _spec({}))
        self.assertEqual(tuple(c.method for c in diff.changes), HTTP_METHODS)

    def test_added_endpoints_are_not_breaking(self) -> None:
        diff = compare_openapi(_spec({"/a": {}}), _spec({"/a": {"get": {}}, "/é": {"get": {}}}))
        self.assertEqual(
            [(c.path, c.kind, c.breaking) for c in diff.changes],
            [("/a", "endpoint_added", False), ("/é", "endpoint_added", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_extensions_and_other_path_item_keys_are_ignored(self) -> None:
        base = _spec({"x-note": 1, "/a": {"summary": "s", "x-y": 2}})
        self.assertEqual(compare_openapi(base, _spec({})).changes, ())

    def test_path_item_reference(self) -> None:
        base = _spec({"/a": {"$ref": "#/x-items/0"}}, **{"x-items": [{"get": {}}]})
        self.assertTrue(compare_openapi(base, _spec({"/a": {}})).has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_parameters(self) -> None:
        new = [{"name": "q", "in": "query", "required": True}, {"name": "s", "in": "cookie"}]
        self.assertEqual(
            _parameters([], new),
            [
                ("/parameters/cookie/s", "optional_parameter_added", False),
                ("/parameters/query/q", "required_parameter_added", True),
            ],
        )

    def test_required_flag_changes_and_removal(self) -> None:
        optional = [{"name": "q", "in": "query"}]
        required = [{"name": "q", "in": "query", "required": True}]
        place = "/parameters/query/q"
        self.assertEqual(
            _parameters(optional, required), [(place, "parameter_became_required", True)]
        )
        self.assertEqual(
            _parameters(required, optional), [(place, "parameter_became_optional", False)]
        )
        self.assertEqual(_parameters(required, []), [(place, "parameter_removed", False)])

    def test_same_name_in_two_locations(self) -> None:
        query = {"name": "id", "in": "query"}
        header = {"name": "id", "in": "header", "required": True}
        self.assertEqual(
            _parameters([query], [query, header]),
            [("/parameters/header/id", "required_parameter_added", True)],
        )

    def test_path_parameters_are_required(self) -> None:
        self.assertEqual(
            _parameters([], [{"name": "id", "in": "path"}]),
            [("/parameters/path/id", "required_parameter_added", True)],
        )

    def test_header_names_ignore_case(self) -> None:
        old, new = {"name": "X-Id", "in": "header"}, {"name": "x-id", "in": "header"}
        self.assertEqual(_parameters([old], [new]), [])

    def test_operation_overrides_path_level_parameter(self) -> None:
        shared = {"name": "q", "in": "query"}
        base = _spec({"/a": {"parameters": [shared], "get": {}}})
        candidate = _spec(
            {"/a": {"parameters": [shared], "get": {"parameters": [{**shared, "required": True}]}}}
        )
        self.assertEqual(
            _brief(compare_openapi(base, candidate)),
            [("/parameters/query/q", "parameter_became_required", True)],
        )

    def test_parameter_schema_and_content(self) -> None:
        old = {"name": "q", "in": "query", "schema": {"enum": ["a", "b"]}}
        self.assertEqual(
            _parameters([old], [{**old, "schema": {"enum": ["a"]}}]),
            [("/parameters/query/q/schema", "enum_narrowed", True)],
        )
        old, new = ({"name": "q", "in": "query", **_content(s)} for s in (STRING, INTEGER))
        self.assertEqual(
            _parameters([old], [new]),
            [("/parameters/query/q/content/application~1json/schema", "type_changed", True)],
        )

    def test_referenced_parameter(self) -> None:
        def spec(required):
            limit = {"name": "limit", "in": "query", "required": required}
            return _operation(
                {"parameters": [{"$ref": "#/components/parameters/a~1b%20c"}]},
                components={"parameters": {"a/b c": limit}},
            )

        self.assertTrue(compare_openapi(spec(False), spec(True)).has_breaking_changes)


class TestRequestBody(unittest.TestCase):
    def _diff(self, old, new):
        return _brief(compare_openapi(_operation(old), _operation(new)))

    def test_body_presence(self) -> None:
        optional, required = {"requestBody": {}}, {"requestBody": {"required": True}}
        cases = [
            ({}, optional, "optional_body_added", False),
            ({}, required, "required_body_added", True),
            (optional, {}, "body_removed", True),
            (optional, required, "body_became_required", True),
            (required, optional, "body_became_optional", False),
        ]
        for old, new, kind, breaking in cases:
            with self.subTest(kind=kind):
                self.assertEqual(self._diff(old, new), [("/requestBody", kind, breaking)])

    def test_media_types(self) -> None:
        old, new = {"requestBody": {"content": {JSON: {}}}}, {"requestBody": {"content": {"a/b": {}}}}
        self.assertEqual(
            self._diff(old, new),
            [
                ("/requestBody/content/application~1json", "media_type_removed", True),
                ("/requestBody/content/a~1b", "media_type_added", False),
            ],
        )

    def test_additive_optional_field_is_not_breaking(self) -> None:
        old, new = _object(["n"], n=STRING), _object(["n"], n=STRING, nick=STRING)
        self.assertEqual(_request(old, new), [("/properties/nick", "property_added", False)])

    def test_new_required_field_is_breaking(self) -> None:
        self.assertEqual(
            _request(_object(n=STRING), _object(["age"], n=STRING, age=INTEGER)),
            [("/properties/age", "required_property_added", True)],
        )

    def test_required_flag_changes(self) -> None:
        optional, required = _object(n=STRING), _object(["n"], n=STRING)
        self.assertEqual(
            _request(optional, required), [("/properties/n", "property_became_required", True)]
        )
        self.assertEqual(
            _request(required, optional), [("/properties/n", "property_became_optional", False)]
        )

    def test_required_name_without_declaration(self) -> None:
        self.assertEqual(
            _request(_object(), _object(["n"])),
            [("/properties/n", "property_became_required", True)],
        )
        self.assertEqual(
            _request(_object(n=STRING), _object(["n"])),
            [
                ("/properties/n", "property_became_required", True),
                ("/properties/n", "property_removed", False),
            ],
        )

    def test_removed_field_breaks_only_closed_schemas(self) -> None:
        old, new = _object(n=STRING), _object()
        self.assertEqual(_request(old, new), [("/properties/n", "property_removed", False)])
        closed = {"additionalProperties": False}
        self.assertEqual(
            _request({**old, **closed}, {**new, **closed}),
            [("/properties/n", "property_removed", True)],
        )

    def test_read_only_fields_are_ignored(self) -> None:
        read_only = {**STRING, "readOnly": True}
        self.assertEqual(_request(_object(), _object(["id"], id=read_only)), [])


class TestResponses(unittest.TestCase):
    def test_status_codes(self) -> None:
        old = {"responses": {"200": {}, "404": {}, "x-note": 1}}
        new = {"responses": {"200": {}, "5XX": {}, "default": {}}}
        self.assertEqual(
            _brief(compare_openapi(_operation(old), _operation(new))),
            [
                ("/responses/404", "status_removed", True),
                ("/responses/5XX", "status_added", False),
                ("/responses/default", "status_added", False),
            ],
        )

    def test_integer_status_code_equals_text(self) -> None:
        old, new = {"responses": {200: {}}}, {"responses": {"200": {}}}
        self.assertEqual(compare_openapi(_operation(old), _operation(new)).changes, ())

    def test_removed_property_is_breaking(self) -> None:
        self.assertEqual(
            _response(_object(id=INTEGER, n=STRING), _object(id=INTEGER)),
            [("/properties/n", "property_removed", True)],
        )

    def test_added_properties_are_not_breaking(self) -> None:
        self.assertEqual(
            _response(_object(), _object(["a"], a=STRING, b=STRING)),
            [
                ("/properties/a", "property_added", False),
                ("/properties/b", "property_added", False),
            ],
        )

    def test_required_flag_changes(self) -> None:
        optional, required = _object(n=STRING), _object(["n"], n=STRING)
        self.assertEqual(
            _response(optional, required), [("/properties/n", "property_became_required", False)]
        )
        self.assertEqual(
            _response(required, optional), [("/properties/n", "property_became_optional", True)]
        )

    def test_property_becoming_write_only_is_removed(self) -> None:
        self.assertEqual(
            _response(_object(["p"], p=STRING), _object(["p"], p={**STRING, "writeOnly": True})),
            [("/properties/p", "property_removed", True)],
        )

    def test_removed_media_type(self) -> None:
        old, new = {"responses": {"200": _content({})}}, {"responses": {"200": {}}}
        self.assertEqual(
            _brief(compare_openapi(_operation(old), _operation(new))),
            [("/responses/200/content/application~1json", "media_type_removed", True)],
        )


class TestSchemaKeywords(unittest.TestCase):
    def test_enum_changes(self) -> None:
        small, large = {"enum": ["a"]}, {"enum": ["a", "ü"]}
        for old, new, kind, in_request, in_response in [
            (large, small, "enum_narrowed", True, True),
            (small, large, "enum_widened", False, True),
            ({}, small, "enum_narrowed", True, True),
            (small, {}, "enum_widened", False, True),
        ]:
            with self.subTest(old=old, new=new):
                self.assertEqual(_request(old, new), [("", kind, in_request)])
                self.assertEqual(_response(old, new), [("", kind, in_response)])

    def test_enum_replacement_message(self) -> None:
        old, new = ({"requestBody": _content({"enum": e})} for e in (["b", "ü", "a"], ["c", "b"]))
        self.assertEqual(
            [c.message for c in compare_openapi(_operation(old), _operation(new)).changes],
            ['enum values removed: "a", "ü"', 'enum values added: "c"'],
        )

    def test_enum_values_compare_as_json(self) -> None:
        self.assertEqual(_request({"enum": [1, 10**30]}, {"enum": [10**30, 1.0]}), [])
        self.assertEqual(
            _request({"enum": [1]}, {"enum": [True]}),
            [("", "enum_narrowed", True), ("", "enum_widened", False)],
        )

    def test_type_changes(self) -> None:
        number = {"type": "number"}
        for old, new, in_request, in_response in [
            (STRING, INTEGER, True, True),
            (INTEGER, number, False, True),
            (number, INTEGER, True, False),
            ({}, STRING, True, False),
            (STRING, {**STRING, "nullable": True}, False, True),
        ]:
            with self.subTest(old=old, new=new):
                self.assertEqual(_request(old, new), [("", "type_changed", in_request)])
                self.assertEqual(_response(old, new), [("", "type_changed", in_response)])

    def test_type_lists_in_31(self) -> None:
        old, new = {"type": ["string", "null"]}, {"type": ["null", "string"]}
        self.assertEqual(_request(old, new, "3.1.0"), [])
        self.assertEqual(_request(old, STRING, "3.1.0"), [("", "type_changed", True)])
        self.assertEqual(
            _request({"type": ["number", "integer"]}, {"type": "number"}, "3.1.0"), []
        )

    def test_unrelated_types_hide_nested_changes(self) -> None:
        self.assertEqual(_request(STRING, _object(["n"], n=STRING)), [("", "type_changed", True)])

    def test_implied_object_and_array_types(self) -> None:
        self.assertEqual(_request({"properties": {"n": {}}}, _object(n={})), [])
        self.assertEqual(_request({"items": {}}, {"type": "array", "items": {}}), [])

    def test_additional_properties(self) -> None:
        opened, closed = {"type": "object"}, {"type": "object", "additionalProperties": False}
        self.assertEqual(_request(opened, closed), [("", "extra_properties_denied", True)])
        self.assertEqual(_response(opened, closed), [("", "extra_properties_denied", False)])
        self.assertEqual(_request(closed, opened), [("", "extra_properties_allowed", False)])
        old, new = ({"type": "object", "additionalProperties": s} for s in (STRING, INTEGER))
        self.assertEqual(_request(old, new), [("/additionalProperties", "type_changed", True)])

    def test_boolean_schemas(self) -> None:
        self.assertEqual(_request(True, {}, "3.1.0"), [])
        self.assertEqual(_request(True, False, "3.1.0"), [("", "enum_narrowed", True)])


class TestNestedSchemas(unittest.TestCase):
    def test_nested_objects_and_arrays(self) -> None:
        def order(line, city):
            address = _object(city=city)
            return _object(lines={"type": "array", "items": line}, address=address)

        old = order(_object(sku=STRING, qty=INTEGER), {"enum": ["Oslo", "Rome"]})
        new = order(_object(["unit"], sku=STRING, unit=STRING), {"enum": ["Rome"]})
        self.assertEqual(
            _request(old, new),
            [
                ("/properties/address/properties/city", "enum_narrowed", True),
                ("/properties/lines/items/properties/qty", "property_removed", False),
                ("/properties/lines/items/properties/unit", "required_property_added", True),
            ],
        )
        self.assertEqual(
            _response(old, new),
            [
                ("/properties/address/properties/city", "enum_narrowed", True),
                ("/properties/lines/items/properties/qty", "property_removed", True),
                ("/properties/lines/items/properties/unit", "property_added", False),
            ],
        )

    def test_nested_optional_addition_is_not_breaking(self) -> None:
        old, new = _object(a=_object()), _object(a=_object(b=STRING))
        self.assertEqual(
            _request(old, new), [("/properties/a/properties/b", "property_added", False)]
        )

    def test_reference_equals_inline_schema(self) -> None:
        self.assertEqual(
            _request(
                {"$ref": "#/components/schemas/User"},
                _object(n=STRING),
                components={"schemas": {"User": _object(n=STRING)}},
            ),
            [],
        )

    def test_all_of_is_merged(self) -> None:
        split = {"allOf": [_object(["a"], a=STRING), {"properties": {"b": {"enum": ["x", "y"]}}}]}
        self.assertEqual(_request(split, _object(["a"], a=STRING, b={"enum": ["y", "x"]})), [])
        overlap = {"allOf": [split, _object(b={"enum": ["y", "z"]})]}
        self.assertEqual(
            _response(split, overlap), [("/properties/b", "enum_narrowed", True)]
        )
        numbers = {"allOf": [{"type": "number"}, INTEGER]}
        self.assertEqual(_request(numbers, INTEGER), [])

    def test_reference_siblings_depend_on_version(self) -> None:
        old = {"$ref": "#/components/schemas/S"}
        new = {**old, "enum": ["a"]}
        extra = {"components": {"schemas": {"S": STRING}}}
        self.assertEqual(_request(old, new, "3.0.3", **extra), [])
        self.assertEqual(
            _request(old, new, "3.1.0", **extra), [("", "enum_narrowed", True)]
        )

    def test_recursive_schema(self) -> None:
        def spec(version, **properties):
            ref = {"$ref": "#/components/schemas/Node", "description": "child"}
            node = _object(children={"type": "array", "items": ref}, **properties)
            node["allOf"] = [ref]
            return _operation(
                {"responses": {"200": _content(ref)}}, version, components={"schemas": {"Node": node}}
            )

        for version in ("3.0.3", "3.1.0"):
            with self.subTest(version=version):
                diff = compare_openapi(spec(version, n=STRING), spec(version))
                self.assertEqual(
                    _brief(diff), [(f"{REPLY}/properties/n", "property_removed", True)]
                )

    def test_property_names_are_escaped(self) -> None:
        self.assertEqual(
            _response(_object(**{"a/b~c": STRING}), _object()),
            [("/properties/a~1b~0c", "property_removed", True)],
        )


class TestDeterminism(unittest.TestCase):
    BASE = _spec(
        {
            "/b": {"post": {"responses": {"200": {}, "404": {}}}, "get": {}},
            "/a": {"get": {"parameters": [{"name": "z", "in": "query"}]}},
        }
    )
    CANDIDATE = _spec(
        {
            "/a": {"get": {"parameters": [{"name": "y", "in": "query", "required": True}]}},
            "/b": {"post": {"responses": {"201": {}}}},
            "/c": {"get": {}},
        }
    )

    def test_changes_are_sorted_regardless_of_key_order(self) -> None:
        def reverse(node):
            if isinstance(node, dict):
                return {key: reverse(node[key]) for key in reversed(node)}
            return node

        diff = compare_openapi(self.BASE, self.CANDIDATE)
        self.assertEqual(
            [(c.path, c.method, c.location, c.kind) for c in diff.changes],
            [
                ("/a", "get", "/parameters/query/y", "required_parameter_added"),
                ("/a", "get", "/parameters/query/z", "parameter_removed"),
                ("/b", "get", "", "endpoint_removed"),
                ("/b", "post", "/responses/200", "status_removed"),
                ("/b", "post", "/responses/201", "status_added"),
                ("/b", "post", "/responses/404", "status_removed"),
                ("/c", "get", "", "endpoint_added"),
            ],
        )
        self.assertEqual(compare_openapi(reverse(self.BASE), reverse(self.CANDIDATE)), diff)

    def test_inputs_are_not_modified(self) -> None:
        base, candidate = copy.deepcopy(self.BASE), copy.deepcopy(self.CANDIDATE)
        compare_openapi(base, candidate)
        self.assertEqual((base, candidate), (self.BASE, self.CANDIDATE))

    def test_to_dict_is_json_serializable(self) -> None:
        diff = compare_openapi(_spec({"/a": {"get": {}}}), _spec({}))
        expected = {
            "has_breaking_changes": True,
            "changes": [
                {
                    "path": "/a",
                    "method": "get",
                    "location": "",
                    "kind": "endpoint_removed",
                    "breaking": True,
                    "message": "GET /a was removed",
                }
            ],
        }
        self.assertEqual(json.loads(json.dumps(diff.to_dict())), expected)


class TestInvalidInput(unittest.TestCase):
    def test_document_must_be_a_mapping(self) -> None:
        with pytest.raises(TypeError, match="base must be a mapping, got NoneType"):
            compare_openapi(None, _spec({}))
        with pytest.raises(TypeError, match="candidate must be a mapping, got str"):
            compare_openapi(_spec({}), "{}")

    def test_version_must_be_3x(self) -> None:
        for document in ({}, {"openapi": 3.0}, {"openapi": "2.0"}, {"swagger": "2.0"}):
            with self.subTest(document=document):
                with pytest.raises(ValueError, match="'openapi' must be a 3.x version"):
                    compare_openapi(document, _spec({}))

    def test_malformed_paths(self) -> None:
        for paths, message in [
            ([], "'paths' must be an object, got list"),
            ({"a": {}}, "path 'a' must be a string starting with '/'"),
            ({1: {}}, "path 1 must be a string"),
            ({"/a": None}, "path item '/a' must be an object"),
            ({"/a": {"get": []}}, "operation GET /a must be an object"),
        ]:
            with self.subTest(paths=paths):
                with pytest.raises(ValueError, match=message):
                    compare_openapi(_spec(paths), _spec({}))

    def test_malformed_operations(self) -> None:
        query = {"name": "q", "in": "query"}
        for operation, message in [
            ({"parameters": {}}, "'parameters' must be an array"),
            ({"parameters": [1]}, "parameter must be an object"),
            ({"parameters": [{"in": "query"}]}, "'name' must be a non-empty string"),
            ({"parameters": [{"name": "", "in": "query"}]}, "'name' must be a non-empty string"),
            ({"parameters": [{"name": "q", "in": "body"}]}, "'in' must be one of"),
            ({"parameters": [query, query]}, "'q' is declared twice in query"),
            ({"parameters": [{**query, "required": "yes"}]}, "'required' must be a boolean"),
            ({"requestBody": []}, "'requestBody' must be an object"),
            ({"requestBody": {"required": 1}}, "'required' must be a boolean"),
            ({"requestBody": {"content": []}}, "'content' must be an object"),
            ({"requestBody": {"content": {JSON: 1}}}, "media type 'application/json' must be"),
            ({"requestBody": {"content": {1: {}}}}, "media type 1 must be a string"),
            ({"responses": []}, "'responses' must be an object"),
            ({"responses": {"600": {}}}, "invalid response status code '600'"),
            ({"responses": {"200": {}, 200: {}}}, "200 is declared twice"),
            ({"responses": {"200": 1}}, "response 200 must be an object"),
        ]:
            with self.subTest(operation=operation):
                with pytest.raises(ValueError, match=message):
                    compare_openapi(_operation(operation), _operation(operation))

    def test_malformed_schemas(self) -> None:
        for schema, message in [
            ([], "schema must be an object, got list"),
            ({"type": "text"}, "invalid type 'text'"),
            ({"type": [None]}, "invalid type None"),
            ({"enum": "a"}, "'enum' must be an array"),
            ({"enum": [{1, 2}]}, "is not valid JSON"),
            ({"properties": []}, "'properties' must be an object"),
            ({"properties": {1: {}}}, "property name 1 must be a string"),
            ({"required": True}, "'required' must be an array"),
            ({"required": [1]}, "'required' must list strings, got 1"),
            ({"allOf": {}}, "'allOf' must be an array"),
            ({"items": 1}, "schema must be an object, got int"),
            ({"additionalProperties": 1}, "schema must be an object, got int"),
        ]:
            with self.subTest(schema=schema):
                with pytest.raises(ValueError, match=message):
                    _request(schema, schema)

    def test_bad_references(self) -> None:
        loop = {"components": {"schemas": {"A": {"$ref": "#/components/schemas/A"}}}}
        for ref, message in [
            ("other.yaml#/A", "only local \\$ref pointers"),
            (1, "only local \\$ref pointers"),
            ("#/components/schemas/B", "unresolved \\$ref"),
            ("#/paths/~1a/9", "unresolved \\$ref"),
            ("#/components/schemas/A", "circular \\$ref"),
        ]:
            with self.subTest(ref=ref):
                with pytest.raises(ValueError, match=message):
                    _request({"$ref": ref}, {}, **loop)


if __name__ == "__main__":
    unittest.main()
