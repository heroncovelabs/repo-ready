import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6b_189 import ApiChange, compare_openapi

BODY = "#/requestBody/content/application~1json/schema"
OK = "#/responses/200/content/application~1json/schema"


def _spec(paths, **schemas):
    return {"openapi": "3.0.3", "paths": paths, "components": {"schemas": schemas}}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _request(schema, **schemas):
    return _spec({"/a": {"post": {"requestBody": _json(schema)}}}, **schemas)


def _response(schema, **schemas):
    return _spec({"/a": {"get": {"responses": {"200": _json(schema)}}}}, **schemas)


def _parameters(*parameters):
    return _spec({"/a": {"get": {"parameters": list(parameters)}}})


def _object(required=(), **properties):
    return {"type": "object", "required": list(required), "properties": properties}


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class DiffTestCase(unittest.TestCase):
    def assert_changes(self, base, candidate, expected) -> None:
        """Check ``(kind, location, breaking)`` of every change and the verdict."""
        diff = compare_openapi(base, candidate)
        self.assertEqual([(c.kind, c.location, c.breaking) for c in diff.changes], expected)
        self.assertIs(diff.has_breaking_changes, any(breaking for _, _, breaking in expected))


class TestEndpoints(DiffTestCase):
    def test_identical_and_empty_documents(self) -> None:
        spec = _request(_object(["a"], a=STRING))
        self.assert_changes(spec, copy.deepcopy(spec), [])
        self.assert_changes({}, {}, [])

    def test_removed_and_added_path(self) -> None:
        one, two = _spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}}, "/b": {"get": {}}})
        self.assert_changes(two, one, [("path_removed", "#", True)])
        self.assert_changes(one, two, [("path_added", "#", False)])

    def test_removed_and_added_method(self) -> None:
        one, two = _spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "delete": {}}})
        self.assertEqual(
            compare_openapi(two, one).changes,
            (ApiChange("operation_removed", "/a", "delete", "#", True,
                       "DELETE /a: operation was removed"),),
        )
        self.assert_changes(one, two, [("operation_added", "#", False)])

    def test_extensions_are_ignored(self) -> None:
        self.assert_changes(_spec({"x-meta": 1, "/a": {"x-op": {}}}), _spec({"/a": {}}), [])


class TestParameters(DiffTestCase):
    LIMIT = {"name": "limit", "in": "query", "schema": INTEGER}
    REQUIRED = {**LIMIT, "required": True}
    AT = "#/parameters/query/limit"

    def test_added(self) -> None:
        self.assert_changes(
            _parameters(), _parameters(self.REQUIRED), [("parameter_added", self.AT, True)]
        )
        self.assert_changes(
            _parameters(), _parameters(self.LIMIT), [("parameter_added", self.AT, False)]
        )

    def test_required_flag_changes(self) -> None:
        optional, required = _parameters(self.LIMIT), _parameters(self.REQUIRED)
        self.assert_changes(optional, required, [("parameter_became_required", self.AT, True)])
        self.assert_changes(required, optional, [("parameter_became_optional", self.AT, False)])

    def test_removed(self) -> None:
        self.assert_changes(
            _parameters(self.REQUIRED), _parameters(), [("parameter_removed", self.AT, False)]
        )

    def test_path_level_parameters_are_inherited_and_overridden(self) -> None:
        inherited = _spec({"/a": {"parameters": [self.REQUIRED], "get": {}}})
        self.assert_changes(_parameters(self.REQUIRED), inherited, [])
        overridden = copy.deepcopy(inherited)
        overridden["paths"]["/a"]["get"]["parameters"] = [self.LIMIT]
        self.assert_changes(_parameters(self.LIMIT), overridden, [])

    def test_path_parameters_are_always_required(self) -> None:
        self.assert_changes(
            _parameters(),
            _parameters({"name": "id", "in": "path"}),
            [("parameter_added", "#/parameters/path/id", True)],
        )

    def test_header_names_are_case_insensitive(self) -> None:
        self.assert_changes(
            _parameters({"name": "X-Id", "in": "header"}),
            _parameters({"name": "x-id", "in": "header"}),
            [],
        )

    def test_narrowed_parameter_enum(self) -> None:
        wide = _parameters({"name": "s", "in": "query", "schema": {"enum": ["a", "b"]}})
        narrow = _parameters({"name": "s", "in": "query", "schema": {"enum": ["a"]}})
        self.assert_changes(
            wide, narrow, [("enum_narrowed", "#/parameters/query/s/schema", True)]
        )


class TestRequestBody(DiffTestCase):
    def test_body_added_removed_and_required(self) -> None:
        none = _spec({"/a": {"post": {}}})
        optional = _request(STRING)
        required = copy.deepcopy(optional)
        required["paths"]["/a"]["post"]["requestBody"]["required"] = True
        at = "#/requestBody"
        self.assert_changes(none, optional, [("request_body_added", at, False)])
        self.assert_changes(none, required, [("request_body_added", at, True)])
        self.assert_changes(optional, required, [("request_body_became_required", at, True)])
        self.assert_changes(required, optional, [("request_body_became_optional", at, False)])
        self.assert_changes(required, none, [("request_body_removed", at, False)])

    def test_additive_optional_field_is_not_breaking(self) -> None:
        self.assert_changes(
            _request(_object(["a"], a=STRING)),
            _request(_object(["a"], a=STRING, b=STRING)),
            [("property_added", f"{BODY}/properties/b", False)],
        )

    def test_newly_required_fields_are_breaking(self) -> None:
        self.assert_changes(
            _request(_object(a=STRING)),
            _request(_object(["a", "b"], a=STRING, b=STRING)),
            [
                ("property_became_required", f"{BODY}/properties/a", True),
                ("property_added", f"{BODY}/properties/b", True),
            ],
        )

    def test_field_becoming_optional_is_not_breaking(self) -> None:
        self.assert_changes(
            _request(_object(["a"], a=STRING)),
            _request(_object(a=STRING)),
            [("property_became_optional", f"{BODY}/properties/a", False)],
        )

    def test_removed_field_breaks_only_closed_schemas(self) -> None:
        base = _request(_object(a=STRING))
        at = f"{BODY}/properties/a"
        self.assert_changes(base, _request(_object()), [("property_removed", at, False)])
        closed = {**_object(), "additionalProperties": False}
        self.assert_changes(base, _request(closed), [("property_removed", at, True)])

    def test_enum_changes(self) -> None:
        narrow, wide = _request({"enum": ["a"]}), _request({"enum": ["a", "b"]})
        self.assert_changes(wide, narrow, [("enum_narrowed", BODY, True)])
        self.assert_changes(narrow, wide, [("enum_widened", BODY, False)])
        self.assert_changes(_request({}), narrow, [("enum_narrowed", BODY, True)])
        self.assert_changes(narrow, _request({"enum": ["a"], "title": "t"}), [])

    def test_type_changes(self) -> None:
        integer, number = _request(INTEGER), _request({"type": "number"})
        self.assert_changes(integer, number, [("type_widened", BODY, False)])
        self.assert_changes(number, integer, [("type_narrowed", BODY, True)])
        nullable = _request({**INTEGER, "nullable": True})
        self.assert_changes(nullable, integer, [("type_narrowed", BODY, True)])
        self.assert_changes(nullable, _request({"type": ["integer", "null"]}), [])

    def test_read_only_field_is_not_required_in_requests(self) -> None:
        self.assert_changes(
            _request(_object()),
            _request(_object(["id"], id={**STRING, "readOnly": True})),
            [],
        )


class TestResponses(DiffTestCase):
    def test_status_codes(self) -> None:
        one = _spec({"/a": {"get": {"responses": {"200": {}}}}})
        two = _spec({"/a": {"get": {"responses": {200: {}, 404: {}}}}})
        self.assert_changes(two, one, [("response_removed", "#/responses/404", True)])
        self.assert_changes(one, two, [("response_added", "#/responses/404", False)])

    def test_media_types(self) -> None:
        empty = _spec({"/a": {"get": {"responses": {"200": {}}}}})
        at = "#/responses/200/content/application~1json"
        self.assert_changes(_response(STRING), empty, [("media_type_removed", at, True)])
        self.assert_changes(empty, _response(STRING), [("media_type_added", at, False)])

    def test_removed_property_is_breaking_and_added_is_not(self) -> None:
        one, two = _response(_object(a=STRING)), _response(_object(a=STRING, b=STRING))
        at = f"{OK}/properties/b"
        self.assert_changes(two, one, [("property_removed", at, True)])
        self.assert_changes(one, two, [("property_added", at, False)])

    def test_write_only_property_is_ignored_in_responses(self) -> None:
        self.assert_changes(
            _response(_object(["pw"], pw={**STRING, "writeOnly": True})),
            _response(_object()),
            [],
        )

    def test_removed_property_left_in_required_list(self) -> None:
        self.assert_changes(
            _response(_object(["a"], a=STRING)),
            _response(_object(["a"])),
            [("property_removed", f"{OK}/properties/a", True)],
        )

    def test_required_flag_changes(self) -> None:
        optional, required = _response(_object(a=STRING)), _response(_object(["a"], a=STRING))
        at = f"{OK}/properties/a"
        self.assert_changes(required, optional, [("property_became_optional", at, True)])
        self.assert_changes(optional, required, [("property_became_required", at, False)])

    def test_enum_and_type_changes(self) -> None:
        narrow, wide = _response({"enum": ["a"]}), _response({"enum": ["a", "b"]})
        self.assert_changes(wide, narrow, [("enum_narrowed", OK, True)])
        self.assert_changes(narrow, wide, [("enum_widened", OK, True)])
        integer, number = _response(INTEGER), _response({"type": "number"})
        self.assert_changes(integer, number, [("type_widened", OK, True)])
        self.assert_changes(number, integer, [("type_narrowed", OK, False)])


class TestNestedSchemas(DiffTestCase):
    def test_nested_objects_arrays_and_maps(self) -> None:
        def nest(leaf):
            return _object(
                user=_object(address=leaf),
                rows={"type": "array", "items": leaf},
                index={"type": "object", "additionalProperties": leaf},
            )

        old, new = _object(zip=STRING), _object(["zip"], zip=STRING, city=STRING)
        places = (
            "/properties/index/additionalProperties",
            "/properties/rows/items",
            "/properties/user/properties/address",
        )
        self.assert_changes(
            _request(nest(old)),
            _request(nest(new)),
            [
                change
                for place in places
                for change in (
                    ("property_added", f"{BODY}{place}/properties/city", False),
                    ("property_became_required", f"{BODY}{place}/properties/zip", True),
                )
            ],
        )
        self.assert_changes(
            _response(nest(old)),
            _response(nest(_object())),
            [("property_removed", f"{OK}{place}/properties/zip", True) for place in places],
        )

    def test_change_behind_ref(self) -> None:
        ref = {"$ref": "#/components/schemas/User"}
        self.assert_changes(
            _response(ref, User=_object(a=STRING)),
            _response(ref, User=_object()),
            [("property_removed", f"{OK}/properties/a", True)],
        )

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        self.assert_changes(
            _response(ref, Node=_object(next=ref, name=STRING)),
            _response(ref, Node=_object(next=ref)),
            [("property_removed", f"{OK}/properties/name", True)],
        )

    def test_all_of_is_merged(self) -> None:
        split = {"allOf": [
            {"$ref": "#/components/schemas/Base"},
            {"required": ["b"], "properties": {"b": STRING}},
        ]}
        base = _request(_object(["b"], a=STRING, b=STRING))
        self.assert_changes(base, _request(split, Base=_object(a=STRING)), [])
        self.assert_changes(
            base,
            _request(split, Base=_object(["a"], a=STRING)),
            [("property_became_required", f"{BODY}/properties/a", True)],
        )


class TestResult(DiffTestCase):
    def test_sorted_regardless_of_declaration_order(self) -> None:
        def reverse(node):
            if isinstance(node, dict):
                return {key: reverse(value) for key, value in reversed(list(node.items()))}
            return node

        base = _spec({
            "/b": {"post": {}, "get": {}},
            "/a": {
                "delete": {},
                "get": {"responses": {"404": {}, "200": _json({"enum": ["y", "x"]})}},
            },
        })
        candidate = _spec({
            "/c": {"get": {}},
            "/a": {"get": {"responses": {"200": _json({"enum": ["z", "x"]})}}},
        })
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in diff.changes],
            [
                ("/a", "get", "enum_narrowed"),
                ("/a", "get", "enum_widened"),
                ("/a", "get", "response_removed"),
                ("/a", "delete", "operation_removed"),
                ("/b", None, "path_removed"),
                ("/c", None, "path_added"),
            ],
        )
        self.assertEqual(compare_openapi(reverse(base), reverse(candidate)), diff)

    def test_to_dict_is_json_serializable(self) -> None:
        diff = compare_openapi(_spec({"/a": {}}), _spec({}))
        self.assertEqual(json.loads(json.dumps(diff.to_dict())), {
            "has_breaking_changes": True,
            "changes": [{
                "kind": "path_removed", "path": "/a", "method": None, "location": "#",
                "breaking": True, "message": "/a: path was removed",
            }],
        })

    def test_inputs_are_not_mutated(self) -> None:
        base = _request(_object(["a"], a=STRING))
        candidate = _request({"allOf": [_object(a=STRING), _object(["b"], b=STRING)]})
        before = copy.deepcopy((base, candidate))
        compare_openapi(base, candidate)
        self.assertEqual((base, candidate), before)

    def test_invalid_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        loop = {"$ref": "#/components/schemas/Loop"}
        for bad in (
            {"swagger": "2.0"},
            {"paths": []},
            {"paths": {"/a": {"post": []}}},
            {"paths": {"/a": {"post": {"parameters": [{"name": "x"}]}}}},
            _request("nope"),
            _request({"type": 5}),
            _request({"type": [{}]}),
            _request({"enum": 5}),
            _request({"allOf": 5}),
            _request({"required": True}),
            _request({"properties": []}),
            _request({"$ref": "#/components/schemas/Missing"}),
            _request({"$ref": "other.json#/User"}),
            _request(loop, Loop=loop),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_openapi(_request(STRING), bad)


if __name__ == "__main__":
    unittest.main()
