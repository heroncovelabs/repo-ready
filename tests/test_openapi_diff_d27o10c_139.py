import copy
import json
import unittest

from repo_ready.openapi_diff_d27o10c_139 import (
    HTTP_METHODS,
    ApiChange,
    OpenApiDiff,
    diff_openapi,
)

JSON = "application/json"
REQUEST = f"requestBody[{JSON}]"
RESPONSE = f"responses[200][{JSON}]"


def _spec(paths: object, version: str = "3.0.3", **schemas: object) -> dict:
    return {"openapi": version, "paths": paths, "components": {"schemas": schemas}}


def _operation(operation: object, version: str = "3.0.3", **schemas: object) -> dict:
    return _spec({"/a": {"post": operation}}, version, **schemas)


def _request(schema: object, version: str = "3.0.3", **schemas: object) -> dict:
    body = {"content": {JSON: {"schema": schema}}}
    return _operation({"requestBody": body}, version, **schemas)


def _response(schema: object, version: str = "3.0.3", **schemas: object) -> dict:
    responses = {"200": {"content": {JSON: {"schema": schema}}}}
    return _operation({"responses": responses}, version, **schemas)


def _params(*parameters: object) -> dict:
    return _operation({"parameters": list(parameters)})


def _object(required: tuple[str, ...] = (), **properties: object) -> dict:
    return {"type": "object", "required": list(required), "properties": properties}


def _ref(name: str) -> dict:
    return {"$ref": f"#/components/schemas/{name}"}


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class DiffTestCase(unittest.TestCase):
    def check(self, base: dict, candidate: dict, *expected: tuple[str, str, bool]) -> None:
        """Assert the exact ``(location, kind, breaking)`` of every change."""
        diff = diff_openapi(base, candidate)
        self.assertEqual([(c.location, c.kind, c.breaking) for c in diff.changes], list(expected))
        self.assertIs(diff.has_breaking_changes, any(item[2] for item in expected))

    def check_request(self, old: object, new: object, *expected: tuple[str, str, bool]) -> None:
        located = [(REQUEST + place, kind, breaking) for place, kind, breaking in expected]
        self.check(_request(old), _request(new), *located)

    def check_response(self, old: object, new: object, *expected: tuple[str, str, bool]) -> None:
        located = [(RESPONSE + place, kind, breaking) for place, kind, breaking in expected]
        self.check(_response(old), _response(new), *located)


class TestEndpoints(DiffTestCase):
    def test_empty_and_identical_documents(self) -> None:
        self.assertEqual(diff_openapi(_spec({}), {"openapi": "3.1.0"}), OpenApiDiff((), False))
        spec = _request(_object(("a",), a=STRING))
        self.check(spec, copy.deepcopy(spec))

    def test_removed_and_added_path(self) -> None:
        diff = diff_openapi(_spec({"/old": {"get": {}}}), _spec({"/new": {"get": {}}}))
        self.assertEqual(diff.changes, (
            ApiChange("/new", "", "", "path_added", False, "path /new was added"),
            ApiChange("/old", "", "", "path_removed", True, "path /old was removed"),
        ))
        self.assertIs(diff.has_breaking_changes, True)

    def test_removed_and_added_operation_for_every_method(self) -> None:
        for method in HTTP_METHODS:
            with self.subTest(method=method):
                full, empty = _spec({"/a": {method: {}}}), _spec({"/a": {}})
                self.check(full, empty, ("", "operation_removed", True))
                self.check(empty, full, ("", "operation_added", False))

    def test_extensions_are_ignored(self) -> None:
        self.check(_spec({"x-owner": 1, "/a": {"x-b": 1}}), _spec({"/a": {}}))
        self.check(_operation({"responses": {"x-a": 1}}), _operation({}))

    def test_path_item_reference(self) -> None:
        base = {"openapi": "3.1.0", "paths": {"/a": {"$ref": "#/components/pathItems/A"}},
                "components": {"pathItems": {"A": {"get": {}}}}}
        self.check(base, _spec({"/a": {}}), ("", "operation_removed", True))


class TestParameters(DiffTestCase):
    def test_added_parameters(self) -> None:
        self.check(
            _params(),
            _params({"name": "q", "in": "query"}, {"name": "t", "in": "query", "required": True}),
            ("parameters[query:q]", "optional_parameter_added", False),
            ("parameters[query:t]", "required_parameter_added", True),
        )

    def test_requiredness_change_and_removal(self) -> None:
        optional = _params({"name": "q", "in": "query"})
        required = _params({"name": "q", "in": "query", "required": True})
        place = "parameters[query:q]"
        self.check(optional, required, (place, "parameter_became_required", True))
        self.check(required, optional, (place, "parameter_became_optional", False))
        self.check(required, _params(), (place, "parameter_removed", False))

    def test_path_parameters_are_always_required(self) -> None:
        self.check(
            _params(), _params({"name": "id", "in": "path"}),
            ("parameters[path:id]", "required_parameter_added", True),
        )

    def test_header_names_are_case_insensitive(self) -> None:
        self.check(
            _params({"name": "X-Id", "in": "header"}), _params({"name": "x-id", "in": "header"})
        )

    def test_operation_overrides_path_level_parameter(self) -> None:
        shared = [{"name": "q", "in": "query", "required": True}]
        base = _spec({"/a": {"parameters": shared, "get": {}}})
        candidate = _spec(
            {"/a": {"parameters": shared, "get": {"parameters": [{"name": "q", "in": "query"}]}}}
        )
        self.check(base, candidate, ("parameters[query:q]", "parameter_became_optional", False))

    def test_schema_and_content_of_parameters(self) -> None:
        def spec(*values: str) -> dict:
            schema = {"type": "string", "enum": list(values)}
            return _params(
                {"name": "c", "in": "query", "content": {JSON: {"schema": schema}}},
                {"name": "s", "in": "query", "schema": schema},
            )

        self.check(
            spec("a", "b"), spec("a"),
            (f"parameters[query:c][{JSON}]", "enum_narrowed", True),
            ("parameters[query:s]", "enum_narrowed", True),
        )


class TestBodiesAndResponses(DiffTestCase):
    def test_request_body_presence(self) -> None:
        none = _operation({})
        optional = _operation({"requestBody": {"content": {}}})
        required = _operation({"requestBody": {"content": {}, "required": True}})
        for old, new, kind, breaking in (
            (none, optional, "optional_request_body_added", False),
            (none, required, "required_request_body_added", True),
            (optional, required, "request_body_became_required", True),
            (required, optional, "request_body_became_optional", False),
            (optional, none, "request_body_removed", True),
        ):
            with self.subTest(kind=kind):
                self.check(old, new, ("requestBody", kind, breaking))

    def test_media_types(self) -> None:
        def spec(media: str) -> dict:
            return _operation({"requestBody": {"content": {media: {}}}})

        self.check(
            spec("text/csv"), spec(JSON),
            (REQUEST, "media_type_added", False),
            ("requestBody[text/csv]", "media_type_removed", True),
        )

    def test_status_codes(self) -> None:
        self.check(
            _operation({"responses": {"200": {}, "404": {}, "default": {}}}),
            _operation({"responses": {200: {}, "2XX": {}, "default": {}}}),
            ("responses[2XX]", "response_status_added", False),
            ("responses[404]", "response_status_removed", True),
        )

    def test_referenced_components(self) -> None:
        def spec(schema: dict) -> dict:
            document = _operation({
                "requestBody": {"$ref": "#/components/requestBodies/B"},
                "responses": {"200": {"$ref": "#/components/responses/a~1b%20c"}},
            })
            content = {"content": {JSON: {"schema": schema}}}
            document["components"] = {"requestBodies": {"B": content},
                                      "responses": {"a/b c": content}}
            return document

        self.check(
            spec(_object(x=STRING)), spec(_object()),
            (f"{REQUEST}.x", "property_removed", False),
            (f"{RESPONSE}.x", "property_removed", True),
        )


class TestProperties(DiffTestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        old, new = _object(a=STRING), _object(a=STRING, b=STRING)
        self.check_request(old, new, (".b", "optional_property_added", False))
        self.check_response(old, new, (".b", "optional_property_added", False))

    def test_new_optional_object_with_required_children_is_not_breaking(self) -> None:
        self.check_request(
            _object(), _object(b=_object(("c",), c=STRING)),
            (".b", "optional_property_added", False),
        )

    def test_new_required_field(self) -> None:
        old, new = _object(), _object(("b",), b=STRING)
        self.check_request(old, new, (".b", "required_property_added", True))
        self.check_response(old, new, (".b", "required_property_added", False))

    def test_required_name_without_a_property(self) -> None:
        self.check_request(
            _object(), _object(("b",)), (".b", "required_property_added", True)
        )

    def test_requiredness_change(self) -> None:
        optional, required = _object(a=STRING), _object(("a",), a=STRING)
        self.check_request(optional, required, (".a", "property_became_required", True))
        self.check_request(required, optional, (".a", "property_became_optional", False))
        self.check_response(optional, required, (".a", "property_became_required", False))
        self.check_response(required, optional, (".a", "property_became_optional", True))

    def test_removed_property(self) -> None:
        old, new = _object(a=STRING), _object()
        self.check_request(old, new, (".a", "property_removed", False))
        self.check_response(old, new, (".a", "property_removed", True))

    def test_removed_request_property_breaks_a_closed_schema(self) -> None:
        old = {**_object(a=STRING), "additionalProperties": False}
        new = {**_object(), "additionalProperties": False}
        self.check_request(old, new, (".a", "property_removed", True))

    def test_read_only_and_write_only(self) -> None:
        read = _object(("a",), a={"type": "string", "readOnly": True})
        write = _object(("a",), a={"type": "string", "writeOnly": True})
        self.check_request(_object(), read)
        self.check_response(write, _object())
        self.check_response(read, _object(), (".a", "property_removed", True))

    def test_nested_objects_arrays_and_maps(self) -> None:
        def schema(leaf: dict) -> dict:
            return _object(
                user=_object(tags={"type": "array", "items": leaf}),
                index={"type": "object", "additionalProperties": leaf},
            )

        old, new = schema(_object(x=STRING)), schema(_object(("y",), y=STRING))
        self.check_request(
            old, new,
            (".index{*}.x", "property_removed", False),
            (".index{*}.y", "required_property_added", True),
            (".user.tags[].x", "property_removed", False),
            (".user.tags[].y", "required_property_added", True),
        )
        self.check_response(
            old, new,
            (".index{*}.x", "property_removed", True),
            (".index{*}.y", "required_property_added", False),
            (".user.tags[].x", "property_removed", True),
            (".user.tags[].y", "required_property_added", False),
        )

    def test_additional_properties(self) -> None:
        opened, closed = _object(), {**_object(), "additionalProperties": False}
        self.check_request(opened, closed, ("", "additional_properties_forbidden", True))
        self.check_request(closed, opened, ("", "additional_properties_allowed", False))
        self.check_response(opened, closed, ("", "additional_properties_forbidden", False))
        self.check_response(closed, opened, ("", "additional_properties_allowed", False))
        self.check_request(opened, {**_object(), "additionalProperties": True})

    def test_unusual_names_are_quoted(self) -> None:
        self.check_response(
            _object(**{"a.b": STRING, "naïve": STRING, "": STRING}), _object(),
            (".naïve", "property_removed", True),
            ('[""]', "property_removed", True),
            ('["a.b"]', "property_removed", True),
        )


class TestTypesAndEnums(DiffTestCase):
    def test_enum_changes(self) -> None:
        two, one = {"enum": ["a", "b"]}, {"enum": ["a"]}
        self.check_request(two, one, ("", "enum_narrowed", True))
        self.check_response(two, one, ("", "enum_narrowed", True))
        self.check_request(one, two, ("", "enum_widened", False))
        self.check_response(one, two, ("", "enum_widened", True))

    def test_enum_replacement_message(self) -> None:
        diff = diff_openapi(_request({"enum": ["é", 1, None]}), _request({"enum": [True, 1]}))
        self.assertEqual(
            [change.message for change in diff.changes],
            ['allowed values lost "é", null', "allowed values gained true"],
        )

    def test_enum_introduced_and_dropped(self) -> None:
        limited = {"type": "string", "enum": ["a"]}
        self.check_request(STRING, limited, ("", "enum_narrowed", True))
        self.check_request(limited, STRING, ("", "enum_widened", False))

    def test_enum_order_is_irrelevant_and_const_is_an_enum(self) -> None:
        self.check_request({"enum": ["a", "b"]}, {"enum": ["b", "a"]})
        self.check_request({"enum": ["a"]}, {"const": "a"})

    def test_type_changes(self) -> None:
        number, nullable = {"type": "number"}, {"type": "string", "nullable": True}
        for narrow, wide in ((INTEGER, number), (STRING, nullable), (STRING, {})):
            with self.subTest(wide=wide):
                self.check_request(narrow, wide, ("", "type_changed", False))
                self.check_request(wide, narrow, ("", "type_changed", True))
                self.check_response(narrow, wide, ("", "type_changed", True))
                self.check_response(wide, narrow, ("", "type_changed", False))
        self.check_request(STRING, INTEGER, ("", "type_changed", True))
        self.check_response(_object(a=STRING), STRING, ("", "type_changed", True))

    def test_nullable_matches_type_array(self) -> None:
        self.check(
            _request({"type": "string", "nullable": True}),
            _request({"type": ["string", "null"]}, "3.1.0"),
        )

    def test_implied_types_match_explicit_ones(self) -> None:
        self.check_request({"properties": {"a": STRING}}, _object(a=STRING))
        self.check_request({"items": STRING}, {"type": "array", "items": STRING})

    def test_boolean_schemas(self) -> None:
        self.check_request(True, {})
        diff = diff_openapi(_request(STRING), _request(False, "3.1.0"))
        self.assertEqual(diff.changes[0].message, "type changed from string to nothing")
        self.assertIs(diff.has_breaking_changes, True)


class TestCompositionAndReferences(DiffTestCase):
    def test_all_of_is_merged(self) -> None:
        flat = _object(("a",), a=INTEGER, b=STRING)
        split = {"allOf": [_object(a={"type": "number"}), _object(b=STRING),
                           {"required": ["a"], "properties": {"a": INTEGER}}]}
        self.check_request(flat, split)
        self.check_request(split, flat)

    def test_all_of_intersects_enums(self) -> None:
        self.check_request(
            {"enum": ["a", "b"]}, {"allOf": [{"enum": ["a", "b"]}, {"enum": ["b", "c"]}]},
            ("", "enum_narrowed", True),
        )

    def test_variants(self) -> None:
        for keyword in ("oneOf", "anyOf"):
            with self.subTest(keyword=keyword):
                one, two = {keyword: [STRING]}, {keyword: [STRING, INTEGER]}
                place = f"<{keyword} 1>"
                self.check_request(two, one, (place, "variant_removed", True))
                self.check_request(one, two, (place, "variant_added", False))
                self.check_response(two, one, (place, "variant_removed", False))
                self.check_response(one, two, (place, "variant_added", True))
                self.check_request({}, one, ("", "composition_changed", True))
                self.check_response(one, {}, ("", "composition_changed", True))

    def test_referenced_variants_match_by_name(self) -> None:
        old = _response({"oneOf": [_ref("A"), _ref("B")]}, A=_object(x=STRING), B=STRING)
        new = _response({"oneOf": [_ref("B"), _ref("A")]}, A=_object(), B=STRING)
        self.check(
            old, new,
            (f"{RESPONSE}<oneOf #/components/schemas/A>.x", "property_removed", True),
        )

    def test_shared_reference_is_reported_at_each_use(self) -> None:
        schema = _object(billing=_ref("Address"), shipping=_ref("Address"))
        self.check(
            _response(schema, Address=_object(zip=STRING)), _response(schema, Address=_object()),
            (f"{RESPONSE}.billing.zip", "property_removed", True),
            (f"{RESPONSE}.shipping.zip", "property_removed", True),
        )

    def test_recursive_schema_is_reported_once(self) -> None:
        old = _object(next=_ref("Node"), value=STRING)
        self.check(
            _response(_ref("Node"), Node=old),
            _response(_ref("Node"), Node=_object(next=_ref("Node"))),
            (f"{RESPONSE}.value", "property_removed", True),
        )

    def test_large_mutually_recursive_schemas_terminate(self) -> None:
        names = [f"S{index}" for index in range(40)]
        links = {name: _ref(name) for name in names}
        old = {name: _object(**links, leaf=STRING) for name in names}
        new = {**old, "S7": _object(**links)}
        self.check(
            _response(_ref("S0"), **old), _response(_ref("S0"), **new),
            (f"{RESPONSE}.S7.leaf", "property_removed", True),
        )

    def test_reference_siblings_depend_on_the_version(self) -> None:
        schema = {**_ref("A"), "required": ["x"]}
        base = _request(_ref("A"), A=_object(x=STRING))
        self.check(base, _request(schema, A=_object(x=STRING)))
        self.check(
            base, _request(schema, "3.1.0", A=_object(x=STRING)),
            (f"{REQUEST}.x", "property_became_required", True),
        )

    def test_reference_into_an_array(self) -> None:
        pointer = {"$ref": "#/paths/~1a/post/parameters/0/schema"}
        parameter = {"name": "p", "in": "query", "schema": STRING}
        candidate = {"name": "q", "in": "query", "schema": pointer}
        self.check(
            _params(parameter, {**candidate, "schema": STRING}), _params(parameter, candidate)
        )


class TestReport(unittest.TestCase):
    def test_order_is_independent_of_key_order_and_inputs_are_kept(self) -> None:
        base = _spec({
            "/b": {"put": {}, "get": {"responses": {"500": {}, "404": {}}}},
            "/a": {"get": {}},
        })
        candidate = _spec({
            "/b": {"get": {"responses": {}, "parameters": [{"name": "z", "in": "query"}]}},
            "/c": {},
        })
        snapshot = copy.deepcopy((base, candidate))
        diff = diff_openapi(base, candidate)
        self.assertEqual((base, candidate), snapshot)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in diff.changes],
            [
                ("/a", "", ""),
                ("/b", "get", "parameters[query:z]"),
                ("/b", "get", "responses[404]"),
                ("/b", "get", "responses[500]"),
                ("/b", "put", ""),
                ("/c", "", ""),
            ],
        )
        reordered = {**base, "paths": dict(reversed(base["paths"].items()))}
        self.assertEqual(diff_openapi(reordered, candidate), diff)

    def test_to_dict_is_json_serialisable(self) -> None:
        diff = diff_openapi(_spec({"/a": {}}), _spec({}))
        self.assertEqual(json.loads(json.dumps(diff.to_dict())), {
            "has_breaking_changes": True,
            "changes": [{
                "path": "/a", "method": "", "location": "", "kind": "path_removed",
                "breaking": True, "message": "path /a was removed",
            }],
        })


class TestInvalidInput(unittest.TestCase):
    def test_documents_must_be_mappings(self) -> None:
        with self.assertRaisesRegex(TypeError, "^base must be a mapping, got list$"):
            diff_openapi([], _spec({}))
        with self.assertRaisesRegex(TypeError, "^candidate must be a mapping, got NoneType$"):
            diff_openapi(_spec({}), None)

    def test_version_must_be_3x(self) -> None:
        for document in ({}, {"swagger": "2.0"}, {"openapi": "2.0"}, {"openapi": 3.0}):
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, "'openapi' must be a 3.x version"):
                    diff_openapi(document, _spec({}))

    def test_malformed_documents(self) -> None:
        cases = {
            "'paths' must be an object": _spec([]),
            "path 'a' must be a string starting": _spec({"a": {}}),
            "path 1 must be a string starting": _spec({1: {}}),
            "path item '/a' must be an object": _spec({"/a": []}),
            "operation 'post' must be an object": _operation([]),
            "'parameters' must be an array": _operation({"parameters": {}}),
            "parameter must be an object": _params("q"),
            "parameter needs a string 'name' and 'in'": _params({"name": "q"}),
            "'required' must be a boolean, got 'yes'": _params(
                {"name": "q", "in": "query", "required": "yes"}
            ),
            "'requestBody' must be an object": _operation({"requestBody": []}),
            "'responses' must be an object": _operation({"responses": []}),
            "invalid response status code '20'": _operation({"responses": {"20": {}}}),
            "duplicate response status code '200'": _operation({"responses": {200: {}, "200": {}}}),
            "response '200' must be an object": _operation({"responses": {"200": []}}),
            "'content' must be an object": _operation({"requestBody": {"content": []}}),
            "media type 'a/b' must be an object": _operation(
                {"requestBody": {"content": {"a/b": []}}}
            ),
            "schema must be an object or boolean, got 'x'": _request("x"),
            "'allOf' must be an array": _request({"allOf": {}}),
            "'oneOf' must be an array": _request({"oneOf": {}}),
            "'enum' must be an array": _request({"enum": "a"}),
            "invalid schema type 'text'": _request({"type": "text"}),
            "invalid schema type 5": _request({"type": 5}),
            "'properties' must be an object": _request({"properties": []}),
            "property name 1 must be a string": _request({"properties": {1: {}}}),
            "'required' must be an array": _request({"required": True}),
            "required property 1 must be a string": _request({"required": [1]}),
        }
        for message, document in cases.items():
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as caught:
                    diff_openapi(document, copy.deepcopy(document))
                self.assertIn(f"base: {message}", str(caught.exception))

    def test_bad_references(self) -> None:
        loop = {"$ref": "#/components/schemas/Loop"}
        cases = {
            "only local $ref pointers": _request({"$ref": "other.json#/A"}),
            "unresolved $ref '#/components/schemas/Nope'": _request(_ref("Nope")),
            "unresolved $ref '#/paths/~1a/post/parameters/9'": _params(
                {"$ref": "#/paths/~1a/post/parameters/9"}
            ),
            "schema includes itself": _request(loop, Loop={"allOf": [loop]}),
            "circular $ref '#/paths/~1a'": _spec({"/a": {"$ref": "#/paths/~1a"}}),
        }
        for message, document in cases.items():
            with self.subTest(message=message):
                with self.assertRaises(ValueError) as caught:
                    diff_openapi(document, copy.deepcopy(document))
                self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
