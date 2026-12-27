import copy
import json
import unittest

from repo_ready.openapi_diff_d27n2_012 import (
    HTTP_METHODS,
    OpenApiChange,
    OpenApiDiff,
    compare_openapi_specs,
)

BODY = "/requestBody/application~1json"
OK = "/responses/200/application~1json"


def _spec(paths, version="3.0.3", **extra):
    return {"openapi": version, "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _content(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _obj(properties, required=(), **extra):
    return {"type": "object", "properties": properties, "required": list(required), **extra}


def _request(schema, **extra):
    return _spec({"/a": {"post": {"requestBody": _content(schema)}}}, **extra)


def _response(schema, **extra):
    return _spec({"/a": {"get": {"responses": {"200": _content(schema)}}}}, **extra)


def _params(*parameters, **extra):
    return _spec({"/a": {"get": {"parameters": list(parameters)}}}, **extra)


def _summary(diff):
    return [(c.location, c.kind, c.breaking) for c in diff.changes]


STRING = {"type": "string"}
INTEGER = {"type": "integer"}


class DiffTestCase(unittest.TestCase):
    def assertDiff(self, base, candidate, expected) -> None:
        diff = compare_openapi_specs(base, candidate)
        self.assertEqual(_summary(diff), expected)
        self.assertIs(diff.has_breaking_changes, any(item[2] for item in expected))

    def assertBothDirections(self, old, new, request, response) -> None:
        """Check one schema change as a request body and as a response body."""
        for wrap, root, expected in ((_request, BODY, request), (_response, OK, response)):
            with self.subTest(root=root):
                self.assertDiff(
                    wrap(old), wrap(new),
                    [(root + where, kind, breaking) for where, kind, breaking in expected],
                )


class TestEndpoints(DiffTestCase):
    def test_identical_and_empty_documents(self) -> None:
        spec = _request(_obj({"a": STRING}, ["a"]))
        self.assertDiff(spec, copy.deepcopy(spec), [])
        self.assertDiff(_spec({}), {"openapi": "3.1.0"}, [])

    def test_removed_path_reports_each_endpoint(self) -> None:
        base = _spec({"/a": {"get": {}, "delete": {}, "summary": "s"}, "/b": {"get": {}}})
        diff = compare_openapi_specs(base, _spec({"/b": {"get": {}}}))
        self.assertEqual(diff.changes, (
            OpenApiChange("/a", "delete", "", "endpoint_removed", True, "DELETE /a was removed"),
            OpenApiChange("/a", "get", "", "endpoint_removed", True, "GET /a was removed"),
        ))
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_is_not(self) -> None:
        base = _spec({"/a": {"get": {}, "put": {}}})
        candidate = _spec({"/a": {"get": {}, "post": {}}, "/new": {"get": {}}})
        diff = compare_openapi_specs(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in diff.changes],
            [
                ("/a", "post", "endpoint_added", False),
                ("/a", "put", "endpoint_removed", True),
                ("/new", "get", "endpoint_added", False),
            ],
        )

    def test_every_http_method_is_compared(self) -> None:
        base = _spec({"/a": {method: {} for method in HTTP_METHODS}})
        diff = compare_openapi_specs(base, _spec({"/a": {}}))
        self.assertEqual([c.method for c in diff.changes], sorted(HTTP_METHODS))

    def test_path_extensions_are_ignored(self) -> None:
        self.assertDiff(_spec({"x-meta": "anything"}), _spec({}), [])

    def test_path_item_reference(self) -> None:
        base = _spec({"/a": {"$ref": "#/components/pathItems/A"}}, "3.1.0",
                     components={"pathItems": {"A": {"get": {}}}})
        self.assertDiff(base, _spec({"/a": {}}), [("", "endpoint_removed", True)])


class TestParameters(DiffTestCase):
    def test_added_parameters(self) -> None:
        candidate = _params(
            {"name": "must", "in": "query", "required": True},
            {"name": "may", "in": "query"},
        )
        self.assertDiff(_params(), candidate, [
            ("/parameters/query/may", "optional_parameter_added", False),
            ("/parameters/query/must", "required_parameter_added", True),
        ])

    def test_requiredness_changes_and_removal(self) -> None:
        optional = _params({"name": "q", "in": "query"})
        required = _params({"name": "q", "in": "query", "required": True})
        where = "/parameters/query/q"
        self.assertDiff(optional, required, [(where, "parameter_became_required", True)])
        self.assertDiff(required, optional, [(where, "parameter_became_optional", False)])
        self.assertDiff(required, _params(), [(where, "parameter_removed", False)])

    def test_path_parameters_are_always_required(self) -> None:
        self.assertDiff(_params(), _params({"name": "id", "in": "path"}),
                        [("/parameters/path/id", "required_parameter_added", True)])

    def test_path_level_parameters_are_inherited_and_overridden(self) -> None:
        tenant = {"name": "t", "in": "query", "required": True}
        shared = _spec({"/a": {"parameters": [tenant], "get": {}}})
        self.assertDiff(_params(), shared, [("/parameters/query/t", "required_parameter_added", True)])
        self.assertDiff(_params(tenant), shared, [])
        shared["paths"]["/a"]["get"]["parameters"] = [{**tenant, "required": False}]
        self.assertDiff(_params(), shared, [("/parameters/query/t", "optional_parameter_added", False)])

    def test_header_names_are_case_insensitive_but_query_names_are_not(self) -> None:
        self.assertDiff(_params({"name": "X-Id", "in": "header"}),
                        _params({"name": "x-id", "in": "header"}), [])
        self.assertDiff(_params({"name": "Q", "in": "query"}), _params({"name": "q", "in": "query"}), [
            ("/parameters/query/Q", "parameter_removed", False),
            ("/parameters/query/q", "optional_parameter_added", False),
        ])

    def test_schema_is_compared_from_schema_or_content(self) -> None:
        wide, narrow = {"enum": ["a", "b"]}, {"enum": ["a"]}
        expected = [("/parameters/query/q", "enum_narrowed", True)]
        head = {"name": "q", "in": "query"}
        self.assertDiff(_params({**head, "schema": wide}), _params({**head, "schema": narrow}), expected)
        self.assertDiff(_params({**head, **_content(wide)}), _params({**head, **_content(narrow)}), expected)


class TestRequestBody(DiffTestCase):
    def test_added_removed_and_requiredness(self) -> None:
        none = _spec({"/a": {"post": {}}})
        optional = _request(STRING)
        required = copy.deepcopy(optional)
        required["paths"]["/a"]["post"]["requestBody"]["required"] = True
        for base, candidate, kind, breaking in (
            (none, optional, "optional_request_body_added", False),
            (none, required, "required_request_body_added", True),
            (optional, none, "request_body_removed", True),
            (optional, required, "request_body_became_required", True),
            (required, optional, "request_body_became_optional", False),
        ):
            with self.subTest(kind=kind):
                self.assertDiff(base, candidate, [("/requestBody", kind, breaking)])

    def test_media_types(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": {"content": {"Application/JSON": {}, "text/csv": {}}}}}})
        candidate = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/json": {}, "text/xml": {}}}}}})
        self.assertDiff(base, candidate, [
            ("/requestBody/text~1csv", "media_type_removed", True),
            ("/requestBody/text~1xml", "media_type_added", False),
        ])


class TestResponses(DiffTestCase):
    def test_status_codes(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {}, "404": {}, "x-note": 1}}}})
        candidate = _spec({"/a": {"get": {"responses": {200: {}, "2xx": {}}}}})
        self.assertDiff(base, candidate, [
            ("/responses/2XX", "response_added", False),
            ("/responses/404", "response_removed", True),
        ])

    def test_response_reference(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {"$ref": "#/components/responses/R"}}}}},
                     components={"responses": {"R": _content(_obj({"a": STRING}))}})
        self.assertDiff(base, _response(_obj({})), [(OK + "/properties/a", "property_removed", True)])


class TestProperties(DiffTestCase):
    def test_added_optional_property_is_not_breaking(self) -> None:
        change = [("/properties/b", "optional_property_added", False)]
        self.assertBothDirections(
            _obj({"a": STRING}), _obj({"a": STRING, "b": STRING}), change, change)

    def test_added_required_property_breaks_requests_only(self) -> None:
        self.assertBothDirections(
            _obj({}), _obj({"b": STRING}, ["b"]),
            [("/properties/b", "required_property_added", True)],
            [("/properties/b", "required_property_added", False)],
        )

    def test_removed_property_breaks_responses(self) -> None:
        self.assertBothDirections(
            _obj({"a": STRING}), _obj({}),
            [("/properties/a", "property_removed", False)],
            [("/properties/a", "property_removed", True)],
        )

    def test_removed_property_breaks_requests_that_forbid_unknown_ones(self) -> None:
        self.assertDiff(
            _request(_obj({"a": STRING}, additionalProperties=False)),
            _request(_obj({}, additionalProperties=False)),
            [(BODY + "/properties/a", "property_removed", True)],
        )

    def test_requiredness_changes(self) -> None:
        optional, required = _obj({"a": STRING}), _obj({"a": STRING}, ["a"])
        self.assertBothDirections(
            optional, required,
            [("/properties/a", "property_became_required", True)],
            [("/properties/a", "property_became_required", False)],
        )
        self.assertBothDirections(
            required, optional,
            [("/properties/a", "property_became_optional", False)],
            [("/properties/a", "property_became_optional", True)],
        )

    def test_required_name_without_a_declared_property(self) -> None:
        self.assertDiff(_request(_obj({})), _request(_obj({}, ["ghost"])),
                        [(BODY + "/properties/ghost", "required_property_added", True)])

    def test_read_only_and_write_only_properties(self) -> None:
        self.assertBothDirections(
            _obj({}), _obj({"id": {**STRING, "readOnly": True}}, ["id"]),
            [], [("/properties/id", "required_property_added", False)],
        )
        self.assertBothDirections(
            _obj({"pw": {**STRING, "writeOnly": True}}), _obj({}),
            [("/properties/pw", "property_removed", False)], [],
        )

    def test_unknown_properties_forbidden(self) -> None:
        self.assertBothDirections(
            _obj({}), _obj({}, additionalProperties=False),
            [("/additionalProperties", "additional_properties_forbidden", True)],
            [("/additionalProperties", "additional_properties_forbidden", False)],
        )
        self.assertBothDirections(_obj({}, additionalProperties=False), _obj({}), [], [])

    def test_unicode_and_escaped_names(self) -> None:
        self.assertDiff(_response(_obj({"naïve/~名": STRING})), _response(_obj({})),
                        [(OK + "/properties/naïve~1~0名", "property_removed", True)])


class TestEnumsAndTypes(DiffTestCase):
    def test_enum_narrowed_and_widened(self) -> None:
        small, large = {"enum": ["a"]}, {"enum": ["b", "a"]}
        narrowed, widened = [("", "enum_narrowed", True)], [("", "enum_widened", False)]
        self.assertBothDirections(large, small, narrowed, narrowed)
        self.assertBothDirections(small, large, widened, widened)
        self.assertBothDirections({"enum": ["a"]}, {"enum": ["b"]}, narrowed + widened, narrowed + widened)

    def test_enum_added_and_dropped(self) -> None:
        limited = {**STRING, "enum": ["a"]}
        self.assertBothDirections(
            STRING, limited, [("", "enum_added", True)], [("", "enum_added", False)])
        dropped = [("", "enum_widened", False)]
        self.assertBothDirections(limited, STRING, dropped, dropped)

    def test_enum_values_compare_as_json(self) -> None:
        self.assertDiff(_request({"enum": [1, "x", None]}), _request({"enum": [None, "x", 1.0]}), [])
        self.assertDiff(_request({"enum": [1, True]}), _request({"enum": [1]}),
                        [(BODY, "enum_narrowed", True)])
        self.assertDiff(_request({"enum": ["a"]}), _request({"const": "a"}), [])

    def test_enum_message_lists_values_in_order(self) -> None:
        diff = compare_openapi_specs(_request({"enum": ["c", "a", "b"]}), _request({"enum": ["b"]}))
        self.assertEqual(diff.changes[0].message, 'enum no longer allows "a", "c"')

    def test_type_direction(self) -> None:
        self.assertBothDirections(
            {"type": "number"}, INTEGER,
            [("", "type_changed", True)], [("", "type_changed", False)])
        self.assertBothDirections(
            STRING, {**STRING, "nullable": True},
            [("", "type_changed", False)], [("", "type_changed", True)])
        self.assertBothDirections(
            {}, STRING, [("", "type_changed", True)], [("", "type_changed", False)])

    def test_incompatible_type_reports_once(self) -> None:
        change = [("", "type_changed", True)]
        self.assertBothDirections(_obj({"a": STRING}, ["a"]), STRING, change, change)

    def test_equivalent_type_spellings(self) -> None:
        self.assertDiff(_response({**STRING, "nullable": True}),
                        _response({"type": ["null", "string"]}, version="3.1.0"), [])
        self.assertDiff(_response({"properties": {}}), _response(_obj({})), [])
        self.assertDiff(_response({"items": STRING}),
                        _response({"type": "array", "items": STRING}), [])

    def test_boolean_schemas(self) -> None:
        self.assertDiff(_request(True), _request({}), [])
        self.assertDiff(_request(_obj({"a": True})), _request(_obj({"a": False})),
                        [(BODY + "/properties/a", "enum_added", True)])


class TestNestedSchemas(DiffTestCase):
    def test_nested_objects_arrays_and_maps(self) -> None:
        def tree(leaf):
            return _obj({"user": _obj({"tags": {
                "type": "array",
                "items": _obj({}, additionalProperties=leaf),
            }})})

        where = "/properties/user/properties/tags/items/additionalProperties"
        self.assertBothDirections(
            tree(_obj({"x": STRING, "y": {"enum": [1, 2]}})),
            tree(_obj({"y": {"enum": [1]}, "z": STRING}, ["z"])),
            [
                (where + "/properties/x", "property_removed", False),
                (where + "/properties/y", "enum_narrowed", True),
                (where + "/properties/z", "required_property_added", True),
            ],
            [
                (where + "/properties/x", "property_removed", True),
                (where + "/properties/y", "enum_narrowed", True),
                (where + "/properties/z", "required_property_added", False),
            ],
        )

    def test_items_and_map_values_becoming_typed(self) -> None:
        self.assertDiff(_request({"type": "array"}), _request({"type": "array", "items": STRING}),
                        [(BODY + "/items", "type_changed", True)])
        self.assertDiff(_request(_obj({})), _request(_obj({}, additionalProperties=STRING)),
                        [(BODY + "/additionalProperties", "type_changed", True)])

    def test_shared_component_is_reported_at_each_use(self) -> None:
        ref = {"$ref": "#/components/schemas/Address"}
        body = _obj({"billing": ref, "shipping": ref})
        base = _response(body, components={"schemas": {"Address": _obj({"zip": STRING})}})
        candidate = _response(body, components={"schemas": {"Address": _obj({})}})
        self.assertDiff(base, candidate, [
            (OK + "/properties/billing/properties/zip", "property_removed", True),
            (OK + "/properties/shipping/properties/zip", "property_removed", True),
        ])

    def test_inlining_a_reference_is_not_a_change(self) -> None:
        base = _response({"$ref": "#/components/schemas/A"},
                         components={"schemas": {"A": _obj({"x": STRING}, ["x"])}})
        self.assertDiff(base, _response(_obj({"x": STRING}, ["x"])), [])

    def test_reference_siblings_apply_from_3_1(self) -> None:
        components = {"schemas": {"A": _obj({"x": STRING})}}
        plain = {"$ref": "#/components/schemas/A"}
        extended = {**plain, "required": ["x"]}
        for version, expected in (
            ("3.0.3", []),
            ("3.1.0", [(BODY + "/properties/x", "property_became_required", True)]),
        ):
            with self.subTest(version=version):
                self.assertDiff(_request(plain, version=version, components=components),
                                _request(extended, version=version, components=components), expected)

    def test_all_of_is_merged(self) -> None:
        split = {"allOf": [_obj({"a": {"enum": [1, 2]}}, ["a"]), _obj({"a": {"enum": [2, 3]}, "b": STRING})]}
        flat = _obj({"a": {"enum": [2]}, "b": STRING}, ["a"])
        self.assertDiff(_request(split), _request(flat), [])
        self.assertDiff(_response(split), _response({"allOf": split["allOf"][:1]}), [
            (OK + "/properties/a", "enum_widened", False),
            (OK + "/properties/b", "property_removed", True),
        ])

    def test_recursive_schema(self) -> None:
        def spec(**extra):
            node = _obj({"next": {"$ref": "#/components/schemas/Node"}, **extra})
            return _response({"$ref": "#/components/schemas/Node"},
                             components={"schemas": {"Node": node}})

        self.assertDiff(spec(), spec(), [])
        self.assertDiff(spec(v=STRING), spec(), [(OK + "/properties/v", "property_removed", True)])

    def test_recursive_all_of_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/A"}
        schemas = {
            "A": {"allOf": [{"$ref": "#/components/schemas/B"}, _obj({"child": ref})]},
            "B": _obj({"child": ref}),
        }
        spec = _response(ref, components={"schemas": schemas})
        self.assertDiff(spec, copy.deepcopy(spec), [])

    def test_densely_recursive_schemas_finish_and_keep_the_verdict(self) -> None:
        def spec(leaf):
            names = [f"N{i}" for i in range(12)]
            links = {name: {"$ref": f"#/components/schemas/{name}"} for name in names}
            schemas = {name: _obj(dict(links)) for name in names}
            schemas["N11"]["properties"]["leaf"] = leaf
            return _response(links["N0"], components={"schemas": schemas})

        self.assertDiff(spec(STRING), spec(STRING), [])
        diff = compare_openapi_specs(spec({"enum": [1, 2]}), spec({"enum": [1]}))
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual({c.kind for c in diff.changes}, {"enum_narrowed"})


class TestVariants(DiffTestCase):
    def test_reordering_is_not_a_change(self) -> None:
        self.assertDiff(_request({"anyOf": [STRING, {"type": "null"}]}, version="3.1.0"),
                        _request({"anyOf": [{"type": "null"}, STRING]}, version="3.1.0"), [])

    def test_added_and_removed_variants(self) -> None:
        one, two = {"oneOf": [STRING]}, {"oneOf": [STRING, INTEGER]}
        where = "/variants/integer"
        self.assertBothDirections(
            two, one, [(where, "variant_removed", True)], [(where, "variant_removed", False)])
        self.assertBothDirections(
            one, two, [(where, "variant_added", False)], [(where, "variant_added", True)])

    def test_matching_variants_are_compared(self) -> None:
        def spec(cat):
            return _response(
                {"oneOf": [{"$ref": "#/components/schemas/Cat"}, _obj({}, title="Dog"), _obj({}, title="Dog"),
                           True]},
                components={"schemas": {"Cat": cat}},
            )

        self.assertDiff(spec(_obj({"m": STRING})), spec(_obj({})),
                        [(OK + "/variants/Cat/properties/m", "property_removed", True)])

    def test_composition_added_or_dropped(self) -> None:
        change = [("", "composition_changed", True)]
        self.assertBothDirections({}, {"oneOf": [STRING]}, change, change)
        self.assertBothDirections({"oneOf": [STRING]}, {}, change, change)


class TestResult(unittest.TestCase):
    BASE = _spec({
        "/b": {"post": {}, "get": {"responses": {"200": _content(_obj({"z": STRING, "a": STRING}))}}},
        "/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}},
    })
    CANDIDATE = _spec({
        "/a": {"get": {"parameters": [{"name": "q", "in": "query", "required": True}]}},
        "/b": {"get": {"responses": {"200": _content(_obj({}))}}},
        "/c": {"get": {}},
    })

    def test_records_are_sorted_and_independent_of_key_order(self) -> None:
        def reverse(node):
            if isinstance(node, dict):
                return {key: reverse(node[key]) for key in reversed(node)}
            return node

        diff = compare_openapi_specs(self.BASE, self.CANDIDATE)
        self.assertEqual([(c.path, c.method, c.location) for c in diff.changes], [
            ("/a", "get", "/parameters/query/q"),
            ("/b", "get", OK + "/properties/a"),
            ("/b", "get", OK + "/properties/z"),
            ("/b", "post", ""),
            ("/c", "get", ""),
        ])
        self.assertEqual(compare_openapi_specs(reverse(self.BASE), reverse(self.CANDIDATE)), diff)

    def test_inputs_are_not_modified(self) -> None:
        base, candidate = copy.deepcopy(self.BASE), copy.deepcopy(self.CANDIDATE)
        compare_openapi_specs(base, candidate)
        self.assertEqual((base, candidate), (self.BASE, self.CANDIDATE))

    def test_to_dict_is_json_serialisable(self) -> None:
        diff = compare_openapi_specs(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertEqual(json.loads(json.dumps(diff.to_dict())), {
            "has_breaking_changes": True,
            "changes": [{
                "path": "/a", "method": "get", "location": "", "kind": "endpoint_removed",
                "breaking": True, "message": "GET /a was removed",
            }],
        })
        self.assertEqual(OpenApiDiff(()).to_dict(), {"has_breaking_changes": False, "changes": []})


class TestInvalidInput(unittest.TestCase):
    def test_documents_must_be_mappings(self) -> None:
        for bad in (None, [], "{}"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "base must be a mapping"):
                    compare_openapi_specs(bad, _spec({}))
                with self.assertRaisesRegex(TypeError, "candidate must be a mapping"):
                    compare_openapi_specs(_spec({}), bad)

    def test_version_must_be_3_x(self) -> None:
        for bad in ({}, {"swagger": "2.0"}, {"openapi": "2.0"}, {"openapi": 3.1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "3.x version"):
                compare_openapi_specs(_spec({}), bad)

    def test_malformed_structure(self) -> None:
        for paths, message in (
            ([], "'paths' must be an object"),
            ({1: {}}, "path must be a string"),
            ({"/a": "x"}, "candidate /a must be an object"),
            ({"/a": {"get": None}}, "candidate /a get must be an object"),
            ({"/a": {"get": {"parameters": {}}}}, "'parameters' must be an array"),
            ({"/a": {"get": {"parameters": ["x"]}}}, "parameter must be an object"),
            ({"/a": {"get": {"parameters": [{"name": "x"}]}}}, "string 'name' and 'in'"),
            ({"/a": {"get": {"requestBody": []}}}, "request body must be an object"),
            ({"/a": {"get": {"responses": []}}}, "'responses' must be an object"),
            ({"/a": {"get": {"responses": {"200": 1}}}}, "response 200 must be an object"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare_openapi_specs(_spec({"/a": {"get": {}}}), _spec(paths))

    def test_malformed_content(self) -> None:
        for content, message in (([], "'content' must be an object"),
                                 ({"text/csv": 1}, "text/csv must be an object")):
            bad = _spec({"/a": {"get": {"responses": {"200": {"content": content}}}}})
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare_openapi_specs(_response({}), bad)

    def test_malformed_schemas(self) -> None:
        for schema, message in (
            ("string", "schema must be an object or boolean"),
            ({"type": "text"}, "unknown schema type 'text'"),
            ({"type": [["string"]]}, "unknown schema type"),
            ({"properties": []}, "'properties' must be an object"),
            ({"required": True}, "'required' must be an array"),
            ({"required": [1]}, "'required' must list strings"),
            ({"enum": "a"}, "'enum' must be an array"),
            ({"enum": [{1, 2}]}, "not valid JSON"),
            ({"allOf": {}}, "'allOf' must be an array"),
            ({"oneOf": {}}, "'oneOf' must be an array"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare_openapi_specs(_request({}), _request(schema))

    def test_bad_references(self) -> None:
        loop = {"schemas": {"A": {"$ref": "#/components/schemas/B"},
                            "B": {"$ref": "#/components/schemas/A"}}}
        for ref, message in (
            ("other.json#/A", "only local"),
            (7, "only local"),
            ("#/components/schemas/Missing", "unresolved"),
            ("#/components/schemas/A", "circular"),
        ):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, message):
                compare_openapi_specs(_request({}), _request({"$ref": ref}, components=loop))

    def test_reference_into_arrays_and_escaped_keys(self) -> None:
        shared = {"name": "q", "in": "query", "required": True}
        paths = {"/a": {"get": {"parameters": [shared]}},
                 "/b": {"get": {"parameters": [{"$ref": "#/paths/~1a/get/parameters/0"}]}}}
        self.assertEqual(compare_openapi_specs(_spec(paths), _spec(paths)).changes, ())
        paths = copy.deepcopy(paths)
        paths["/b"]["get"]["parameters"][0]["$ref"] = "#/paths/~1a/get/parameters/1"
        with self.assertRaisesRegex(ValueError, "unresolved"):
            compare_openapi_specs(_spec(paths), _spec(paths))


if __name__ == "__main__":
    unittest.main()
