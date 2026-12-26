import copy
import unittest

from repo_ready.openapi_diff_d26o7b_089 import ApiChange, OpenApiDiff, compare_openapi

JSON = "application/json"


def _spec(paths, **schemas):
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": paths,
        "components": {"schemas": schemas},
    }


def _object(properties, required=(), **extra):
    return {"type": "object", "properties": properties, "required": list(required), **extra}


def _request(schema, **schemas):
    body = {"content": {JSON: {"schema": schema}}}
    return _spec({"/a": {"post": {"requestBody": body}}}, **schemas)


def _response(schema, **schemas):
    responses = {"200": {"description": "ok", "content": {JSON: {"schema": schema}}}}
    return _spec({"/a": {"get": {"responses": responses}}}, **schemas)


def _parameters(*parameters):
    return _spec({"/a": {"get": {"parameters": list(parameters)}}})


def _summary(diff):
    return [(c.location, c.kind, c.breaking) for c in diff.changes]


STRING = {"type": "string"}


class DiffTestCase(unittest.TestCase):
    def assert_diff(self, base, candidate, expected) -> None:
        diff = compare_openapi(base, candidate)
        self.assertEqual(_summary(diff), expected)
        self.assertIs(diff.has_breaking_changes, any(item[2] for item in expected))


class TestEndpoints(DiffTestCase):
    def test_identical_and_empty_documents(self) -> None:
        spec = _request(_object({"n": STRING}, ["n"]))
        self.assert_diff(spec, copy.deepcopy(spec), [])
        self.assert_diff({}, {}, [])

    def test_removed_path_is_breaking(self) -> None:
        diff = compare_openapi(_spec({"/a": {"get": {}}, "/b": {}}), _spec({"/b": {}}))
        self.assertEqual(
            diff.changes,
            (ApiChange("/a", "", "", "path_removed", True, "path /a was removed"),),
        )
        self.assertIs(diff.has_breaking_changes, True)

    def test_removed_method_is_breaking(self) -> None:
        diff = compare_openapi(
            _spec({"/a": {"get": {}, "delete": {}}}), _spec({"/a": {"get": {}}})
        )
        self.assertEqual(
            diff.changes,
            (
                ApiChange(
                    "/a", "delete", "", "operation_removed", True,
                    "operation DELETE /a was removed",
                ),
            ),
        )

    def test_added_path_and_method_are_non_breaking(self) -> None:
        diff = compare_openapi(
            _spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "put": {}}, "/b": {"get": {}}})
        )
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in diff.changes],
            [("/a", "put", "operation_added", False), ("/b", "", "path_added", False)],
        )
        self.assertIs(diff.has_breaking_changes, False)


class TestParameters(DiffTestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        self.assert_diff(
            _parameters(),
            _parameters({"name": "q", "in": "query", "required": True}),
            [("parameters.query.q", "required_parameter_added", True)],
        )

    def test_parameter_becoming_required_is_breaking(self) -> None:
        optional = _parameters({"name": "q", "in": "query"})
        required = _parameters({"name": "q", "in": "query", "required": True})
        self.assert_diff(
            optional, required, [("parameters.query.q", "parameter_became_required", True)]
        )
        self.assert_diff(
            required, optional, [("parameters.query.q", "parameter_became_optional", False)]
        )

    def test_optional_and_removed_parameters_are_non_breaking(self) -> None:
        self.assert_diff(
            _parameters({"name": "old", "in": "query"}),
            _parameters({"name": "new", "in": "query"}),
            [
                ("parameters.query.new", "optional_parameter_added", False),
                ("parameters.query.old", "parameter_removed", False),
            ],
        )

    def test_path_level_parameters_apply_and_can_be_overridden(self) -> None:
        shared = {"name": "t", "in": "query", "required": True}
        base = _spec({"/a": {"get": {}, "put": {}}})
        candidate = _spec({"/a": {
            "parameters": [shared],
            "get": {"parameters": [{"name": "t", "in": "query"}]},
            "put": {},
        }})
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in diff.changes],
            [("get", "optional_parameter_added"), ("put", "required_parameter_added")],
        )

    def test_header_names_are_case_insensitive(self) -> None:
        self.assert_diff(
            _parameters({"name": "X-Token", "in": "header", "required": True}),
            _parameters({"name": "x-token", "in": "header", "required": True}),
            [],
        )

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        self.assert_diff(
            _parameters({"name": "s", "in": "query", "schema": {"enum": ["a", "b"]}}),
            _parameters({"name": "s", "in": "query", "schema": {"enum": ["a"]}}),
            [("parameters.query.s", "enum_narrowed", True)],
        )


class TestRequestBody(DiffTestCase):
    def test_new_required_field_is_breaking(self) -> None:
        self.assert_diff(
            _request(_object({})),
            _request(_object({"email": STRING}, ["email"])),
            [(f"request.{JSON}.email", "required_property_added", True)],
        )

    def test_field_becoming_required_is_breaking(self) -> None:
        self.assert_diff(
            _request(_object({"email": STRING})),
            _request(_object({"email": STRING}, ["email"])),
            [(f"request.{JSON}.email", "property_became_required", True)],
        )

    def test_required_field_without_property_schema_is_breaking(self) -> None:
        self.assert_diff(
            _request(_object({})),
            _request(_object({}, ["email"])),
            [(f"request.{JSON}.email", "required_property_added", True)],
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        self.assert_diff(
            _request(_object({"n": STRING}, ["n"])),
            _request(_object({"n": STRING, "nick": STRING}, ["n"])),
            [(f"request.{JSON}.nick", "optional_property_added", False)],
        )

    def test_removed_field_is_breaking_only_for_closed_objects(self) -> None:
        for extra, breaking in (({}, False), ({"additionalProperties": False}, True)):
            with self.subTest(extra=extra):
                self.assert_diff(
                    _request(_object({"n": STRING}, **extra)),
                    _request(_object({}, **extra)),
                    [(f"request.{JSON}.n", "property_removed", breaking)],
                )

    def test_forbidding_additional_properties_is_breaking(self) -> None:
        self.assert_diff(
            _request(_object({})),
            _request(_object({}, additionalProperties=False)),
            [(f"request.{JSON}", "additional_properties_forbidden", True)],
        )

    def test_enum_changes(self) -> None:
        wide, narrow = {"enum": ["a", "b"]}, {"enum": ["a"]}
        where = f"request.{JSON}"
        self.assert_diff(_request(wide), _request(narrow), [(where, "enum_narrowed", True)])
        self.assert_diff(_request({}), _request(narrow), [(where, "enum_narrowed", True)])
        self.assert_diff(_request(narrow), _request(wide), [(where, "enum_widened", False)])
        self.assert_diff(
            _request(wide),
            _request({"enum": ["a", "c"]}),
            [(where, "enum_narrowed", True), (where, "enum_widened", False)],
        )
        self.assert_diff(_request(wide), _request({"enum": ["b", "a"]}), [])

    def test_type_changes(self) -> None:
        integer, number = {"type": "integer"}, {"type": "number"}
        where = f"request.{JSON}"
        self.assert_diff(_request(integer), _request(number), [(where, "type_changed", False)])
        self.assert_diff(_request(number), _request(integer), [(where, "type_changed", True)])
        self.assert_diff(
            _request({"type": "string", "nullable": True}),
            _request({"type": ["string", "null"]}),
            [],
        )

    def test_body_presence_and_requirement(self) -> None:
        def spec(body):
            return _spec({"/a": {"post": {} if body is None else {"requestBody": body}}})

        optional, required = {"content": {}}, {"content": {}, "required": True}
        for old, new, kind, breaking in (
            (None, required, "required_request_body_added", True),
            (None, optional, "optional_request_body_added", False),
            (optional, required, "request_body_became_required", True),
            (required, optional, "request_body_became_optional", False),
            (optional, None, "request_body_removed", True),
        ):
            with self.subTest(kind=kind):
                self.assert_diff(spec(old), spec(new), [("request", kind, breaking)])


class TestResponses(DiffTestCase):
    def test_status_codes(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {}, "404": {}}}}})
        candidate = _spec({"/a": {"get": {"responses": {200: {}, "201": {}}}}})
        self.assert_diff(base, candidate, [
            ("responses.201", "response_added", False),
            ("responses.404", "response_removed", True),
        ])

    def test_media_types(self) -> None:
        def spec(media):
            return _spec({"/a": {"get": {"responses": {"200": {"content": {media: {}}}}}}})

        self.assert_diff(spec("text/csv"), spec(JSON), [
            (f"responses.200.{JSON}", "media_type_added", False),
            ("responses.200.text/csv", "media_type_removed", True),
        ])

    def test_removed_property_is_breaking_and_added_is_not(self) -> None:
        self.assert_diff(
            _response(_object({"id": STRING})),
            _response(_object({"key": STRING})),
            [
                (f"responses.200.{JSON}.id", "property_removed", True),
                (f"responses.200.{JSON}.key", "optional_property_added", False),
            ],
        )

    def test_requirement_direction_is_reversed(self) -> None:
        optional = _response(_object({"id": STRING}))
        required = _response(_object({"id": STRING}, ["id"]))
        where = f"responses.200.{JSON}.id"
        self.assert_diff(required, optional, [(where, "property_became_optional", True)])
        self.assert_diff(optional, required, [(where, "property_became_required", False)])

    def test_enum_changes_are_breaking_both_ways(self) -> None:
        wide, narrow = _response({"enum": ["a", "b"]}), _response({"enum": ["a"]})
        where = f"responses.200.{JSON}"
        self.assert_diff(wide, narrow, [(where, "enum_narrowed", True)])
        self.assert_diff(narrow, wide, [(where, "enum_widened", True)])


class TestNestedSchemas(DiffTestCase):
    def test_nested_request_field_through_objects_and_arrays(self) -> None:
        def spec(line):
            return _request(_object({"order": _object({"lines": {"type": "array", "items": line}})}))

        self.assert_diff(
            spec(_object({"sku": STRING})),
            spec(_object({"sku": STRING, "note": STRING, "qty": {"type": "integer"}}, ["qty"])),
            [
                (f"request.{JSON}.order.lines[].note", "optional_property_added", False),
                (f"request.{JSON}.order.lines[].qty", "required_property_added", True),
            ],
        )

    def test_nested_response_property_behind_ref(self) -> None:
        schema = _object({"user": {"$ref": "#/components/schemas/User"}})
        self.assert_diff(
            _response(schema, User=_object({"id": STRING, "name": STRING})),
            _response(schema, User=_object({"id": STRING})),
            [(f"responses.200.{JSON}.user.name", "property_removed", True)],
        )

    def test_map_values(self) -> None:
        self.assert_diff(
            _response({"additionalProperties": _object({"id": STRING})}),
            _response({"additionalProperties": _object({})}),
            [(f"responses.200.{JSON}.*.id", "property_removed", True)],
        )

    def test_moving_fields_into_all_of_is_no_change(self) -> None:
        self.assert_diff(
            _request(_object({"a": STRING, "b": STRING}, ["a"])),
            _request({"allOf": [{"$ref": "#/components/schemas/A"}, _object({"b": STRING})]},
                     A=_object({"a": STRING}, ["a"])),
            [],
        )

    def test_recursive_schema_terminates(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        child = {"type": "array", "items": ref}
        self.assert_diff(
            _response(ref, Node=_object({"children": child, "id": STRING})),
            _response(ref, Node=_object({"children": child})),
            [(f"responses.200.{JSON}.id", "property_removed", True)],
        )

    def test_read_only_and_write_only_properties(self) -> None:
        read_only = _object({"id": {"type": "string", "readOnly": True}}, ["id"])
        write_only = _object({"pw": {"type": "string", "writeOnly": True}}, ["pw"])
        self.assert_diff(_request(_object({})), _request(read_only), [])
        self.assert_diff(_response(write_only), _response(_object({})), [])


class TestResultAndErrors(DiffTestCase):
    def test_order_is_independent_of_key_order(self) -> None:
        base = _spec({"/b": {"get": {}, "delete": {}}, "/a": {"get": {}}, "/c": {"get": {}}})
        parameters = [
            {"name": name, "in": "query", "required": True} for name in ("z", "a")
        ]
        candidate = _spec({"/c": {"get": {"parameters": parameters}}, "/b": {}})
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in diff.changes],
            [
                ("/a", "", ""),
                ("/b", "delete", ""),
                ("/b", "get", ""),
                ("/c", "get", "parameters.query.a"),
                ("/c", "get", "parameters.query.z"),
            ],
        )
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        reordered["paths"]["/c"]["get"]["parameters"].reverse()
        self.assertEqual(compare_openapi(base, reordered), diff)

    def test_inputs_are_not_modified(self) -> None:
        base, candidate = _request(_object({"a": STRING})), _request(_object({}, ["b"]))
        copies = copy.deepcopy((base, candidate))
        compare_openapi(base, candidate)
        self.assertEqual((base, candidate), copies)

    def test_to_dict(self) -> None:
        change = ApiChange("/a", "", "", "path_added", False, "path /a was added")
        self.assertEqual(OpenApiDiff((change,)).to_dict(), {
            "has_breaking_changes": False,
            "changes": [{
                "path": "/a", "method": "", "location": "", "kind": "path_added",
                "breaking": False, "message": "path /a was added",
            }],
        })

    def test_invalid_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, None)
        for bad in (
            {"paths": []},
            _spec({"/a": "nope"}),
            _spec({"/a": {"post": []}}),
            _spec({"/a": {"post": {"parameters": {}}}}),
            _spec({"/a": {"post": {"parameters": [{"name": "x"}]}}}),
            _request({"$ref": "#/components/schemas/Missing"}),
            _request({"$ref": "other.json#/X"}),
            _request({"properties": []}),
            _request({"required": True}),
            _request({"required": [{}]}),
            _request({"type": [{}]}),
            _spec({1: {}}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_openapi(_request({}), bad)


if __name__ == "__main__":
    unittest.main()
