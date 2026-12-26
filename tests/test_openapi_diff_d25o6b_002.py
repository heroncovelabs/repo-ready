import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6b_002 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    ComparisonResult,
    compare_openapi_specs,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _kinds(result):
    return [(c.kind, c.path, c.method, c.status, c.location, c.name) for c in result.changes]


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}]},
            "post": {},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {},
            "delete": {},
        },
        "/health": {"get": {}},
    }
)


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = compare_openapi_specs(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents_have_no_changes(self) -> None:
        result = compare_openapi_specs({"openapi": "3.1.0"}, _spec({}))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        result = compare_openapi_specs(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(result.changes, ())

    def test_result_type_and_to_dict(self) -> None:
        result = compare_openapi_specs(BASE, BASE)
        self.assertIsInstance(result, ComparisonResult)
        self.assertEqual(
            result.to_dict(), {"has_breaking_changes": False, "changes": []}
        )


class TestPathsAndOperations(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        result = compare_openapi_specs(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _kinds(result), [("path_removed", "/health", None, None, None, None)]
        )
        change = result.changes[0]
        self.assertIsInstance(change, ChangeRecord)
        self.assertEqual(change.message, "path /health was removed")
        self.assertTrue(change.breaking)

    def test_removed_operation_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            _kinds(result), [("operation_removed", "/users", "post", None, None, None)]
        )
        self.assertEqual(result.changes[0].breaking, True)
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        after["paths"]["/health"]["head"] = {}
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            _kinds(result),
            [
                ("operation_added", "/health", "head", None, None, None),
                ("path_added", "/orders", None, None, None, None),
            ],
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(len(result.non_breaking_changes), 2)
        self.assertEqual(result.breaking_changes, ())

    def test_removed_path_reports_only_the_path(self) -> None:
        result = compare_openapi_specs(BASE, _spec({}))
        self.assertEqual(
            [c.kind for c in result.changes],
            ["path_removed", "path_removed", "path_removed"],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "token", "in": "header", "required": True}
        )
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            _kinds(result),
            [("parameter_required", "/users", "get", None, "header", "token")],
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.changes[0].message,
            "GET /users now requires header parameter 'token'",
        )

    def test_optional_parameter_that_becomes_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            _kinds(result),
            [("parameter_required", "/users", "get", None, "query", "limit")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query"}
        )
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            _kinds(result), [("parameter_added", "/users", "get", None, "query", "q")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_required_flag_removed_is_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query", "required": True},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("parameter_removed", "/a", "get", None, "query", "x")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query"},
        ]}}})
        after = _spec({"/a": {"get": {}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("parameter_removed", "/a", "get", None, "query", "x")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        before = _spec({"/a/{id}": {"get": {}}})
        after = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("parameter_required", "/a/{id}", "get", None, "path", "id")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users/{id}"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            [(c.method, c.name) for c in result.changes],
            [("get", "tenant"), ("delete", "tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_via_ref_is_resolved(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/P"}]}}},
                       components={"parameters": {"P": {"name": "x", "in": "query"}}})
        after = copy.deepcopy(before)
        after["components"]["parameters"]["P"]["required"] = True
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("parameter_required", "/a", "get", None, "query", "x")]
        )

    def test_same_name_different_location_is_a_different_parameter(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query"},
            {"name": "x", "in": "header", "required": True},
        ]}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("parameter_required", "/a", "get", None, "header", "x")]
        )


class TestRequestBodies(unittest.TestCase):
    def _post(self, schema, components=None):
        spec = _spec({"/pets": {"post": {"requestBody": _json_body(schema)}}})
        if components is not None:
            spec["components"] = components
        return spec

    def test_newly_required_request_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_required", "/pets", "post", None, "request_body", "name")],
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.changes[0].message,
            "POST /pets request field 'name' is now required",
        )

    def test_new_required_request_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {}})
        after = self._post({
            "type": "object",
            "properties": {"age": {"type": "integer"}},
            "required": ["age"],
        })
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_required", "/pets", "post", None, "request_body", "age")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "nickname": {"type": "string"},
            },
        })
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_added", "/pets", "post", None, "request_body", "nickname")],
        )
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            result.changes[0].message,
            "POST /pets request field 'nickname' was added",
        )

    def test_removed_request_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({"type": "object", "properties": {}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_removed", "/pets", "post", None, "request_body", "name")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_request_field_that_becomes_optional_is_non_breaking(self) -> None:
        before = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        after = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(result.changes, ())

    def test_request_body_via_components_ref_is_resolved(self) -> None:
        components = {"schemas": {"Pet": {"type": "object", "properties": {"n": {"type": "string"}}}}}
        before = self._post({"$ref": "#/components/schemas/Pet"}, components)
        after_components = copy.deepcopy(components)
        after_components["schemas"]["Pet"]["required"] = ["n"]
        after = self._post({"$ref": "#/components/schemas/Pet"}, after_components)
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_required", "/pets", "post", None, "request_body", "n")],
        )

    def test_media_types_present_on_one_side_only_are_ignored(self) -> None:
        before = _spec({"/a": {"post": {"requestBody": _json_body({"type": "object"})}}})
        after = _spec({"/a": {"post": {"requestBody": {"content": {
            "application/xml": {"schema": {"type": "object", "required": ["x"],
                                             "properties": {"x": {}}}},
        }}}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(result.changes, ())


class TestResponses(unittest.TestCase):
    def _get(self, schema, status="200"):
        return _spec({"/pets": {"get": {"responses": {
            status: {"description": "ok", **_json_body(schema)},
        }}}})

    def test_removed_status_code_is_breaking(self) -> None:
        before = _spec({"/pets": {"get": {"responses": {"200": {}, "404": {}}}}})
        after = _spec({"/pets": {"get": {"responses": {"200": {}}}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("response_status_removed", "/pets", "get", "404", None, None)]
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.changes[0].message, "GET /pets no longer returns status 404"
        )

    def test_added_status_code_is_non_breaking(self) -> None:
        before = _spec({"/pets": {"get": {"responses": {"200": {}}}}})
        after = _spec({"/pets": {"get": {"responses": {"200": {}, "500": {}}}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result), [("response_status_added", "/pets", "get", "500", None, None)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"},
        }})
        after = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "/pets", "get", "200", "response_body", "name")],
        )
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            result.changes[0].message,
            "GET /pets response response_body property 'name' was removed",
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        after = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "tag": {"type": "string"},
        }})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("response_property_added", "/pets", "get", "200", "response_body", "tag")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_response_fields_never_produce_required_changes(self) -> None:
        before = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        after = self._get({"type": "object", "properties": {"id": {"type": "integer"}},
                           "required": ["id"]})
        self.assertEqual(compare_openapi_specs(before, after).changes, ())

    def test_removed_response_under_other_status_keeps_its_status(self) -> None:
        before = _spec({"/a": {"get": {"responses": {
            "200": _json_body({"type": "object", "properties": {"x": {}}}),
            "201": _json_body({"type": "object", "properties": {"y": {}}}),
        }}}})
        after = _spec({"/a": {"get": {"responses": {
            "200": _json_body({"type": "object", "properties": {"x": {}}}),
            "201": _json_body({"type": "object", "properties": {}}),
        }}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "/a", "get", "201", "response_body", "y")],
        )


class TestEnums(unittest.TestCase):
    def test_narrowed_response_enum_is_breaking_by_removed_value(self) -> None:
        before = _spec({"/a": {"get": {"responses": {"200": _json_body(
            {"type": "string", "enum": ["a", "b", "c"]})}}}})
        after = _spec({"/a": {"get": {"responses": {"200": _json_body(
            {"type": "string", "enum": ["a", "c"]})}}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(len(result.changes), 1)
        change = result.changes[0]
        self.assertEqual(change.kind, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            change.message,
            "GET /a response_body body enum lost values ['b']",
        )

    def test_widened_enum_is_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"responses": {"200": _json_body(
            {"type": "string", "enum": ["a"]})}}}})
        after = _spec({"/a": {"get": {"responses": {"200": _json_body(
            {"type": "string", "enum": ["a", "b"]})}}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(result.changes, ())

    def test_unrestricted_schema_becoming_enum_is_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string"}},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "sort", "in": "query", "schema": {"type": "string", "enum": ["asc"]}},
        ]}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", "/a", "get", None, "query", "sort")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "fmt", "in": "query", "schema": {"enum": ["json", "xml"]}},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "fmt", "in": "query", "schema": {"enum": ["json"]}},
        ]}}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", "/a", "get", None, "query", "fmt")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_enum_constraint_is_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "fmt", "in": "query", "schema": {"enum": ["json"]}},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "fmt", "in": "query", "schema": {"type": "string"}},
        ]}}})
        self.assertEqual(compare_openapi_specs(before, after).changes, ())


class TestNestedSchemas(unittest.TestCase):
    def _body(self, schema):
        return _spec({"/orders": {"post": {"requestBody": _json_body(schema)}}})

    def test_nested_new_required_field_is_breaking_with_dotted_name(self) -> None:
        before = self._body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}},
        }})
        after = self._body({"type": "object", "properties": {
            "address": {"type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        "required": ["zip"]},
        }})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_required", "/orders", "post", None, "request_body", "address.zip")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_added_optional_field_is_non_breaking(self) -> None:
        before = self._body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"city": {"type": "string"}}},
        }})
        after = self._body({"type": "object", "properties": {
            "address": {"type": "object", "properties": {
                "city": {"type": "string"}, "zip": {"type": "string"}}},
        }})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_added", "/orders", "post", None, "request_body", "address.zip")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_nested_removed_response_property_is_breaking(self) -> None:
        def spec(inner):
            return _spec({"/o": {"get": {"responses": {"200": _json_body({
                "type": "object", "properties": {"owner": {
                    "type": "object", "properties": inner}}})}}}})
        before = spec({"id": {"type": "integer"}, "email": {"type": "string"}})
        after = spec({"id": {"type": "integer"}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "/o", "get", "200", "response_body", "owner.email")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_array_item_fields_are_compared(self) -> None:
        before = self._body({"type": "array", "items": {"type": "object", "properties": {
            "sku": {"type": "string"}}}})
        after = self._body({"type": "array", "items": {"type": "object", "properties": {
            "sku": {"type": "string"}}, "required": ["sku"]}})
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("request_field_required", "/orders", "post", None, "request_body", "[].sku")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_ref_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {
            "name": {"type": "string"},
            "child": {"$ref": "#/components/schemas/Node"},
        }}
        before = _spec({"/n": {"get": {"responses": {"200": _json_body(
            {"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}})
        after = copy.deepcopy(before)
        after["components"]["schemas"]["Node"]["properties"].pop("name")
        result = compare_openapi_specs(before, after)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "/n", "get", "200", "response_body", "name")],
        )


class TestClassification(unittest.TestCase):
    def test_breaking_and_non_breaking_labels(self) -> None:
        self.assertEqual(BREAKING, "breaking")
        self.assertEqual(NON_BREAKING, "non-breaking")

    def test_each_change_carries_its_classification(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        after["paths"]["/orders"] = {"get": {}}
        result = compare_openapi_specs(BASE, after)
        self.assertEqual(
            [c.breaking for c in result.changes], [True, False]
        )
        self.assertEqual(
            [c.kind for c in result.breaking_changes], ["path_removed"]
        )
        self.assertEqual(
            [c.kind for c in result.non_breaking_changes], ["path_added"]
        )

    def test_changes_are_sorted_deterministically(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        del after["paths"]["/users"]["post"]
        after["paths"]["/users/{id}"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        forward = compare_openapi_specs(BASE, after)
        reverse = compare_openapi_specs(BASE, copy.deepcopy(after))
        self.assertEqual(forward, reverse)
        self.assertEqual(
            [c.path for c in forward.changes],
            ["/health", "/users", "/users/{id}", "/users/{id}"],
        )
        self.assertEqual(
            [c.method for c in forward.changes[2:]], ["get", "delete"]
        )


ABASE = _spec({"/a": {"get": {}}})


class TestInputErrors(unittest.TestCase):
    def test_invalid_json_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs("{not json", BASE)

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi_specs([], BASE)
        with self.assertRaises(TypeError):
            compare_openapi_specs(BASE, 5)

    def test_missing_or_non_3x_version_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs({"paths": {}}, BASE)
        with self.assertRaises(ValueError):
            compare_openapi_specs(BASE, {"openapi": "2.0", "paths": {}})

    def test_non_object_paths_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs(BASE, _spec([]))

    def test_non_object_path_item_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi_specs(BASE, _spec({"/a": "get"}))

    def test_unsupported_parameter_location_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "body"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(ABASE, bad)

    def test_parameter_without_name_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(ABASE, bad)

    def test_non_local_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/x"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(ABASE, bad)

    def test_unresolved_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(ABASE, bad)

    def test_malformed_required_list_raises_value_error(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _json_body({"type": "object"})}}})
        bad = _spec({"/a": {"post": {"requestBody": _json_body(
            {"type": "object", "required": "name", "properties": {}})}}})
        with self.assertRaises(ValueError):
            compare_openapi_specs(base, bad)


if __name__ == "__main__":
    unittest.main()
