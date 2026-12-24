import copy
import unittest

from repo_ready.openapi_diff_m23_c08 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _kinds(report):
    return [(change.kind, change.breaking) for change in report.changes]


def _body(schema):
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def _response(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _doc(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": _response(
                    {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
                    }
                ),
            },
            "post": {
                **_body(
                    {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                        },
                    }
                ),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


class TestIdenticalDocuments(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_empty_documents_have_no_changes(self):
        report = compare_openapi({}, {"paths": {}})
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes, ())

    def test_non_mapping_documents_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", {})
        with self.assertRaises(TypeError):
            compare_openapi({}, None)

    def test_non_mapping_paths_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi({"paths": []}, {})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking_per_method(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "endpoint_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/users/{id}", "delete"))

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.path, c.method) for c in report.changes],
            [("endpoint_removed", "/users", "post")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_without_operations_reports_none_method(self):
        base = _doc({"/ping": {"parameters": []}})
        report = compare_openapi(base, _doc())
        self.assertEqual(len(report.changes), 1)
        self.assertIsNone(report.changes[0].method)
        self.assertTrue(report.changes[0].breaking)

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]["responses"]["204"]
        base = copy.deepcopy(BASE)
        base["paths"]["/users/{id}"]["delete"]["responses"]["404"] = {"description": "no"}
        candidate["paths"]["/users/{id}"]["delete"]["responses"] = {}
        report = compare_openapi(base, candidate)
        kinds = [(c.kind, c.location) for c in report.changes]
        self.assertIn(("response_status_removed", "response 404"), kinds)
        self.assertIn(("response_status_removed", "response 204"), kinds)
        self.assertTrue(all(c.breaking for c in report.changes))

    def test_removed_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["name"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.kind, "response_property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "response 200 application/json.properties.name")

    def test_response_property_added_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        props = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]
        props["email"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("response_property_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["role"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_endpoint_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/groups"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.path, c.method) for c in report.changes],
            [
                ("endpoint_added", "/groups", "get"),
                ("endpoint_added", "/users", "put"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])
        self.assertEqual(report.changes[0].location, "parameter query:tenant")
        self.assertTrue(report.has_breaking_changes)

    def test_existing_optional_param_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])
        self.assertEqual(report.changes[0].location, "parameter query:limit")

    def test_new_optional_param_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "required": False, "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_param_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_param_is_required_and_overridable(self):
        base = _doc({"/a/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
            "get": {"parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}]},
        }})
        candidate = copy.deepcopy(base)
        # Operation-level override of the same (in, name) key does not change requiredness.
        candidate["paths"]["/a/{id}"]["get"]["parameters"][0]["schema"] = {"type": "integer"}
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [])

    def test_same_name_different_location_is_a_different_parameter(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "limit", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])
        self.assertEqual(report.changes[0].location, "parameter header:limit")

    def test_parameter_refs_are_resolved(self):
        base = _doc(
            {"/x": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}],
                            "responses": {"200": {"description": "ok"}}}}},
            components={"parameters": {"Limit": {"name": "limit", "in": "query",
                                                 "schema": {"type": "integer"}}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])


class TestRequestSchemaFields(unittest.TestCase):
    def test_newly_required_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["required"].append("role")
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(
            report.changes[0].location,
            "request application/json.properties.role",
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertIn("email", report.changes[0].message)

    def test_additive_optional_field_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_relaxed_required_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["required"] = []
        report = compare_openapi(BASE, candidate)
        self.assertEqual(report.changes, ())

    def test_new_endpoint_required_body_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["put"] = {
            **_body({"type": "object", "required": ["id"],
                     "properties": {"id": {"type": "string"}}}),
            "responses": {"200": {"description": "ok"}},
        }
        report = compare_openapi(BASE, candidate)
        # A new operation breaks no existing client, so its required body fields are not reported.
        self.assertEqual(_kinds(report), [("endpoint_added", False)])


class TestEnums(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["role"]["enum"] = ["admin", "user"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("'guest'", report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["role"]["enum"].append("owner")
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_introduced_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["name"]["enum"] = ["a"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_enum_dropped_is_non_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["role"]["enum"]
        report = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_narrowed_query_param_enum_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {
            "type": "string", "enum": ["a", "b"]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertEqual(report.changes[0].location, "parameter query:limit")


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner):
        return _doc({"/orders": {"post": {
            **_body({"type": "object", "properties": {"address": inner}}),
            "responses": {"200": {"description": "ok"}},
        }}})

    def test_nested_required_field_is_breaking(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._nested({"type": "object", "required": ["zip"],
                                  "properties": {"zip": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertEqual(
            report.changes[0].location,
            "request application/json.properties.address.properties.zip",
        )

    def test_nested_optional_field_is_non_breaking(self):
        base = self._nested({"type": "object", "properties": {"zip": {"type": "string"}}})
        candidate = self._nested({"type": "object", "properties": {
            "zip": {"type": "string"}, "city": {"type": "string"}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_added", False)])
        self.assertEqual(
            report.changes[0].location,
            "request application/json.properties.address.properties.city",
        )

    def test_nested_enum_narrowed_is_breaking(self):
        base = self._nested({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["home", "work"]}}})
        candidate = self._nested({"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["home"]}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_array_items_are_walked(self):
        base = self._nested({"type": "array", "items": {
            "type": "object", "properties": {"sku": {"type": "string"}}}})
        candidate = self._nested({"type": "array", "items": {
            "type": "object", "required": ["sku"], "properties": {"sku": {"type": "string"}}}})
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])
        self.assertTrue(report.changes[0].location.endswith("items.properties.sku"))

    def test_removed_nested_response_property_is_breaking(self):
        def doc(inner_props):
            return _doc({"/me": {"get": {"responses": {"200": {
                "description": "ok",
                "content": {"application/json": {"schema": {
                    "type": "object",
                    "properties": {"profile": {"type": "object", "properties": inner_props}},
                }}},
            }}}}})

        report = compare_openapi(
            doc({"bio": {"type": "string"}, "age": {"type": "integer"}}),
            doc({"bio": {"type": "string"}}),
        )
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertEqual(
            report.changes[0].location,
            "response 200 application/json.properties.profile.properties.age",
        )

    def test_schema_refs_are_resolved_per_side(self):
        base = _doc({"/x": {"post": {
            **_body({"$ref": "#/components/schemas/User"}),
            "responses": {"200": {"description": "ok"}},
        }}}, components={"schemas": {"User": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["required"] = ["name"]
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])

    def test_cyclic_refs_terminate(self):
        schema = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _doc({"/n": {"post": {**_body({"$ref": "#/components/schemas/Node"}),
                                     "responses": {"200": {"description": "ok"}}}}},
                    components={"schemas": {"Node": schema}})
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["required"] = ["child"]
        report = compare_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_required", True)])


class TestReportContract(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["get"]
        candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["required"].append("role")
        first = compare_openapi(BASE, candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method or "", c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys, key=lambda k: (k[0], k[1] and ["get", "put", "post", "delete"].index(k[1]) if k[1] else -1, k[2], k[3])))
        self.assertEqual(
            [c.path for c in first.changes],
            ["/users", "/users", "/users/{id}"],
        )

    def test_breaking_changes_property_filters(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "schema": {"type": "string"}})
        report = compare_openapi(BASE, candidate)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual([c.kind for c in report.breaking_changes], ["endpoint_removed"])

    def test_to_dict_round_trip(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        data = compare_openapi(BASE, candidate).to_dict()
        self.assertIs(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(data["changes"][0]["method"], "delete")

    def test_kind_constants_are_consistent(self):
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertEqual(len(set(CHANGE_KINDS)), len(CHANGE_KINDS))

    def test_report_and_change_are_frozen_dataclasses(self):
        report = OpenApiDiffReport()
        self.assertFalse(report.has_breaking_changes)
        change = OpenApiChange("endpoint_added", False, "/x", "get", "", "GET operation added")
        with self.assertRaises(AttributeError):
            change.kind = "other"


if __name__ == "__main__":
    unittest.main()
