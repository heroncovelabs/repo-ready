import copy
import unittest

from repo_ready.openapi_diff_d25o6b_114 import OpenApiDiffReport, diffOpenApi


def _doc(**overrides):
    base = {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "string"},
                                            "email": {"type": "string"},
                                        },
                                        "required": ["id"],
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
        },
    }
    base.update(overrides)
    return base


def _kinds(report: OpenApiDiffReport):
    return [(c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diffOpenApi(_doc(), _doc())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_report_type(self) -> None:
        self.assertIsInstance(diffOpenApi(_doc(), _doc()), OpenApiDiffReport)

    def test_non_dict_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            diffOpenApi(None, _doc())
        with self.assertRaises(TypeError):
            diffOpenApi(_doc(), [])

    def test_empty_documents(self) -> None:
        report = diffOpenApi({}, {})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]["post"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("endpoint_removed", True)])
        self.assertEqual(report.changes[0].method, "post")
        self.assertEqual(report.changes[0].path, "/users")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_reports_every_method(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(
            [(c.kind, c.method) for c in report.changes],
            [("endpoint_removed", "get"), ("endpoint_removed", "post")],
        )
        self.assertTrue(all(c.breaking for c in report.changes))

    def test_removed_response_status_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]["get"]["responses"]["200"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("response_removed", True)])
        self.assertEqual(report.changes[0].location, "responses.200")

    def test_removed_parameter_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]["get"]["parameters"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_removed", True)])
        self.assertEqual(report.changes[0].location, "parameters.query.limit")

    def test_removed_response_property_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["properties"]["email"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("property_removed", True)])
        self.assertIn("email", report.changes[0].detail)

    def test_removed_request_property_is_not_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["name"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("property_removed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_media_type_is_breaking(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]["get"]["responses"]["200"]["content"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("media_type_removed", True)])


class TestAdditiveChanges(unittest.TestCase):
    def test_added_endpoint_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("endpoint_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_parameter_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_field_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("property_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["createdAt"] = {"type": "string"}
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("property_added", False)])

    def test_added_response_status_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["get"]["responses"]["404"] = {"description": "missing"}
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("response_added", False)])

    def test_added_media_type_is_non_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/xml"] = {}
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("media_type_added", False)])


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])
        self.assertEqual(report.changes[0].location, "parameters.query.tenant")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_to_required_param_is_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("parameter_required", True)])

    def test_required_to_optional_param_is_non_breaking(self) -> None:
        base = _doc()
        base["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diffOpenApi(base, _doc())
        self.assertEqual(_kinds(report), [("parameter_relaxed", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameters_are_always_required(self) -> None:
        base = _doc()
        base["paths"]["/users/{id}"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        cand = copy.deepcopy(base)
        cand["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "schema": {"type": "string"}},
        ]
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_added_required", True)])
        self.assertEqual(report.changes[0].location, "parameters.path.id")

    def test_path_level_parameters_are_merged(self) -> None:
        base = _doc()
        base["paths"]["/users"]["parameters"] = [
            {"name": "trace", "in": "header", "required": False, "schema": {"type": "string"}}
        ]
        cand = copy.deepcopy(base)
        cand["paths"]["/users"]["parameters"][0]["required"] = True
        report = diffOpenApi(base, cand)
        # path-level parameters apply to every operation under the path
        self.assertEqual(
            [(c.method, c.kind, c.location) for c in report.changes],
            [("get", "parameter_required", "parameters.header.trace"),
             ("post", "parameter_required", "parameters.header.trace")],
        )

    def test_new_required_request_body_is_breaking(self) -> None:
        cand = _doc()
        cand["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("request_body_required", True)])


class TestRequestFieldsAndEnums(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["email"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("required_added", True)])
        self.assertEqual(report.changes[0].location,
                         "requestBody.content.application/json.schema.properties.email")

    def test_existing_request_field_made_required_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"] = ["name"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("required_added", True)])

    def test_request_field_no_longer_required_is_non_breaking(self) -> None:
        base = _doc()
        base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        report = diffOpenApi(base, _doc())
        self.assertEqual(_kinds(report), [("required_removed", False)])

    def test_response_required_field_added_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["createdAt"] = {"type": "string"}
        schema["required"] = ["id", "createdAt"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("required_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_required_field_removed_is_breaking(self) -> None:
        base = _doc()
        base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["required"] = ["id", "email"]
        report = diffOpenApi(base, _doc())
        self.assertEqual(_kinds(report), [("required_removed", True)])

    def test_enum_narrowed_in_request_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "user"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertIn("'guest'", report.changes[0].detail)

    def test_enum_narrowed_in_response_is_breaking(self) -> None:
        base = _doc()
        base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["enum"] = ["a", "b"]
        cand = copy.deepcopy(base)
        cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["enum"] = ["a"]
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_enum_widened_is_non_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"].append("owner")
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_enum_introduced_is_breaking_and_enum_dropped_is_not(self) -> None:
        introduced = _doc()
        introduced["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["enum"] = ["x"]
        self.assertEqual(_kinds(diffOpenApi(_doc(), introduced)), [("enum_narrowed", True)])
        self.assertEqual(_kinds(diffOpenApi(introduced, _doc())), [("enum_widened", False)])

    def test_type_narrowed_is_breaking(self) -> None:
        cand = _doc()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["name"]["type"] = ["string", "null"]
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("type_widened", False)])
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["name"]["type"] = "integer"
        report = diffOpenApi(_doc(), cand)
        self.assertEqual(_kinds(report), [("type_narrowed", True), ("type_widened", False)])


class TestNestedSchemas(unittest.TestCase):
    def _nested(self, inner: dict) -> dict:
        doc = _doc()
        doc["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"] = {
            "type": "object",
            "properties": inner,
        }
        return doc

    def test_nested_new_required_field_is_breaking(self) -> None:
        base = self._nested({"zip": {"type": "string"}})
        cand = self._nested({"zip": {"type": "string"}, "city": {"type": "string"}})
        cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]["required"] = ["city"]
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("required_added", True)])
        self.assertTrue(report.changes[0].location.endswith("properties.address.properties.city"))

    def test_nested_optional_field_added_is_non_breaking(self) -> None:
        base = self._nested({"zip": {"type": "string"}})
        cand = self._nested({"zip": {"type": "string"}, "city": {"type": "string"}})
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("property_added", False)])
        self.assertTrue(report.changes[0].location.endswith("properties.address.properties.city"))

    def test_nested_enum_narrowed_is_breaking(self) -> None:
        base = self._nested({"country": {"type": "string", "enum": ["US", "CA", "MX"]}})
        cand = self._nested({"country": {"type": "string", "enum": ["US", "CA"]}})
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertTrue(report.changes[0].location.endswith("properties.address.properties.country"))

    def test_array_items_schema_diff(self) -> None:
        base = _doc()
        base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}},
        }
        cand = copy.deepcopy(base)
        del cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["tag"]
        report = diffOpenApi(base, cand)
        self.assertEqual(_kinds(report), [("property_removed", True)])
        self.assertIn("items.properties.tag", report.changes[0].location)


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        cand = _doc()
        del cand["paths"]["/users"]["post"]
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        cand["paths"]["/accounts"] = {"delete": {"responses": {"204": {"description": "gone"}}}}
        cand["paths"]["/zeta"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = diffOpenApi(_doc(), cand)
        second = diffOpenApi(_doc(), cand)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind, c.detail) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)

    def test_inputs_are_not_mutated(self) -> None:
        base, cand = _doc(), _doc()
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        snapshot = copy.deepcopy((base, cand))
        diffOpenApi(base, cand)
        self.assertEqual((base, cand), snapshot)


if __name__ == "__main__":
    unittest.main()
