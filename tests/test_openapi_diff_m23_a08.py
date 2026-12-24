import copy
import unittest

from repo_ready.openapi_diff_m23_a08 import BREAKING_KINDS, ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}}
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "invalid"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                    },
                },
            },
            "NewUser": {
                "type": "object",
                "required": ["email"],
                "properties": {
                    "email": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    "address": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
        }
    },
}


def _kinds(report):
    return [(change.kind, change.endpoint, change.location) for change in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.schemas = self.candidate["components"]["schemas"]

    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("path_removed", "/users/{id}", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_operation_is_not(self):
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.endpoint, change.breaking) for change in report.changes],
            [("operation_added", "GET /users/{id}", False), ("operation_removed", "POST /users", True)],
        )

    def test_added_path_is_not_breaking(self):
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("path_added", "/health", "")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.location, change.breaking) for change in report.changes],
            [("response_removed", "responses.400", True), ("response_added", "responses.409", False)],
        )

    def test_newly_required_parameter_is_breaking(self):
        operation = self.candidate["paths"]["/users"]["get"]
        operation["parameters"][0]["required"] = True
        operation["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("parameter_added_required", "GET /users", "parameters.header.X-Tenant"),
                ("parameter_became_required", "GET /users", "parameters.query.limit"),
            ],
        )
        self.assertTrue(all(change.breaking for change in report.changes))

    def test_added_optional_parameter_is_not_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("parameter_added_optional", "GET /users", "parameters.query.offset")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_level_parameter_is_breaking(self):
        del self.candidate["paths"]["/users/{id}"]["parameters"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("parameter_removed", "DELETE /users/{id}", "parameters.path.id")])
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        self.candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("request_body_became_required", "POST /users", "request")])
        self.assertTrue(report.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        self.schemas["NewUser"]["properties"]["name"] = {"type": "string"}
        self.schemas["NewUser"]["required"] = ["email", "name", "role"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("request_property_added_required", "POST /users", "request.application/json.name"),
                ("request_property_became_required", "POST /users", "request.application/json.role"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self):
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        self.schemas["User"]["properties"]["createdAt"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("response_property_added_optional", "GET /users", "responses.200.application/json[].createdAt"),
                ("request_property_added_optional", "POST /users", "request.application/json.nickname"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        role = self.schemas["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member"]
        self.assertTrue(diff_openapi(BASE, self.candidate).has_breaking_changes)
        role["enum"] = ["admin", "member", "guest", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("enum_widened", "POST /users", "request.application/json.role")])
        self.assertFalse(report.has_breaking_changes)

    def test_nested_schema_diffs_are_reported_with_their_location(self):
        self.schemas["User"]["properties"]["address"]["properties"].pop("zip")
        self.schemas["NewUser"]["properties"]["address"]["properties"]["country"] = {"type": "string"}
        self.schemas["NewUser"]["properties"]["address"]["required"] = ["country"]
        self.schemas["NewUser"]["properties"]["address"]["properties"]["city"] = {"type": "integer"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.location, change.breaking) for change in report.changes],
            [
                ("response_property_removed", "responses.200.application/json[].address.zip", True),
                ("type_changed", "request.application/json.address.city", True),
                ("request_property_added_required", "request.application/json.address.country", True),
            ],
        )

    def test_response_property_removal_and_optionality_are_breaking(self):
        del self.schemas["User"]["properties"]["email"]
        self.schemas["User"]["required"] = []
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [change.kind for change in report.changes],
            ["response_property_removed", "response_property_became_optional"],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        base = {
            "paths": {
                "/tree": {
                    "get": {
                        "responses": {
                            "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
                        },
                    }
                }
            },
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        report = diff_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("response_property_removed", "GET /tree", "responses.200.application/json.label")])

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(BASE, copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(change.endpoint, change.location, change.kind) for change in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(keys), 4)

    def test_report_serializes_with_gate_verdict(self):
        del self.candidate["paths"]["/users"]["get"]
        report = diff_openapi(BASE, self.candidate)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes[0], ApiChange)
        self.assertEqual(
            report.to_dict(),
            {
                "changes": [
                    {
                        "kind": "operation_removed",
                        "breaking": True,
                        "endpoint": "GET /users",
                        "location": "",
                        "message": "GET /users: operation was removed",
                    }
                ],
                "has_breaking_changes": True,
            },
        )
        self.assertEqual(report.breaking_changes, report.changes)
        self.assertIn("operation_removed", BREAKING_KINDS)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)


if __name__ == "__main__":
    unittest.main()
