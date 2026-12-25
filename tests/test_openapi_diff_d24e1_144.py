import copy
import unittest

from repo_ready.openapi_diff_d24e1_144 import ChangeRecord, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Users", "version": "1.0.0"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewUser"}}},
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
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
                    "profile": {
                        "type": "object",
                        "properties": {"nickname": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def kinds(report):
    return [(change.path, change.method, change.location, change.kind, change.breaking) for change in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, self.candidate)
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/users/{id}"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(kinds(report), [("/users/{id}", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_and_added_operation(self):
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "POST", "", "operation_removed", True),
                ("/users/{id}", "GET", "", "operation_added", False),
            ],
        )

    def test_added_path_is_not_breaking(self):
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(kinds(report), [("/health", "", "", "path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "POST", "responses.400", "response_removed", True),
                ("/users", "POST", "responses.409", "response_added", False),
            ],
        )

    def test_newly_required_parameter_is_breaking(self):
        operation = self.candidate["paths"]["/users"]["get"]
        operation["parameters"][0]["required"] = True
        operation["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "GET", "parameter header:X-Tenant", "required_parameter_added", True),
                ("/users", "GET", "parameter query:limit", "parameter_became_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_added_and_parameter_removed(self):
        self.candidate["paths"]["/users"]["get"]["parameters"] = [{"name": "sort", "in": "query"}]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "GET", "parameter query:limit", "parameter_removed", True),
                ("/users", "GET", "parameter query:sort", "optional_parameter_added", False),
            ],
        )

    def test_path_level_parameter_overridden_by_operation(self):
        self.candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report), [("/users/{id}", "DELETE", "parameter path:id", "request_type_changed", True)]
        )

    def test_additive_optional_fields_are_not_breaking(self):
        schemas = self.candidate["components"]["schemas"]
        schemas["NewUser"]["properties"]["phone"] = {"type": "string"}
        schemas["User"]["properties"]["created_at"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "GET", "responses.200[application/json][].created_at", "response_optional_property_added", False),
                ("/users", "POST", "requestBody[application/json].phone", "request_optional_property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        new_user = self.candidate["components"]["schemas"]["NewUser"]
        new_user["required"] = ["email", "role", "password"]
        new_user["properties"]["password"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "POST", "requestBody[application/json].password", "request_required_property_added", True),
                ("/users", "POST", "requestBody[application/json].role", "request_property_became_required", True),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        role = self.candidate["components"]["schemas"]["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "POST", "requestBody[application/json].role", "request_enum_narrowed", True),
                ("/users", "POST", "requestBody[application/json].role", "request_enum_widened", False),
            ],
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_nested_schema_diffs(self):
        schemas = self.candidate["components"]["schemas"]
        del schemas["User"]["properties"]["address"]["properties"]["zip"]
        schemas["User"]["properties"]["address"]["properties"]["country"] = {"type": "string"}
        schemas["NewUser"]["properties"]["profile"]["required"] = ["nickname"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                (
                    "/users", "GET", "responses.200[application/json][].address.country",
                    "response_optional_property_added", False,
                ),
                ("/users", "GET", "responses.200[application/json][].address.zip", "response_property_removed", True),
                (
                    "/users", "POST", "requestBody[application/json].profile.nickname",
                    "request_property_became_required", True,
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_field_becoming_optional_is_breaking(self):
        self.candidate["components"]["schemas"]["User"]["required"] = []
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [("/users", "GET", "responses.200[application/json][].id", "response_property_became_optional", True)],
        )

    def test_request_body_and_media_type_changes(self):
        post = self.candidate["paths"]["/users"]["post"]
        post["requestBody"]["required"] = False
        post["requestBody"]["content"] = {"application/xml": {"schema": {"type": "object"}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(report),
            [
                ("/users", "POST", "requestBody", "request_body_became_optional", False),
                ("/users", "POST", "requestBody[application/json]", "request_media_type_removed", True),
                ("/users", "POST", "requestBody[application/xml]", "request_media_type_added", False),
            ],
        )

    def test_recursive_schemas_terminate(self):
        node_ref = {"$ref": "#/components/schemas/Node"}
        response = {"content": {"application/json": {"schema": node_ref}}}
        base = {
            "paths": {"/t": {"get": {"responses": {200: response}}}},
            "components": {"schemas": {"Node": {"type": "object", "properties": {"child": node_ref}}}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            kinds(report),
            [("/t", "GET", "responses.200[application/json].label", "response_optional_property_added", False)],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/a"] = {}
        self.candidate["components"]["schemas"]["NewUser"]["properties"]["zeta"] = {"type": "string"}
        self.candidate["components"]["schemas"]["NewUser"]["properties"]["alpha"] = {"type": "string"}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, ChangeRecord) for change in first.changes))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(first.to_dict()["changes"][0]["path"], "/a")

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        broken = copy.deepcopy(BASE)
        broken["components"]["schemas"].pop("User")
        with self.assertRaises(ValueError):
            diff_openapi(BASE, broken)


if __name__ == "__main__":
    unittest.main()
