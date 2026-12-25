import copy
import unittest

from repo_ready.openapi_diff_d25o5_089 import ChangeRecord, DiffResult, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/User"},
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
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "role": {"type": "string", "enum": ["admin", "member"]},
                                    "address": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def kinds(result: DiffResult) -> list[tuple[str, str, str, str, str, bool]]:
    return [
        (c.path, c.method, c.location, c.field, c.kind, c.breaking) for c in result.changes
    ]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(result, DiffResult((), False))

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.paths["/users/{id}"]
        del self.paths["/users"]["get"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", "", "", "operation_removed", True),
                ("/users/{id}", "", "", "", "path_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_not_breaking(self) -> None:
        self.paths["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.paths["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/teams", "", "", "", "path_added", False),
                ("/users/{id}", "get", "", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.paths["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "sort", "in": "query"},
        ]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", "parameters.header.X-Tenant", "",
                 "required_parameter_added", True),
                ("/users", "get", "parameters.query.limit", "",
                 "parameter_became_required", True),
                ("/users", "get", "parameters.query.sort", "",
                 "optional_parameter_added", False),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        del self.paths["/users"]["get"]["parameters"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "get", "parameters.query.limit", "", "parameter_removed", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        self.paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", "responses.200[application/json]", "[].created_at",
                 "property_added", False),
                ("/users", "post", "requestBody[application/json]", "nickname",
                 "property_added", False),
                ("/users", "post", "responses.409", "", "response_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "post", "requestBody[application/json]", "email",
                 "required_property_added", True),
                ("/users", "post", "requestBody[application/json]", "role",
                 "property_became_required", True),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        self.post_body["properties"]["role"]["enum"] = ["member", "guest"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "post", "requestBody[application/json]", "role",
                 "enum_narrowed", True),
                ("/users", "post", "requestBody[application/json]", "role",
                 "enum_widened", False),
            ],
        )
        self.assertIn("'admin'", result.changes[0].message)

    def test_removed_response_property_and_status_are_breaking(self) -> None:
        del self.user["properties"]["email"]
        del self.paths["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", "responses.200[application/json]", "[].email",
                 "property_removed", True),
                ("/users", "post", "responses.400", "", "response_removed", True),
            ],
        )

    def test_removed_request_field_is_not_breaking(self) -> None:
        del self.post_body["properties"]["address"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [("/users", "post", "requestBody[application/json]", "address",
              "property_removed", False)],
        )

    def test_nested_schema_diffs(self) -> None:
        self.post_body["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        self.post_body["properties"]["address"]["required"] = ["zip"]
        self.post_body["properties"]["address"]["properties"]["city"]["type"] = "integer"
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.user["properties"]["profile"]["properties"]["bio"]["enum"] = ["short"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("/users", "get", "responses.200[application/json]", "[].profile.avatar",
                 "property_removed", True),
                ("/users", "get", "responses.200[application/json]", "[].profile.bio",
                 "enum_narrowed", True),
                ("/users", "post", "requestBody[application/json]", "address.city",
                 "type_changed", True),
                ("/users", "post", "requestBody[application/json]", "address.zip",
                 "required_property_added", True),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = copy.deepcopy(BASE)
        for document in (base, self.candidate):
            document["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        del self.user["properties"]["email"]
        result = diff_openapi(base, self.candidate)
        self.assertEqual(
            [(c.field, c.kind) for c in result.changes], [("[].email", "property_removed")]
        )

    def test_results_are_deterministic_and_sorted(self) -> None:
        del self.paths["/users/{id}"]
        self.paths["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.post_body["properties"]["nickname"] = {"type": "string"}
        del self.user["properties"]["id"]
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(first.changes[0].message, "/accounts: path was added")

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
