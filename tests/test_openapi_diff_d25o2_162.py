import copy
import unittest

from repo_ready.openapi_diff_d25o2_162 import DiffResult, diff_openapi


def _spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {
                            "name": "status",
                            "in": "query",
                            "schema": {"type": "string", "enum": ["active", "disabled"]},
                        },
                    ],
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
                                "schema": {"$ref": "#/components/schemas/NewUser"}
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
                        "name": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
                        },
                    },
                },
                "NewUser": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                },
            }
        },
    }


def _kinds(result: DiffResult) -> list[tuple[str, bool, str, str | None, str]]:
    return [(c.kind, c.breaking, c.path, c.method, c.location) for c in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("endpoint_removed", True, "/users/{id}", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_is_non_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("endpoint_added", False, "/teams", None, "")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("method_removed", True, "/users", "post", "")])

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_status_removed", True, "/users", "post", "responses.400"),
                ("response_status_added", False, "/users", "post", "responses.409"),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("required_parameter_added", True, "/users", "get", "parameters.header.tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("parameter_became_required", True, "/users", "get", "parameters.query.limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query"}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_parameter_added", False, "/users", "get", "parameters.query.sort")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["active"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("enum_narrowed", True, "/users", "get", "parameters.query.status")],
        )

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        self.candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {
            "type": "string"
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "optional_field_added", False, "/users", "post",
                    "requestBody.application/json.nickname",
                )
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        schema = self.candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "required_field_added", True, "/users", "post",
                    "requestBody.application/json.email",
                )
            ],
        )

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        self.candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "field_became_required", True, "/users", "post",
                    "requestBody.application/json.role",
                )
            ],
        )

    def test_enum_narrowed_is_breaking_and_widened_is_not(self) -> None:
        role = self.candidate["components"]["schemas"]["NewUser"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(self.base, self.candidate)
        where = "requestBody.application/json.role"
        self.assertEqual(
            _kinds(result),
            [
                ("enum_narrowed", True, "/users", "post", where),
                ("enum_widened", False, "/users", "post", where),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_nested_request_schema_diff(self) -> None:
        address = self.candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "type_changed", True, "/users", "post",
                    "requestBody.application/json.address.city",
                ),
                (
                    "required_field_added", True, "/users", "post",
                    "requestBody.application/json.address.country",
                ),
            ],
        )

    def test_nested_response_property_removed_is_breaking(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["address"]["properties"]["zip"]
        user["properties"]["email"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "response_property_removed", True, "/users", "get",
                    "responses.200.application/json[].address.zip",
                ),
                (
                    "response_property_added", False, "/users", "get",
                    "responses.200.application/json[].email",
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/accounts", None, "endpoint_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "response_status_removed"),
                ("/users/{id}", None, "endpoint_removed"),
            ],
        )
        self.assertEqual(
            [c.to_dict()["kind"] for c in first.breaking_changes],
            ["required_parameter_added", "response_status_removed", "endpoint_removed"],
        )
        self.assertTrue(first.to_dict()["has_breaking_changes"])

    def test_circular_schema_refs_terminate(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"
        ] = {"$ref": "#/components/schemas/Node"}
        candidate = copy.deepcopy(self.base)
        result = diff_openapi(self.base, candidate)
        self.assertEqual(result.changes, ())

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)

    def test_rejects_remote_refs(self) -> None:
        self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"
        ] = {"$ref": "https://example.com/schema.json"}
        with self.assertRaises(ValueError):
            diff_openapi(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
