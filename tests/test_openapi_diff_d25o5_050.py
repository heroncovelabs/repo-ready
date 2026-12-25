import copy
import unittest

from repo_ready.openapi_diff_d25o5_050 import ApiChange, OpenApiDiff, diff_openapi


def base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            },
                        },
                        "404": {"description": "missing"},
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
                                        "role": {"type": "string", "enum": ["admin", "user"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "email": {"type": "string"},
                    },
                }
            }
        },
    }


def kinds(result: OpenApiDiff) -> list[tuple[str, str, str, str]]:
    return [(c.kind, c.path, c.method, c.pointer) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = base_spec()
        self.candidate = copy.deepcopy(self.base)
        self.paths = self.candidate["paths"]
        self.post_schema = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result, OpenApiDiff((), False))

    def test_removed_path_is_breaking(self) -> None:
        del self.paths["/health"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(kinds(result), [("path_removed", "/health", "", "")])
        self.assertTrue(result.changes[0].breaking)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        del self.paths["/users"]["post"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(kinds(result), [("operation_removed", "/users", "post", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self) -> None:
        self.paths["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.paths["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("operation_added", "/health", "head", ""),
                ("path_added", "/teams", "", ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        del self.paths["/users"]["get"]["responses"]["404"]
        self.paths["/users"]["get"]["responses"]["500"] = {"description": "boom"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.pointer, c.breaking) for c in result.changes],
            [
                ("response_status_removed", "response:404", True),
                ("response_status_added", "response:500", False),
            ],
        )

    def test_newly_required_parameter_is_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
        ]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("required_parameter_added", "/users", "get", "parameter:header:X-Tenant"),
                ("parameter_made_required", "/users", "get", "parameter:query:limit"),
            ],
        )
        self.assertTrue(all(change.breaking for change in result.changes))
        self.assertTrue(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_operations(self) -> None:
        self.paths["/health"]["parameters"] = [{"name": "region", "in": "query", "required": True}]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [("required_parameter_added", "/health", "get", "parameter:query:region")],
        )

    def test_optional_additions_are_non_breaking(self) -> None:
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        self.post_schema["properties"]["nickname"] = {"type": "string"}
        self.candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {
            "type": "string"
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                ("optional_parameter_added", "/users", "get", "parameter:query:offset"),
                (
                    "response_field_added",
                    "/users",
                    "get",
                    "response:200:application/json[].avatar",
                ),
                ("request_field_added", "/users", "post", "request:application/json.nickname"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        self.post_schema["properties"]["email"] = {"type": "string"}
        self.post_schema["required"] = ["name", "email", "role"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.pointer) for c in result.changes],
            [
                ("request_field_required_added", "request:application/json.email"),
                ("request_field_made_required", "request:application/json.role"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        self.post_schema["properties"]["role"]["enum"] = ["user", "guest"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in result.changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )
        self.assertIn('"admin"', result.changes[0].message)
        self.assertIn('"guest"', result.changes[1].message)

    def test_removed_response_property_is_breaking(self) -> None:
        del self.candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [("response_field_removed", "/users", "get", "response:200:application/json[].email")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_request_schema_diff(self) -> None:
        address = self.post_schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.pointer) for c in result.changes],
            [
                ("type_changed", "request:application/json.address.city"),
                ("request_field_required_added", "request:application/json.address.zip"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_schema_diff(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        user["properties"]["profile"] = {
            "type": "object",
            "properties": {"bio": {"type": "string"}},
        }
        self.base["components"]["schemas"]["User"]["properties"]["profile"] = {
            "type": "object",
            "properties": {"bio": {"type": "string"}, "age": {"type": "integer"}},
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(result),
            [
                (
                    "response_field_removed",
                    "/users",
                    "get",
                    "response:200:application/json[].profile.age",
                )
            ],
        )

    def test_recursive_schema_terminates(self) -> None:
        for spec in (self.base, self.candidate):
            spec["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        del self.candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [c.pointer for c in result.changes], ["response:200:application/json[].id"]
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.paths["/health"]
        self.paths["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        self.post_schema["properties"]["zeta"] = {"type": "string"}
        self.post_schema["properties"]["alpha"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            kinds(first),
            [
                ("path_added", "/accounts", "", ""),
                ("path_removed", "/health", "", ""),
                ("request_field_added", "/users", "post", "request:application/json.alpha"),
                ("request_field_added", "/users", "post", "request:application/json.zeta"),
            ],
        )

    def test_to_dict(self) -> None:
        del self.paths["/health"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            result.to_dict(),
            {
                "changes": [
                    {
                        "kind": "path_removed",
                        "path": "/health",
                        "method": "",
                        "pointer": "",
                        "breaking": True,
                        "message": "path /health was removed",
                    }
                ],
                "has_breaking_changes": True,
            },
        )
        self.assertIsInstance(result.changes[0], ApiChange)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)

    def test_rejects_remote_ref(self) -> None:
        self.paths["/users"]["get"]["parameters"] = [{"$ref": "other.yaml#/Limit"}]
        with self.assertRaises(ValueError):
            diff_openapi(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
