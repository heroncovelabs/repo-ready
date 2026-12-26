import copy
import unittest

from repo_ready.openapi_diff_d25o6a_150 import OpenApiDiff, diff_openapi


def base_spec() -> dict:
    return {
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
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}, "bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def kinds(diff: OpenApiDiff) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.base = base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking_and_not_expanded(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(kinds(diff), [("/users/{id}", "", "", "path_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation_and_response_are_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["get"]
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(diff),
            [
                ("/users", "get", "", "operation_removed"),
                ("/users", "post", "responses[400]", "response_removed"),
            ],
        )
        self.assertTrue(all(c.breaking for c in diff.changes))

    def test_added_endpoints_and_responses_are_non_breaking(self) -> None:
        self.candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "dup"}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(diff),
            [
                ("/health", "", "", "path_added"),
                ("/users", "post", "responses[409]", "response_added"),
                ("/users/{id}", "get", "", "operation_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        params = self.candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        params.append({"name": "offset", "in": "query"})
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in diff.changes],
            [
                ("parameters[header:X-Tenant]", "required_parameter_added", True),
                ("parameters[query:limit]", "required_parameter_added", True),
                ("parameters[query:offset]", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_path_level_path_parameter_is_always_required(self) -> None:
        self.candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path"}
        ]
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(diff),
            [("/users", "post", "requestBody[application/json].nickname", "request_field_added")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in diff.changes],
            [
                ("requestBody[application/json].email", "request_field_required"),
                ("requestBody[application/json].role", "request_field_required"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_enum_narrowing_is_breaking_and_widening_is_not(self) -> None:
        props = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]
        props["role"]["enum"] = ["member", "guest"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in diff.changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )

    def test_nested_request_schema_diff(self) -> None:
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            kinds(diff),
            [("/users", "post", "requestBody[application/json].address.zip", "request_field_required")],
        )

    def test_nested_response_property_removal_through_ref_is_breaking(self) -> None:
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["bio"]
        profile["properties"]["avatar"] = {"type": "string"}
        diff = diff_openapi(self.base, self.candidate)
        prefix = "responses[200][application/json].items[].profile"
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in diff.changes],
            [
                (f"{prefix}.avatar", "response_property_added", False),
                (f"{prefix}.bio", "response_property_removed", True),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_refs_terminate(self) -> None:
        user = self.base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        self.candidate = copy.deepcopy(self.base)
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_output_is_deterministic_and_sorted(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/a"] = {"get": {}}
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(first.to_dict()["has_breaking_changes"], True)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.base)


if __name__ == "__main__":
    unittest.main()
