import copy
import unittest

from repo_ready.openapi_diff_d25o5_138 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    diff_openapi,
)


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "required": False},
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
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "address": {
                                            "type": "object",
                                            "properties": {
                                                "city": {"type": "string"},
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {}}},
                "delete": {"responses": {"204": {}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple]:
    return [(c.path, c.method, c.target, c.kind, c.severity) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_operation_are_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]["delete"]
        del self.candidate["paths"]["/users"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", None, "", "path_removed", BREAKING),
                ("/users/{id}", "delete", "", "operation_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "response 400", "response_status_removed", BREAKING)],
        )

    def test_added_path_operation_and_status_are_not_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        self.candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/teams", None, "", "path_added", NON_BREAKING),
                ("/users", "post", "response 409", "response_status_added", NON_BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        get = self.candidate["paths"]["/users"]["get"]
        get["parameters"][0]["required"] = True
        get["parameters"].append({"name": "X-Tenant", "in": "header", "required": True})
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameter header:X-Tenant",
                 "required_parameter_added", BREAKING),
                ("/users", "get", "parameter query:limit",
                 "parameter_became_required", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_added_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"$ref": "#/components/parameters/Offset"}
        )
        self.candidate["components"]["parameters"] = {
            "Offset": {"name": "offset", "in": "query"}
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter query:offset",
              "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json $.nickname",
              "request_property_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age"]
        schema["properties"]["address"]["required"] = ["city"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "request application/json $.address.city",
                 "request_property_became_required", BREAKING),
                ("/users", "post", "request application/json $.age",
                 "request_property_required_added", BREAKING),
            ],
        )

    def test_nested_response_schema_diffs_through_refs_and_items(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["email"]
        user["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        target = "response 200 application/json $[]"
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", f"{target}.created_at",
                 "response_property_added", NON_BREAKING),
                ("/users", "get", f"{target}.email",
                 "response_property_removed", BREAKING),
                ("/users", "get", f"{target}.role", "enum_narrowed", BREAKING),
                ("/users", "get", f"{target}.role", "enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn("'guest'", result.changes[2].message)

    def test_nested_request_type_change_is_breaking(self) -> None:
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request application/json $.address.city",
              "type_changed", BREAKING)],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"child": {"$ref": "#/components/schemas/Node"}},
        }
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/tree"] = {
            "get": {"responses": {"200": {"content": {"application/json": {
                "schema": {"$ref": "#/components/schemas/Node"}}}}}}
        }
        self.candidate = copy.deepcopy(self.base)
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_result_is_deterministic_and_serialisable(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"] = []
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "parameter_removed")
        self.assertIsInstance(first.changes[0], ApiChange)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)

    def test_rejects_external_refs(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"] = [
            {"$ref": "other.yaml#/Limit"}
        ]
        with self.assertRaises(ValueError):
            diff_openapi(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
