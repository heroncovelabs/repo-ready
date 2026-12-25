import copy
import unittest

from repo_ready.openapi_diff_d25o6a_002 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {
                            "name": "sort",
                            "in": "query",
                            "schema": {"type": "string", "enum": ["asc", "desc"]},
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
                    "responses": {"201": {"description": "created"}, "409": {"description": "exists"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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


def _summary(result) -> list[tuple[str, str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class DiffOpenApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base()
        self.candidate = copy.deepcopy(self.base)
        self.schemas = self.candidate["components"]["schemas"]
        self.get_users = self.candidate["paths"]["/users"]["get"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/health"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_summary(result), [("/health", "", "", "path_removed", BREAKING)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_one_is_not(self) -> None:
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/users", "post", "", "operation_removed", BREAKING),
            ],
        )

    def test_added_path_is_not_breaking(self) -> None:
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_summary(result), [("/teams", "", "", "path_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["409"]
        responses["422"] = {"description": "invalid"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/users", "post", "response[409]", "response_status_removed", BREAKING),
                ("/users", "post", "response[422]", "response_status_added", NON_BREAKING),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.get_users["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "parameter[header].X-Tenant", "parameter_added", BREAKING)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_that_became_required_is_breaking(self) -> None:
        self.get_users["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "parameter[query].limit", "parameter_became_required", BREAKING)],
        )

    def test_path_level_required_parameter_applies_to_operations(self) -> None:
        self.candidate["paths"]["/health"]["parameters"] = [
            {"name": "probe", "in": "query", "required": True}
        ]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/health", "get", "parameter[query].probe", "parameter_added", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.get_users["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "parameter[query].q", "parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        self.get_users["parameters"][1]["schema"]["enum"] = ["asc"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "parameter[query].sort", "enum_narrowed", BREAKING)],
        )

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "post", "request[application/json].nickname", "field_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        self.schemas["NewUser"]["properties"]["email"] = {"type": "string"}
        self.schemas["NewUser"]["required"].append("email")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "post", "request[application/json].email", "field_added", BREAKING)],
        )

    def test_request_field_that_became_required_is_breaking(self) -> None:
        self.schemas["NewUser"]["required"].append("role")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "post", "request[application/json].role", "field_became_required", BREAKING)],
        )

    def test_request_enum_narrowed_is_breaking_and_widened_is_not(self) -> None:
        self.schemas["NewUser"]["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/users", "post", "request[application/json].role", "enum_narrowed", BREAKING),
                ("/users", "post", "request[application/json].role", "enum_widened", NON_BREAKING),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_nested_request_schema_diff(self) -> None:
        address = self.schemas["NewUser"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["street"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/users", "post", "request[application/json].address.country", "field_added", NON_BREAKING),
                ("/users", "post", "request[application/json].address.street", "field_added", BREAKING),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self) -> None:
        del self.schemas["User"]["properties"]["address"]["properties"]["zip"]
        self.schemas["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/users", "get", "response[200][application/json][].address.zip", "field_removed", BREAKING),
                ("/users", "get", "response[200][application/json][].email", "field_added", NON_BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_changed_type_is_breaking(self) -> None:
        self.schemas["User"]["properties"]["id"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "response[200][application/json][].id", "type_changed", BREAKING)],
        )

    def test_recursive_schemas_terminate(self) -> None:
        for document in (self.base, self.candidate):
            user = document["components"]["schemas"]["User"]
            user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        self.schemas["User"]["properties"]["name"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _summary(result),
            [("/users", "get", "response[200][application/json][].name", "type_changed", BREAKING)],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/health"]
        self.get_users["parameters"].append({"name": "q", "in": "query"})
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, Change) for change in first.changes))
        self.assertEqual([change.path for change in first.changes], ["/health", "/users", "/users"])

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.base)

    def test_rejects_remote_ref(self) -> None:
        self.schemas["NewUser"]["properties"]["address"] = {"$ref": "other.yaml#/Address"}
        with self.assertRaises(ValueError):
            diff_openapi(self.base, self.candidate)


if __name__ == "__main__":
    unittest.main()
