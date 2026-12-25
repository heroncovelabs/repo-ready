import copy
import unittest

from repo_ready.openapi_diff_d25o4_138 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def _base() -> dict:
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
                        "id": {"type": "integer"},
                        "name": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "zip": {"type": "string"},
                            },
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


def _summary(diff) -> list:
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in diff.changes]


class TestCompareOpenApi(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        diff = compare_openapi(_base(), _base())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "post", "", "method_removed", BREAKING),
                ("/users/{id}", "", "", "path_removed", BREAKING),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/health", "", "", "path_added", NON_BREAKING),
                ("/users/{id}", "get", "", "method_added", NON_BREAKING),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self) -> None:
        candidate = _base()
        get = candidate["paths"]["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "sort", "in": "query"},
        ]
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                ("/users", "get", "parameter header:X-Tenant", "required_parameter_added", BREAKING),
                ("/users", "get", "parameter query:limit", "parameter_became_required", BREAKING),
                ("/users", "get", "parameter query:sort", "optional_parameter_added", NON_BREAKING),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        candidate = _base()
        new_user = candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "request application/json: nickname",
                    "optional_request_field_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        candidate = _base()
        new_user = candidate["components"]["schemas"]["NewUser"]
        new_user["properties"]["email"] = {"type": "string"}
        new_user["required"] = ["name", "email", "role"]
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "post", "request application/json: email",
                    "required_request_field_added", BREAKING,
                ),
                (
                    "/users", "post", "request application/json: role",
                    "request_field_became_required", BREAKING,
                ),
            ],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base()
        narrowed["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin", "member",
        ]
        diff = compare_openapi(_base(), narrowed)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "request application/json: role", "request_enum_narrowed", BREAKING)],
        )
        self.assertIn("'guest'", diff.changes[0].message)

        widened = _base()
        widened["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        diff = compare_openapi(_base(), widened)
        self.assertEqual(
            _summary(diff),
            [("/users", "post", "request application/json: role", "request_enum_widened", NON_BREAKING)],
        )

    def test_nested_schema_diffs_follow_refs_and_items(self) -> None:
        candidate = _base()
        schemas = candidate["components"]["schemas"]
        del schemas["User"]["properties"]["address"]["properties"]["zip"]
        schemas["User"]["properties"]["address"]["properties"]["country"] = {"type": "string"}
        schemas["NewUser"]["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        schemas["NewUser"]["properties"]["address"]["required"] = ["zip"]
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "get", "response 200 application/json: [].address.country",
                    "optional_response_field_added", NON_BREAKING,
                ),
                (
                    "/users", "get", "response 200 application/json: [].address.zip",
                    "response_property_removed", BREAKING,
                ),
                (
                    "/users", "post", "request application/json: address.zip",
                    "required_request_field_added", BREAKING,
                ),
            ],
        )

    def test_removed_response_status_and_type_change_are_breaking(self) -> None:
        candidate = _base()
        post = candidate["paths"]["/users"]["post"]
        del post["responses"]["400"]
        post["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["User"]["properties"]["id"]["type"] = "string"
        diff = compare_openapi(_base(), candidate)
        self.assertEqual(
            _summary(diff),
            [
                (
                    "/users", "get", "response 200 application/json: [].id",
                    "response_type_changed", BREAKING,
                ),
                ("/users", "post", "response 400", "response_status_removed", BREAKING),
                ("/users", "post", "response 409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in diff.changes],
            ["response 200 application/json: [].email"],
        )

    def test_records_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        first = compare_openapi(_base(), candidate)
        second = compare_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/accounts", "/users", "/users/{id}"])
        self.assertEqual(len(first.breaking), 2)
        self.assertEqual(len(first.non_breaking), 1)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], _base())


if __name__ == "__main__":
    unittest.main()
