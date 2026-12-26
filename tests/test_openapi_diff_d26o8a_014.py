import copy
import unittest

from repo_ready.openapi_diff_d26o8a_014 import BREAKING, NON_BREAKING, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "parameters": [{"name": "tenant", "in": "header", "required": True}],
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {"$ref": "#/components/parameters/Sort"},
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
                    "responses": {"201": {"description": "created"}, "400": {}},
                },
            },
            "/users/{id}": {
                "get": {
                    "parameters": [{"name": "id", "in": "path", "required": True}],
                    "responses": {"200": {}},
                },
                "delete": {"responses": {"204": {}}},
            },
        },
        "components": {
            "parameters": {
                "Sort": {
                    "name": "sort",
                    "in": "query",
                    "schema": {"type": "string", "enum": ["asc", "desc"]},
                }
            },
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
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
                    "required": ["email"],
                    "properties": {
                        "email": {"type": "string"},
                        "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                },
            },
        },
    }


def _records(result) -> list[tuple[str, str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base()
        self.candidate = copy.deepcopy(self.base)
        self.schemas = self.candidate["components"]["schemas"]

    def diff(self):
        return diff_openapi(self.base, self.candidate)

    def test_identical_documents_have_no_changes(self) -> None:
        result = self.diff()
        self.assertEqual(result.changes, ())
        self.assertIs(result.has_breaking_changes, False)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        result = self.diff()
        self.assertEqual(
            _records(result), [("/users/{id}", "", "", "path_removed", BREAKING)]
        )
        self.assertIs(result.has_breaking_changes, True)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        paths = self.candidate["paths"]
        del paths["/users/{id}"]["delete"]
        paths["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users/{id}", "delete", "", "operation_removed", BREAKING),
                ("/users/{id}", "patch", "", "operation_added", NON_BREAKING),
            ],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "response[400]", "response_removed", BREAKING),
                ("/users", "post", "response[409]", "response_added", NON_BREAKING),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        result = self.diff()
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter[query:org]", "required_parameter_added", BREAKING)],
        )
        self.assertIs(result.has_breaking_changes, True)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _records(self.diff()),
            [("/users", "get", "parameter[query:limit]", "parameter_became_required", BREAKING)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query"}
        )
        result = self.diff()
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter[query:cursor]", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_new_required_request_field_is_breaking(self) -> None:
        new_user = self.schemas["NewUser"]
        new_user["properties"]["name"] = {"type": "string"}
        new_user["required"].append("name")
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "request[application/json].name",
                 "required_property_added", BREAKING),
            ],
        )

    def test_existing_request_field_becoming_required_is_breaking(self) -> None:
        self.schemas["NewUser"]["required"].append("role")
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "request[application/json].role",
                 "property_became_required", BREAKING),
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.schemas["NewUser"]["properties"]["nickname"] = {"type": "string"}
        self.schemas["User"]["properties"]["created_at"] = {"type": "string"}
        result = self.diff()
        self.assertEqual(
            _records(result),
            [
                ("/users", "get", "response[200][application/json][].created_at",
                 "property_added", NON_BREAKING),
                ("/users", "post", "request[application/json].nickname",
                 "property_added", NON_BREAKING),
            ],
        )
        self.assertIs(result.has_breaking_changes, False)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        self.schemas["NewUser"]["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "request[application/json].role", "enum_narrowed", BREAKING),
                ("/users", "post", "request[application/json].role", "enum_widened", NON_BREAKING),
            ],
        )

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        self.candidate["components"]["parameters"]["Sort"]["schema"]["enum"] = ["asc"]
        result = self.diff()
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter[query:sort]", "enum_narrowed", BREAKING)],
        )
        self.assertIn("'desc'", result.changes[0].message)

    def test_removed_nested_response_property_is_breaking(self) -> None:
        del self.schemas["User"]["properties"]["address"]["properties"]["zip"]
        result = self.diff()
        self.assertEqual(
            _records(result),
            [
                ("/users", "get", "response[200][application/json][].address.zip",
                 "property_removed", BREAKING),
            ],
        )
        self.assertIs(result.has_breaking_changes, True)

    def test_nested_request_schema_diffs(self) -> None:
        profile = self.schemas["NewUser"]["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["properties"]["age"] = {"type": "integer"}
        profile["required"] = ["age"]
        profile["properties"]["bio"] = {"type": "object"}
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "request[application/json].profile.age",
                 "required_property_added", BREAKING),
                ("/users", "post", "request[application/json].profile.avatar",
                 "property_added", NON_BREAKING),
                ("/users", "post", "request[application/json].profile.bio",
                 "type_changed", BREAKING),
            ],
        )

    def test_removed_request_field_is_not_breaking(self) -> None:
        del self.schemas["NewUser"]["properties"]["profile"]
        self.assertEqual(
            _records(self.diff()),
            [
                ("/users", "post", "request[application/json].profile",
                 "property_removed", NON_BREAKING),
            ],
        )

    def test_changes_are_sorted_deterministically(self) -> None:
        paths = self.candidate["paths"]
        del paths["/users/{id}"]
        paths["/accounts"] = {"get": {"responses": {"200": {}}}}
        del paths["/users"]["post"]["responses"]["400"]
        paths["/users"]["get"]["parameters"].append({"name": "org", "in": "query", "required": True})
        first = self.diff()
        reordered = dict(reversed(list(paths.items())))
        self.candidate["paths"] = reordered
        self.assertEqual(self.diff(), first)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/accounts", "", "path_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "response_removed"),
                ("/users/{id}", "", "path_removed"),
            ],
        )

    def test_recursive_schema_refs_terminate(self) -> None:
        for document in (self.base, self.candidate):
            document["components"]["schemas"]["User"]["properties"]["manager"] = {
                "$ref": "#/components/schemas/User"
            }
        self.schemas["User"]["properties"]["nickname"] = {"type": "string"}
        self.assertEqual(
            [c.location for c in self.diff().changes],
            ["response[200][application/json][].nickname"],
        )

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.base)


if __name__ == "__main__":
    unittest.main()
