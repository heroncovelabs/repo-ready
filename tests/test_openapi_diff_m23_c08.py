import copy
import unittest

from repo_ready.openapi_diff_m23_c08 import ApiChange, diff_openapi


def _base_spec() -> dict:
    return {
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
                        "content": {
                            "application/json": {
                                "schema": {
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
                                }
                            }
                        }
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
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "profile": {"type": "object", "properties": {"bio": {"type": "string"}}},
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple[str, str, str, str]]:
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _base_spec()
        self.candidate = copy.deepcopy(self.base)

    def post_schema(self) -> dict:
        return self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_identical_specs_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "DELETE", "operation", "endpoint_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self) -> None:
        users = self.candidate["paths"]["/users"]
        users["put"] = users.pop("post")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(change.method, change.kind, change.breaking) for change in result.changes],
            [("POST", "endpoint_removed", True), ("PUT", "endpoint_added", False)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in result.changes],
            [
                ("responses[400]", "response_status_removed", True),
                ("responses[409]", "response_status_added", False),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/users", "GET", "parameters[header:tenant]", "parameter_required_added")])
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/users", "GET", "parameters[query:limit]", "parameter_required_added")])

    def test_additive_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/users", "GET", "parameters[query:offset]", "parameter_added")])
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_removal_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]["parameters"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "DELETE", "parameters[path:id]", "parameter_removed")])

    def test_additive_optional_request_field_is_not_breaking(self) -> None:
        self.post_schema()["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "POST", "requestBody[application/json].nickname", "request_field_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self) -> None:
        schema = self.post_schema()
        schema["properties"]["tenant"] = {"type": "string"}
        schema["required"] = ["name", "role", "tenant"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in result.changes],
            [
                ("requestBody[application/json].role", "request_field_required_added", True),
                ("requestBody[application/json].tenant", "request_field_required_added", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self) -> None:
        self.post_schema()["properties"]["role"]["enum"] = ["admin", "member"]
        narrowed = diff_openapi(self.base, self.candidate)
        self.assertEqual([change.kind for change in narrowed.changes], ["enum_narrowed"])
        self.assertIn('"guest"', narrowed.changes[0].message)
        self.assertTrue(narrowed.has_breaking_changes)

        self.post_schema()["properties"]["role"]["enum"] = ["admin", "member", "guest", "owner"]
        widened = diff_openapi(self.base, self.candidate)
        self.assertEqual([change.kind for change in widened.changes], ["enum_widened"])
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_request_schema_diff(self) -> None:
        address = self.post_schema()["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in result.changes],
            [
                ("requestBody[application/json].address.city", "type_changed", True),
                ("requestBody[application/json].address.zip", "request_field_added", False),
            ],
        )

    def test_nested_response_property_removal_through_ref_is_breaking(self) -> None:
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["bio"]
        user["properties"]["created_at"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in result.changes],
            [
                ("responses[200][application/json][].created_at", "response_property_added", False),
                ("responses[200][application/json][].profile.bio", "response_property_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        children = {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
        self.base["components"]["schemas"]["User"]["properties"]["children"] = children
        self.candidate = copy.deepcopy(self.base)
        del self.candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [change.location for change in result.changes],
            ["responses[200][application/json][].email"],
        )

    def test_changes_are_sorted_and_deterministic(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.post_schema()["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(keys[0], ("/accounts", "GET", "operation", "endpoint_added"))
        self.assertIsInstance(first.changes[0], ApiChange)
        self.assertIs(first.to_dict()["has_breaking_changes"], True)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.candidate)


if __name__ == "__main__":
    unittest.main()
