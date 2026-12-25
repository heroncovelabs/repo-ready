import copy
import unittest

from repo_ready.openapi_diff_d25o3_126 import ApiChange, diff_openapi


def _spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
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
                        "required": True,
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
                        },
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
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"nickname": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple[str, str, str, bool]]:
    return [(c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _spec()
        self.candidate = copy.deepcopy(self.base)
        self.post_body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self) -> None:
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            result.changes,
            (ApiChange("/users/{id}", "", "", "path_removed", True, "/users/{id}: path was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_one_is_not(self) -> None:
        del self.candidate["paths"]["/users"]["get"]
        self.candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in result.changes],
            [
                ("/users", "get", "operation_removed", True),
                ("/users/{id}", "get", "operation_added", False),
            ],
        )

    def test_removed_response_status_code_is_breaking(self) -> None:
        responses = self.candidate["paths"]["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("post", "response 400", "response_removed", True),
                ("post", "response 409", "response_added", False),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), [("get", "parameter header:tenant", "required_parameter_added", True)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), [("get", "parameter query:limit", "parameter_became_required", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), [("get", "parameter query:offset", "optional_parameter_added", False)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        self.post_body["properties"]["age"] = {"type": "integer"}
        self.post_body["required"].append("age")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("post", "request application/json $.age", "required_property_added", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        self.post_body["properties"]["nickname"] = {"type": "string"}
        user = self.candidate["components"]["schemas"]["User"]
        user["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("get", "response 200 application/json $[].avatar", "optional_property_added", False),
                ("post", "request application/json $.nickname", "optional_property_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self) -> None:
        role = self.post_body["properties"]["role"]
        role["enum"] = ["admin"]
        self.assertTrue(diff_openapi(self.base, self.candidate).has_breaking_changes)

        role["enum"] = ["admin", "member", "guest"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result), [("post", "request application/json $.role", "enum_widened", False)]
        )

    def test_removed_response_property_is_breaking(self) -> None:
        del self.candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("get", "response 200 application/json $[].email", "property_removed", True)],
        )

    def test_nested_schema_diffs_are_reported_at_their_pointer(self) -> None:
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["nickname"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("get", "response 200 application/json $[].profile.nickname",
                 "property_removed", True),
                ("post", "request application/json $.address.city", "type_changed", True),
                ("post", "request application/json $.address.zip",
                 "required_property_added", True),
            ],
        )

    def test_changes_are_sorted_deterministically(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {}}}}
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/accounts", "", "path_added"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "optional_property_added"),
                ("/users/{id}", "", "path_removed"),
            ],
        )
        self.assertEqual(
            [c.kind for c in first.breaking_changes], ["required_parameter_added", "path_removed"]
        )

    def test_recursive_schemas_terminate(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/users/{id}"]["delete"]["responses"]["204"]["content"] = {
            "application/json": {"schema": {"$ref": "#/components/schemas/Node"}}
        }
        candidate = copy.deepcopy(self.base)
        self.assertFalse(diff_openapi(self.base, candidate).has_breaking_changes)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], self.base)


if __name__ == "__main__":
    unittest.main()
