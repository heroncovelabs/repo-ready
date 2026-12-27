import copy
import unittest

from repo_ready.openapi_diff_d27o9b_177 import Change, diff_openapi


def _spec() -> dict:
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
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result) -> list[tuple[str, bool]]:
    return [(change.kind, change.breaking) for change in result.changes]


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
        self.assertEqual(
            result.changes,
            (Change("/users/{id}", "", "", "path_removed", True, "path /users/{id} was removed"),),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_path_is_not(self) -> None:
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.breaking) for c in result.changes],
            [
                ("/teams", "", "path_added", False),
                ("/users", "post", "operation_removed", True),
            ],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("response:400", "response_status_removed", True),
                ("response:409", "response_status_added", False),
            ],
        )

    def test_new_required_parameter_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", True)])
        self.assertEqual(result.changes[0].location, "header:tenant")
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("parameter_became_required", True)])

    def test_additive_optional_fields_are_not_breaking(self) -> None:
        post = self.candidate["paths"]["/users"]["post"]
        post["requestBody"]["content"]["application/json"]["schema"]["properties"]["nickname"] = {
            "type": "string"
        }
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        self.candidate["components"]["schemas"]["User"]["properties"]["created"] = {
            "type": "string"
        }
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("query:offset", "optional_parameter_added", False),
                ("response:200:application/json:[].created", "response_property_added", False),
                ("request:application/json:nickname", "request_field_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("request:application/json:email", "request_field_required_added", True),
                ("request:application/json:role", "request_field_became_required", True),
            ],
        )

    def test_narrowed_request_enum_is_breaking(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["role"]["enum"] = ["user"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("request_enum_narrowed", True)])
        self.assertIn('"admin"', result.changes[0].message)

    def test_widened_request_enum_is_not_reported(self) -> None:
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "user", "guest"]
        self.assertEqual(diff_openapi(self.base, self.candidate).changes, ())

    def test_nested_response_property_removed_via_ref_is_breaking(self) -> None:
        del self.candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "email"
        ]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(len(result.changes), 1)
        change = result.changes[0]
        self.assertEqual(
            (change.method, change.location, change.kind, change.breaking),
            ("get", "response:200:application/json:[].profile.email",
             "response_property_removed", True),
        )

    def test_nested_request_field_changes(self) -> None:
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("request:application/json:address.country", "request_field_added", False),
                ("request:application/json:address.zip", "request_field_required_added", True),
            ],
        )

    def test_recursive_schemas_terminate(self) -> None:
        node = {"type": "object", "properties": {"children": {
            "type": "array", "items": {"$ref": "#/components/schemas/Node"}}}}
        for document in (self.base, self.candidate):
            document["components"]["schemas"]["Node"] = copy.deepcopy(node)
            document["paths"]["/tree"] = {"get": {"responses": {"200": {"content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}}}}
        self.candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("response_property_added", False)])

    def test_changes_are_sorted_deterministically(self) -> None:
        del self.candidate["paths"]["/users/{id}"]
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(self.base, self.candidate)
        second = diff_openapi(copy.deepcopy(self.base), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(first.breaking_changes), 3)

    def test_rejects_non_mapping_documents(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
