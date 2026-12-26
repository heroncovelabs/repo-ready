import copy
import unittest

from repo_ready.openapi_diff_d26o7c_138 import Change, DiffResult, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    ),
                },
            },
            "post": {
                "requestBody": _json(
                    {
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
                ),
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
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
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(result):
    return [(change.kind, change.location) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/users/{id}"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_removed", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users/{id}"]["delete"]
        self.paths["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.method, c.breaking) for c in result.changes],
            [("method_removed", "delete", True), ("method_added", "patch", False)],
        )

    def test_added_path_is_not_breaking(self):
        self.paths["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_added", "")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in result.changes],
            [("response_removed", "response 400", True), ("response_added", "response 409", False)],
        )

    def test_newly_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "tenant", "in": "header", "required": True},
        ]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_parameter_added", "parameter header:tenant"),
                ("required_parameter_added", "parameter query:limit"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_parameter_is_not_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("optional_parameter_added", "parameter query:offset")])
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_not_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("optional_field_added", "request application/json $.nickname")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_field_added", "request application/json $.email"),
                ("required_field_added", "request application/json $.role"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in result.changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )
        self.assertIn("'guest'", result.changes[0].message)
        self.assertTrue(result.has_breaking_changes)

    def test_nested_request_schema_diff(self):
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"] = {"type": "integer"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("type_changed", "request application/json $.address.city"),
                ("required_field_added", "request application/json $.address.zip"),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.user["properties"]["createdAt"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in result.changes],
            [
                (
                    "response_property_added",
                    "response 200 application/json $[].createdAt",
                    False,
                ),
                (
                    "response_property_removed",
                    "response 200 application/json $[].profile.avatar",
                    True,
                ),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_refs_terminate(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result),
            [("response_property_removed", "response 200 application/json $[].email")],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/users/{id}"]
        self.paths["/accounts"] = {"get": {}}
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes, key=Change.sort_key))
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [
                ("/accounts", "path_added"),
                ("/users", "required_parameter_added"),
                ("/users", "optional_field_added"),
                ("/users/{id}", "path_removed"),
            ],
        )
        self.assertEqual(first.breaking_changes, (first.changes[1], first.changes[3]))
        self.assertEqual(first.changes[0].to_dict()["breaking"], False)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


if __name__ == "__main__":
    unittest.main()
