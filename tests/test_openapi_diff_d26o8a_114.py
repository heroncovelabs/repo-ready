import copy
import unittest

from repo_ready.openapi_diff_d26o8a_114 import ApiChange, OpenApiDiff, diff_openapi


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
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {}, "404": {}}},
            "delete": {"responses": {"204": {}}},
        },
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/users/{id}"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("/users/{id}", "", "", "path_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users/{id}"]["delete"]
        self.paths["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users/{id}", "delete", "", "method_removed", True),
                ("/users/{id}", "patch", "", "method_added", False),
            ],
        )

    def test_added_path_is_non_breaking(self):
        self.paths["/health"] = {"get": {"responses": {"200": {}}}}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("/health", "", "", "path_added", False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/users", "get", "parameters.query.sort", "optional_parameter_added", False)],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"].append("email")
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users", "post", "request.application/json.email",
                    "required_request_field_added", True,
                )
            ],
        )

    def test_additive_optional_request_field_is_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users", "post", "request.application/json.nickname",
                    "optional_request_field_added", False,
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request.application/json.role", "enum_narrowed", True),
                ("/users", "post", "request.application/json.role", "enum_widened", False),
            ],
        )
        self.assertIn('"guest"', diff.changes[0].message)

    def test_nested_request_field_becoming_required_is_breaking(self):
        self.post_body["properties"]["address"]["required"] = ["zip"]
        self.post_body["properties"]["address"]["properties"]["zip"]["type"] = "integer"
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users", "post", "request.application/json.address.zip",
                    "request_field_became_required", True,
                ),
                (
                    "/users", "post", "request.application/json.address.zip",
                    "type_changed", True,
                ),
            ],
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["banner"] = {"type": "string"}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "/users", "get", "response.200.application/json[].profile.avatar",
                    "response_property_removed", True,
                ),
                (
                    "/users", "get", "response.200.application/json[].profile.banner",
                    "response_property_added", False,
                ),
                (
                    "/users", "post", "response.201.application/json.profile.avatar",
                    "response_property_removed", True,
                ),
                (
                    "/users", "post", "response.201.application/json.profile.banner",
                    "response_property_added", False,
                ),
            ],
        )

    def test_response_status_codes(self):
        responses = self.paths["/users/{id}"]["get"]["responses"]
        del responses["404"]
        responses["410"] = {}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users/{id}", "get", "response.404", "response_status_removed", True),
                ("/users/{id}", "get", "response.410", "response_status_added", False),
            ],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/users/{id}"]
        self.paths["/accounts"] = {"get": {}}
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(first.breaking_changes), 1)
        self.assertIsInstance(first.breaking_changes[0], ApiChange)
        self.assertTrue(first.has_breaking_changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


if __name__ == "__main__":
    unittest.main()
