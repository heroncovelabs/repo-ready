import copy
import unittest

from repo_ready.openapi_diff_d25o3_114 import Change, DiffResult, diff_openapi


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
                                    "street": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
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


def _kinds(result):
    return [(change.kind, change.breaking, change.path, change.method, change.location)
            for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.user = self.candidate["components"]["schemas"]["User"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, DiffResult(()))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_removed", True, "/health", None, "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("operation_removed", True, "/users/{id}", "delete", "")]
        )

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("response_status_removed", True, "/users", "post", "response.400")],
        )

    def test_added_path_operation_and_status_are_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        self.paths["/health"]["get"]["responses"]["503"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("response_status_added", False, "/health", "get", "response.503"),
                ("operation_added", False, "/health", "head", ""),
                ("path_added", False, "/teams", None, ""),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("required_parameter_added", True, "/users", "get", "header.tenant")],
        )

    def test_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("parameter_became_required", True, "/users", "get", "query.limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("optional_parameter_added", False, "/users", "get", "query.offset")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"] = []
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("parameter_removed", True, "/users", "get", "query.limit")]
        )

    def test_new_required_request_field_is_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"].append("email")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("required_request_field_added", True, "/users", "post", "request.email")],
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        self.post_body["required"].append("role")
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("request_field_became_required", True, "/users", "post", "request.role")],
        )

    def test_additive_optional_request_field_is_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("request_property_added", False, "/users", "post", "request.nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("request_body_became_required", True, "/users", "post", "request")],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("enum_narrowed", True, "/users", "post", "request.role"),
                ("enum_widened", False, "/users", "post", "request.role"),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_type_change_is_breaking(self):
        self.user["properties"]["id"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("type_changed", True, "/users", "get", "response.200[].id"),
                ("type_changed", True, "/users", "post", "response.201.id"),
                ("type_changed", True, "/users/{id}", "get", "response.200.id"),
            ],
        )

    def test_nested_request_schema_diff(self):
        address = self.post_body["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        address["properties"]["unit"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("required_request_field_added", True, "/users", "post", "request.address.country"),
                ("request_property_added", False, "/users", "post", "request.address.unit"),
            ],
        )

    def test_nested_removed_response_property_is_breaking(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.user["properties"]["profile"]["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        changes = [c for c in result.changes if c.path == "/users/{id}"]
        self.assertEqual(
            [(c.kind, c.breaking, c.location) for c in changes],
            [
                ("response_property_removed", True, "response.200.profile.avatar"),
                ("response_property_added", False, "response.200.profile.website"),
            ],
        )
        self.assertIn(
            ("response_property_removed", True, "/users", "get", "response.200[].profile.avatar"),
            _kinds(result),
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertIn(
            ("response_property_added", False, "/users/{id}", "get", "response.200.email"),
            _kinds(result),
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        self.paths["/users"]["post"]["responses"]["409"] = {}
        self.paths["/users/{id}"]["patch"] = {}
        first = diff_openapi(BASE, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        self.assertEqual(first, diff_openapi(BASE, reordered))
        self.assertEqual(
            [(c.path, c.method, c.location) for c in first.changes],
            [
                ("/health", None, ""),
                ("/users", "get", "query.limit"),
                ("/users", "post", "response.409"),
                ("/users/{id}", "patch", ""),
            ],
        )
        self.assertEqual(
            [c.breaking for c in first.breaking_changes], [True, True]
        )
        self.assertEqual(len(first.non_breaking_changes), 2)

    def test_change_to_dict(self):
        change = Change("path_removed", True, "/x", None, "", "path /x was removed")
        self.assertEqual(
            change.to_dict(),
            {"kind": "path_removed", "breaking": True, "path": "/x", "method": None,
             "location": "", "message": "path /x was removed"},
        )

    def test_rejects_non_mapping_and_non_local_refs(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        self.paths["/health"]["get"]["responses"]["200"] = {"$ref": "other.yaml#/R"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
