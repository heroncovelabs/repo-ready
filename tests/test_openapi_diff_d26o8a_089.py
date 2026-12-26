import copy
import unittest

from repo_ready.openapi_diff_d26o8a_089 import (
    CHANGE_KINDS,
    ApiChange,
    compare_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    **_json(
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
                },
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
    return [(change.kind, change.path, change.method, change.location) for change in diff.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.user = self.candidate["components"]["schemas"]["User"]
        self.create_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_endpoint_is_breaking(self):
        del self.paths["/health"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("endpoint_removed", "/health", None, "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_and_status_are_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        del self.paths["/users"]["post"]["responses"]["400"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_status_removed", "/users", "post", "responses.400"),
                ("method_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_endpoint_method_and_status_are_not_breaking(self):
        self.paths["/status"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        self.paths["/users/{id}"]["get"]["responses"]["404"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("method_added", "/health", "head", ""),
                ("endpoint_added", "/status", None, ""),
                ("response_status_added", "/users/{id}", "get", "responses.404"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        params = self.paths["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("required_parameter_added", "/users", "get", "parameters.header.X-Tenant"),
                ("parameter_made_required", "/users", "get", "parameters.query.limit"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_added_is_not_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("optional_parameter_added", "/users", "get", "parameters.query.offset")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_parameter_ref_is_resolved(self):
        self.candidate["components"]["parameters"] = {
            "Limit": {"name": "limit", "in": "query", "required": True}
        }
        self.paths["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Limit"}]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("parameter_made_required", "/users", "get", "parameters.query.limit")]
        )

    def test_newly_required_request_field_is_breaking(self):
        self.create_body["properties"]["email"] = {"type": "string"}
        self.create_body["required"].append("email")
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "required_request_field_added",
                    "/users",
                    "post",
                    "requestBody[application/json].email",
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self):
        self.create_body["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_property_added", "/users", "get",
                 "responses.200[application/json][].created_at"),
                ("optional_request_field_added", "/users", "post",
                 "requestBody[application/json].nickname"),
                ("response_property_added", "/users", "post",
                 "responses.201[application/json].created_at"),
                ("response_property_added", "/users/{id}", "get",
                 "responses.200[application/json].created_at"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self):
        self.create_body["properties"]["role"]["enum"] = ["admin", "member"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("request_enum_narrowed", "/users", "post", "requestBody[application/json].role")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self):
        self.create_body["properties"]["role"]["enum"].append("owner")
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("request_enum_widened", "/users", "post", "requestBody[application/json].role")],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_nested_response_property_removed_is_breaking(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [change.location for change in diff.changes],
            [
                "responses.200[application/json][].profile.avatar",
                "responses.201[application/json].profile.avatar",
                "responses.200[application/json].profile.avatar",
            ],
        )
        self.assertEqual({change.kind for change in diff.changes}, {"response_property_removed"})
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_request_field_made_required_is_breaking(self):
        self.create_body["properties"]["address"]["required"] = ["city"]
        self.create_body["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("request_field_made_required", "/users", "post",
                 "requestBody[application/json].address.city"),
                ("optional_request_field_added", "/users", "post",
                 "requestBody[application/json].address.zip"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_type_change_is_breaking(self):
        self.user["properties"]["profile"]["properties"]["bio"] = {"type": "object"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual({change.kind for change in diff.changes}, {"type_changed"})
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        self.user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        base = copy.deepcopy(self.candidate)
        diff = compare_openapi(base, self.candidate)
        self.assertEqual(diff.changes, ())

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        self.create_body["properties"]["nickname"] = {"type": "string"}
        self.paths["/a"] = {"get": {}}
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method) for change in first.changes],
            [("/a", None), ("/health", None), ("/users", "get"), ("/users", "post")],
        )
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(
            first.to_dict()["changes"][0],
            ApiChange("endpoint_added", False, "/a", None, "", "path /a was added").to_dict(),
        )

    def test_every_record_uses_a_known_kind(self):
        del self.paths["/health"]
        self.paths["/users"]["post"]["requestBody"]["required"] = False
        diff = compare_openapi(BASE, self.candidate)
        for change in diff.changes:
            self.assertEqual(change.breaking, CHANGE_KINDS[change.kind])

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])


if __name__ == "__main__":
    unittest.main()
