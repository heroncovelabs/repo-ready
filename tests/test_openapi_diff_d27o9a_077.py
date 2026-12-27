import copy
import unittest

from repo_ready.openapi_diff_d27o9a_077 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    OpenApiDiff,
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


def _kinds(diff):
    return [(change.severity, change.kind, change.path, change.method, change.location)
            for change in diff.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.user = self.candidate["components"]["schemas"]["User"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        del self.paths["/health"]
        del self.paths["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (BREAKING, "path_removed", "/health", None, ""),
                (BREAKING, "operation_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self):
        self.paths["/teams"] = {"get": {"responses": {"200": {}}}}
        self.paths["/health"]["head"] = {"responses": {"200": {}}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (NON_BREAKING, "operation_added", "/health", "head", ""),
                (NON_BREAKING, "path_added", "/teams", None, ""),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        get = self.paths["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "sort", "in": "query"},
        ]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (BREAKING, "required_parameter_added", "/users", "get", "parameter header:X-Tenant"),
                (BREAKING, "required_parameter_added", "/users", "get", "parameter query:limit"),
                (NON_BREAKING, "optional_parameter_added", "/users", "get", "parameter query:sort"),
            ],
        )
        self.assertEqual(
            diff.changes[0].message, "GET /users parameter header:X-Tenant is now required"
        )

    def test_parameter_refs_and_path_level_parameters_are_resolved(self):
        self.candidate["components"]["parameters"] = {
            "Trace": {"name": "trace", "in": "header", "required": True}
        }
        self.paths["/users/{id}"]["parameters"].append({"$ref": "#/components/parameters/Trace"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.method, change.kind) for change in diff.changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )

    def test_removed_or_relaxed_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"] = []
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [(NON_BREAKING, "parameter_removed", "/users", "get", "parameter query:limit")],
        )

    def test_newly_required_request_fields_are_breaking(self):
        self.post_body["required"] = ["name", "role"]
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"].append("email")
        diff = compare_openapi(BASE, self.candidate)
        prefix = "request application/json body"
        self.assertEqual(
            _kinds(diff),
            [
                (BREAKING, "request_field_required", "/users", "post", f"{prefix}.email"),
                (BREAKING, "request_field_required", "/users", "post", f"{prefix}.role"),
            ],
        )

    def test_additive_optional_fields_are_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        self.paths["/users/{id}"]["get"]["responses"]["410"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (NON_BREAKING, "response_field_added", "/users", "get",
                 "response 200 application/json body[].created_at"),
                (NON_BREAKING, "request_field_added", "/users", "post",
                 "request application/json body.nickname"),
                (NON_BREAKING, "response_field_added", "/users", "post",
                 "response 201 application/json body.created_at"),
                (NON_BREAKING, "response_status_added", "/users/{id}", "get", "response 410"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.severity, change.kind) for change in diff.changes],
            [(BREAKING, "enum_narrowed"), (NON_BREAKING, "enum_widened")],
        )
        self.assertIn('no longer allows "guest"', diff.changes[0].message)

    def test_introducing_an_enum_is_breaking(self):
        self.post_body["properties"]["name"]["enum"] = ["alice"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual([change.kind for change in diff.changes], ["enum_narrowed"])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_and_status_are_breaking(self):
        del self.user["properties"]["name"]
        del self.paths["/users/{id}"]["get"]["responses"]["404"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (BREAKING, "response_field_removed", "/users", "get",
                 "response 200 application/json body[].name"),
                (BREAKING, "response_field_removed", "/users", "post",
                 "response 201 application/json body.name"),
                (BREAKING, "response_status_removed", "/users/{id}", "get", "response 404"),
            ],
        )

    def test_nested_schema_diffs(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        address = self.post_body["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (BREAKING, "response_field_removed", "/users", "get",
                 "response 200 application/json body[].profile.avatar"),
                (BREAKING, "type_changed", "/users", "post",
                 "request application/json body.address.city"),
                (NON_BREAKING, "request_field_added", "/users", "post",
                 "request application/json body.address.country"),
                (BREAKING, "request_field_required", "/users", "post",
                 "request application/json body.address.zip"),
                (BREAKING, "response_field_removed", "/users", "post",
                 "response 201 application/json body.profile.avatar"),
            ],
        )

    def test_removed_request_field_is_non_breaking(self):
        del self.post_body["properties"]["address"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.severity, change.kind) for change in diff.changes],
            [(NON_BREAKING, "request_field_removed")],
        )

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Node"] = node
        tree = _json({"$ref": "#/components/schemas/Node"})
        base["paths"]["/tree"] = {"get": {"responses": {"200": tree}}}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [change.location for change in diff.changes],
            ["response 200 application/json body.label"],
        )

    def test_result_is_deterministic_and_serialisable(self):
        del self.paths["/health"]
        self.post_body["properties"]["nickname"] = {"type": "string"}
        first = compare_openapi(BASE, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = compare_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertIsInstance(first, OpenApiDiff)
        self.assertTrue(all(isinstance(change, ApiChange) for change in first.changes))
        self.assertEqual([c.kind for c in first.breaking_changes], ["path_removed"])
        self.assertEqual([c.kind for c in first.non_breaking_changes], ["request_field_added"])
        payload = first.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)

    def test_rejects_unresolvable_ref(self):
        self.post_body["properties"]["name"] = {"$ref": "#/components/schemas/Missing"}
        with self.assertRaises(ValueError):
            compare_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
