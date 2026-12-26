import copy
import unittest

from repo_ready.openapi_diff_d26o8b_077 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json_body(
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                    ),
                    "400": {"description": "bad"},
                },
            },
            "post": {
                "requestBody": _json_body(
                    {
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
                ),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(diff):
    return [(c.kind, c.severity, c.path, c.method, c.location) for c in diff.changes]


class TestCompareOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.post_schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        del self.candidate["paths"]["/health"]
        del self.candidate["paths"]["/users"]["post"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("endpoint_removed", BREAKING, "/health", "get", ""),
                ("endpoint_removed", BREAKING, "/users", "post", ""),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_added_endpoint_is_non_breaking(self):
        self.candidate["paths"]["/users"]["delete"] = {"responses": {"204": {}}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("endpoint_added", NON_BREAKING, "/users", "delete", "")])
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        get = self.candidate["paths"]["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("required_parameter_added", BREAKING, "/users", "get", "parameter.header.X-Tenant"),
                ("optional_parameter_added", NON_BREAKING, "/users", "get", "parameter.query.cursor"),
                ("parameter_became_required", BREAKING, "/users", "get", "parameter.query.limit"),
            ],
        )

    def test_path_level_parameters_apply_to_operations(self):
        self.candidate["paths"]["/users"]["parameters"] = [
            {"name": "org", "in": "path", "required": True}
        ]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in diff.changes],
            [("get", "required_parameter_added"), ("post", "required_parameter_added")],
        )

    def test_additive_optional_request_field_is_non_breaking(self):
        self.post_schema["properties"]["nickname"] = {"type": "string"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "request_field_added", NON_BREAKING, "/users", "post",
                    "request.body.application/json.nickname",
                )
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.post_schema["properties"]["email"] = {"type": "string"}
        self.post_schema["required"] = ["name", "role", "email"]
        diff = compare_openapi(BASE, self.candidate)
        prefix = "request.body.application/json"
        self.assertEqual(
            _kinds(diff),
            [
                ("required_request_field_added", BREAKING, "/users", "post", f"{prefix}.email"),
                ("request_field_became_required", BREAKING, "/users", "post", f"{prefix}.role"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self):
        self.post_schema["properties"]["role"]["enum"] = ["member", "guest"]
        diff = compare_openapi(BASE, self.candidate)
        where = "request.body.application/json.role"
        self.assertEqual(
            _kinds(diff),
            [
                ("enum_narrowed", BREAKING, "/users", "post", where),
                ("enum_widened", NON_BREAKING, "/users", "post", where),
            ],
        )
        self.assertIn("'admin'", diff.changes[0].message)

    def test_widened_response_enum_is_breaking(self):
        user = self.candidate["components"]["schemas"]["User"]
        user["properties"]["status"] = {"enum": ["active"]}
        base = copy.deepcopy(self.candidate)
        user["properties"]["status"]["enum"] = ["active", "banned"]
        diff = compare_openapi(base, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("enum_widened", BREAKING, "/users", "get", "response.200.application/json[].status")],
        )

    def test_nested_schema_diffs_through_refs_and_items(self):
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["bio"]
        user["properties"]["profile"]["properties"]["avatar"] = {"type": "string"}
        self.post_schema["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        self.post_schema["properties"]["address"]["required"] = ["zip"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                (
                    "response_property_added", NON_BREAKING, "/users", "get",
                    "response.200.application/json[].profile.avatar",
                ),
                (
                    "response_property_removed", BREAKING, "/users", "get",
                    "response.200.application/json[].profile.bio",
                ),
                (
                    "required_request_field_added", BREAKING, "/users", "post",
                    "request.body.application/json.address.zip",
                ),
            ],
        )

    def test_removed_response_property_is_breaking(self):
        del self.candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(diff.changes[0].kind, "response_property_removed")
        self.assertTrue(diff.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.candidate["paths"]["/users"]["get"]["responses"]
        del responses["400"]
        responses[422] = {"description": "invalid"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_status_removed", BREAKING, "/users", "get", "response.400"),
                ("response_status_added", NON_BREAKING, "/users", "get", "response.422"),
            ],
        )

    def test_recursive_schemas_terminate(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        spec = {
            "paths": {"/tree": {"get": {"responses": {"200": _json_body(
                {"$ref": "#/components/schemas/Node"}
            )}}}},
            "components": {"schemas": {"Node": node}},
        }
        self.assertEqual(compare_openapi(spec, copy.deepcopy(spec)).changes, ())

    def test_records_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        self.post_schema["properties"]["nickname"] = {"type": "string"}
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertIs(first.to_dict()["has_breaking_changes"], True)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)

    def test_rejects_unresolvable_ref(self):
        del self.candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            compare_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
