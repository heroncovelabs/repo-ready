import copy
import unittest

from repo_ready.openapi_diff_d25o3_089 import BREAKING, NON_BREAKING, diff_openapi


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
                    "404": {"description": "missing"},
                },
            },
            "post": {
                "requestBody": _json(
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
                    "profile": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(result):
    return [(change.kind, change.severity) for change in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_removed", BREAKING)])
        self.assertEqual(result.changes[0].path, "/health")
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users"]["post"]
        self.paths["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind, c.severity) for c in result.changes],
            [
                ("/health", "head", "operation_added", NON_BREAKING),
                ("/users", "post", "operation_removed", BREAKING),
            ],
        )

    def test_added_path_is_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("path_added", NON_BREAKING)])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["get"]["responses"]["404"]
        self.paths["/users"]["get"]["responses"]["500"] = {"description": "error"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses.404", "response_removed", BREAKING),
                ("responses.500", "response_added", NON_BREAKING),
            ],
        )

    def test_newly_required_parameter_is_breaking(self):
        params = self.paths["/users"]["get"]["parameters"]
        params.append({"name": "tenant", "in": "header", "required": True})
        params[0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("parameters.header.tenant", "required_parameter_added", BREAKING),
                ("parameters.query.limit", "parameter_became_required", BREAKING),
            ],
        )

    def test_path_level_parameters_are_merged(self):
        self.paths["/health"]["parameters"] = [{"name": "region", "in": "path"}]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("required_parameter_added", BREAKING)])
        self.assertEqual(result.changes[0].method, "get")

    def test_additive_optional_fields_are_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        self.post_body["properties"]["nickname"] = {"type": "string"}
        user = self.candidate["components"]["schemas"]["User"]
        user["properties"]["created"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.severity) for c in result.changes],
            [
                ("get", "parameters.query.sort", "optional_parameter_added", NON_BREAKING),
                (
                    "get",
                    "responses.200.application/json[].created",
                    "response_property_added",
                    NON_BREAKING,
                ),
                (
                    "post",
                    "requestBody.application/json.nickname",
                    "request_property_added",
                    NON_BREAKING,
                ),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.changes],
            [
                ("requestBody.application/json.email", "request_required_property_added"),
                ("requestBody.application/json.role", "request_property_became_required"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["member", "guest"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)]
        )
        self.assertIn("'admin'", result.changes[0].message)

    def test_nested_request_schema_diff(self):
        address = self.post_body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                (
                    "requestBody.application/json.address.zip",
                    "request_required_property_added",
                    BREAKING,
                )
            ],
        )

    def test_nested_removed_response_property_via_ref_is_breaking(self):
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["phone"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                (
                    "responses.200.application/json[].profile.phone",
                    "response_property_removed",
                    BREAKING,
                )
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        ref = {"$ref": "#/components/schemas/Node"}
        node = {"type": "object", "properties": {"child": ref}}
        base = {
            "paths": {"/tree": {"get": {"responses": {"200": _json(ref)}}}},
            "components": {"schemas": {"Node": node}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(_kinds(result), [("response_property_added", NON_BREAKING)])

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/admin"] = {"get": {}}
        self.post_body["properties"]["role"]["enum"] = ["admin"]
        self.paths["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [c.path for c in first.changes], ["/admin", "/health", "/users", "/users"]
        )


if __name__ == "__main__":
    unittest.main()
