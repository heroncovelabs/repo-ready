import copy
import unittest

from repo_ready.openapi_diff_d25o1_133 import CHANGE_KINDS, ApiChange, diff_openapi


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
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/health": {"get": {"responses": {"200": {}}}},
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
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class DiffOpenApiTests(unittest.TestCase):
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

    def test_removed_endpoint_and_method_are_breaking(self):
        del self.paths["/health"]
        del self.paths["/users"]["post"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "endpoint_removed"),
                ("/users", "post", "", "method_removed"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_endpoint_and_method_are_non_breaking(self):
        self.paths["/status"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "method_added"),
                ("/status", "", "", "endpoint_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("response.400", "response_status_removed", True),
                ("response.409", "response_status_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self):
        params = self.paths["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        params.append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("parameter.header.X-Tenant", "required_parameter_added", True),
                ("parameter.query.limit", "parameter_became_required", True),
                ("parameter.query.offset", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_path_level_and_ref_parameters_are_merged(self):
        self.candidate["components"]["parameters"] = {
            "Id": {"name": "id", "in": "path", "schema": {"type": "string"}}
        }
        self.paths["/users"]["parameters"] = [{"$ref": "#/components/parameters/Id"}]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            {c.kind for c in result.changes if c.location == "parameter.path.id"},
            {"required_parameter_added"},
        )

    def test_additive_optional_fields_are_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        self.candidate["components"]["schemas"]["User"]["properties"]["createdAt"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "response.200[].createdAt", "response_field_added"),
                ("/users", "post", "request.nickname", "request_field_added"),
                ("/users", "post", "response.201.createdAt", "response_field_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind) for c in result.changes],
            [
                ("request", "request_body_became_required"),
                ("request.email", "required_request_field_added"),
                ("request.role", "request_field_became_required"),
            ],
        )
        self.assertTrue(all(c.breaking for c in result.changes))

    def test_enum_narrowed_is_breaking_and_widened_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("request.role", "enum_narrowed", True),
                ("request.role", "enum_widened", False),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)

    def test_nested_schema_diffs(self):
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["phone"]
        self.post_body["properties"]["address"]["properties"]["city"]["type"] = "integer"
        self.post_body["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        self.post_body["properties"]["address"]["required"] = ["zip"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.location, c.kind, c.breaking) for c in result.changes],
            [
                ("get", "response.200[].profile.phone", "response_field_removed", True),
                ("post", "request.address.city", "type_changed", True),
                ("post", "request.address.zip", "required_request_field_added", True),
                ("post", "response.201.profile.phone", "response_field_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Node"] = node
        base["paths"]["/tree"] = {
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _kinds(result), [("/tree", "get", "response.200.label", "response_field_added")]
        )

    def test_result_is_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/a"] = {"get": {}}
        self.post_body["properties"]["zeta"] = {"type": "string"}
        self.post_body["properties"]["alpha"] = {"type": "string"}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))

    def test_every_change_kind_is_classified(self):
        self.assertTrue(all(isinstance(v, bool) for v in CHANGE_KINDS.values()))
        self.assertTrue(CHANGE_KINDS["endpoint_removed"])
        self.assertFalse(CHANGE_KINDS["request_field_added"])

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        broken = copy.deepcopy(BASE)
        broken["paths"]["/health"]["get"]["responses"]["200"] = {"$ref": "#/missing"}
        with self.assertRaises(ValueError):
            diff_openapi(BASE, broken)


if __name__ == "__main__":
    unittest.main()
