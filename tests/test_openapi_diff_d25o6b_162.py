import copy
import unittest

from repo_ready.openapi_diff_d25o6b_162 import Change, DiffResult, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _base():
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/users": {
                "parameters": [{"name": "X-Tenant", "in": "header"}],
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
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
                                "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                "address": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                },
                            },
                        }
                    ),
                    "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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
                            "properties": {"email": {"type": "string"}, "bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class DiffOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.base = _base()
        self.candidate = copy.deepcopy(self.base)

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(result, DiffResult(()))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_reports_each_endpoint_as_breaking(self):
        del self.candidate["paths"]["/users"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "", "endpoint_removed", True),
                ("/users", "post", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.candidate["paths"]["/health"]["get"]
        self.candidate["paths"]["/health"]["head"] = {"responses": {"200": {}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "get", "", "endpoint_removed", True),
                ("/health", "head", "", "endpoint_added", False),
            ],
        )

    def test_added_endpoint_is_not_breaking(self):
        self.candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(_kinds(result), [("/teams", "get", "", "endpoint_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters[query:org]", "required_parameter_added", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.candidate["paths"]["/users"]["parameters"][0]["required"] = True
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameters[header:X-Tenant]", "parameter_became_required", True),
                ("/users", "post", "parameters[header:X-Tenant]", "parameter_became_required", True),
            ],
        )

    def test_new_optional_parameter_and_removed_parameter_are_not_breaking(self):
        get = self.candidate["paths"]["/users"]["get"]
        get["parameters"] = [{"name": "cursor", "in": "query"}]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameters[query:cursor]", "optional_parameter_added", False),
                ("/users", "get", "parameters[query:limit]", "parameter_removed", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]
        schema = body["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                (
                    "/users", "post", "requestBody[application/json].email",
                    "required_field_added", True,
                )
            ],
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["required"].append("role")
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody[application/json].role", "field_became_required", True)],
        )

    def test_additive_optional_fields_are_not_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        self.candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses[200][application/json][].avatar",
                 "response_property_added", False),
                ("/users", "post", "requestBody[application/json].nickname",
                 "optional_field_added", False),
                ("/users", "post", "responses[201][application/json].avatar",
                 "response_property_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(self.base, self.candidate)
        location = "requestBody[application/json].role"
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", location, "enum_narrowed", True),
                ("/users", "post", location, "enum_widened", False),
            ],
        )
        self.assertIn("'guest'", result.changes[0].message)
        self.assertIn("'owner'", result.changes[1].message)

    def test_removed_nested_response_property_is_breaking(self):
        del self.candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses[200][application/json][].profile.bio",
                 "response_property_removed", True),
                ("/users", "post", "responses[201][application/json].profile.bio",
                 "response_property_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_request_field_changes(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody[application/json].address.city", "type_changed", True),
                ("/users", "post", "requestBody[application/json].address.zip",
                 "required_field_added", True),
            ],
        )

    def test_removed_request_field_is_not_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        del schema["properties"]["address"]
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody[application/json].address", "request_field_removed", False)],
        )

    def test_response_status_codes(self):
        responses = self.candidate["paths"]["/users"]["get"]["responses"]
        del responses["404"]
        responses["429"] = {"description": "slow down"}
        result = diff_openapi(self.base, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses[404]", "response_removed", True),
                ("/users", "get", "responses[429]", "response_added", False),
            ],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        self.candidate["paths"]["/alpha"] = {"get": {}}
        first = diff_openapi(self.base, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        self.assertEqual(first, diff_openapi(self.base, reordered))
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/alpha", "/health", "/users"])
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertIsInstance(first.changes[0], Change)

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        self.base["components"]["schemas"]["Node"] = node
        self.base["paths"]["/tree"] = {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}
        candidate = copy.deepcopy(self.base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(self.base, candidate)
        self.assertEqual(
            _kinds(result),
            [("/tree", "get", "responses[200][application/json].label", "response_property_added", False)],
        )

    def test_rejects_invalid_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], self.base)
        bad = copy.deepcopy(self.base)
        bad["paths"]["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Nope"}]
        with self.assertRaises(ValueError):
            diff_openapi(self.base, bad)


if __name__ == "__main__":
    unittest.main()
