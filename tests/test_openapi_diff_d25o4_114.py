import copy
import unittest

from repo_ready.openapi_diff_d25o4_114 import Change, compare_openapi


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
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}}),
                    "400": {"description": "bad"},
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
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _kinds(diff):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in diff.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_specs_have_no_changes(self):
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/health"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("/health", "", "", "path_removed", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_is_not(self):
        del self.candidate["paths"]["/users"]["post"]
        self.candidate["paths"]["/health"]["head"] = {}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "head", "", "operation_added", False),
                ("/users", "post", "", "operation_removed", True),
            ],
        )

    def test_removed_response_status_is_breaking(self):
        del self.candidate["paths"]["/users"]["get"]["responses"]["400"]
        self.candidate["paths"]["/users"]["get"]["responses"]["404"] = {"description": "gone"}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "response.400", "response_removed", True),
                ("/users", "get", "response.404", "response_added", False),
            ],
        )

    def test_newly_required_parameters_are_breaking(self):
        params = self.candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "X-Tenant", "in": "header", "required": True})
        params.append({"name": "sort", "in": "query"})
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "parameter.header.X-Tenant", "required_parameter_added", True),
                ("/users", "get", "parameter.query.limit", "parameter_became_required", True),
                ("/users", "get", "parameter.query.sort", "optional_parameter_added", False),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_parameter_refs_and_path_level_parameters_are_resolved(self):
        self.candidate["components"]["parameters"] = {
            "Id": {"name": "id", "in": "path", "schema": {"type": "string"}}
        }
        self.candidate["paths"]["/health"]["parameters"] = [{"$ref": "#/components/parameters/Id"}]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/health", "get", "parameter.path.id", "required_parameter_added", True)]
        )

    def test_additive_optional_fields_are_not_breaking(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body["properties"]["nickname"] = {"type": "string"}
        self.candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        self.candidate["paths"]["/status"] = {"get": {}}
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/status", "", "", "path_added", False),
                ("/users", "get", "response.200.application/json[].created", "response_property_added", False),
                ("/users", "post", "request.application/json.nickname", "optional_request_field_added", False),
                ("/users", "post", "response.201.application/json.created", "response_property_added", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertEqual(diff.breaking_changes, ())

    def test_newly_required_request_fields_are_breaking(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body["properties"]["email"] = {"type": "string"}
        body["required"] = ["name", "email", "role"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request.application/json.email", "required_request_field_added", True),
                ("/users", "post", "request.application/json.role", "request_field_became_required", True),
            ],
        )

    def test_new_request_body_with_required_field_is_breaking(self):
        self.candidate["paths"]["/health"]["get"]["requestBody"] = _json(
            {"type": "object", "required": ["probe"], "properties": {"probe": {"type": "string"}}}
        )
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [("/health", "get", "request.application/json.probe", "required_request_field_added", True)],
        )

    def test_enum_narrowing_is_breaking_and_widening_is_not(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.detail, c.breaking) for c in diff.changes],
            [
                ("enum_narrowed", 'enum values removed: "guest"', True),
                ("enum_widened", 'enum values added: "owner"', False),
            ],
        )

    def test_nested_schema_diffs_follow_refs_items_and_properties(self):
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["id"]["type"] = "string"
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = body["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "response.200.application/json[].id", "type_changed", True),
                ("/users", "get", "response.200.application/json[].profile.avatar", "response_property_removed", True),
                ("/users", "post", "request.application/json.address.zip", "required_request_field_added", True),
                ("/users", "post", "response.201.application/json.id", "type_changed", True),
                ("/users", "post", "response.201.application/json.profile.avatar", "response_property_removed", True),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del body["properties"]["address"]
        diff = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "post", "request.application/json.address", "request_field_removed", False)]
        )

    def test_recursive_schemas_terminate(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        diff = compare_openapi(base, candidate)
        self.assertEqual(len(diff.changes), 2)
        self.assertFalse(diff.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del self.candidate["paths"]["/users"]["post"]["responses"]["201"]
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], Change)
        self.assertEqual(len(first.breaking_changes), 3)


if __name__ == "__main__":
    unittest.main()
