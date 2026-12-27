import copy
import unittest

from repo_ready.openapi_diff_d27o9b_138 import Change, DiffResult, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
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
                                "properties": {
                                    "city": {"type": "string"},
                                    "zip": {"type": "string"},
                                },
                            },
                        },
                    }
                ),
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={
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
)


def _kinds(result):
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result, DiffResult(()))
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "endpoint_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking_and_added_method_is_not(self):
        del self.paths["/users"]["post"]
        self.paths["/health"]["head"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.kind, c.severity) for c in result.changes],
            [("head", "operation_added", "non-breaking"), ("post", "operation_removed", "breaking")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/teams", "", "", "endpoint_added")])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters/header/X-Tenant", "required_parameter_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters/query/limit", "required_parameter_added")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters/query/offset", "optional_parameter_added")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        self.post_body["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody/application/json#/nickname", "request_field_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "requestBody/application/json#/email", "request_field_required"),
                ("/users", "post", "requestBody/application/json#/role", "request_field_required"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "requestBody", "request_body_required")])

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.severity, c.message) for c in result.changes],
            [
                ("enum_narrowed", "breaking", "enum values removed: ['guest']"),
                ("enum_widened", "non-breaking", "enum values added: ['owner']"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_request_schema_diffs(self):
        address = self.post_body["properties"]["address"]
        del address["properties"]["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["city"]["type"] = "integer"
        result = diff_openapi(BASE, self.candidate)
        prefix = "requestBody/application/json#/address"
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                (f"{prefix}/city", "type_changed", "breaking"),
                (f"{prefix}/country", "request_field_added", "non-breaking"),
                (f"{prefix}/zip", "request_field_removed", "breaking"),
            ],
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        user = self.candidate["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses/200/application/json#/[]/email",
                 "response_property_added"),
                ("/users", "get", "responses/200/application/json#/[]/profile/avatar",
                 "response_property_removed"),
                ("/users", "post", "responses/201/application/json#/email",
                 "response_property_added"),
                ("/users", "post", "responses/201/application/json#/profile/avatar",
                 "response_property_removed"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.paths["/users"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {}
        result = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in result.changes],
            [
                ("responses/400", "response_removed", "breaking"),
                ("responses/409", "response_added", "non-breaking"),
            ],
        )

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in result.changes], ["responses/200/application/json#/label"]
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        self.paths["/admin"] = {"get": {}}
        self.post_body["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/admin", "/health", "/users", "/users"])
        self.assertTrue(all(isinstance(c, Change) for c in first.changes))
        self.assertEqual(
            first.breaking_changes, tuple(c for c in first.changes if c.severity == "breaking")
        )

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, [])


if __name__ == "__main__":
    unittest.main()
