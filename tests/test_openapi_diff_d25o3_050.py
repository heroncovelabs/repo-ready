import copy
import unittest

from repo_ready.openapi_diff_d25o3_050 import (
    BREAKING,
    CHANGE_KINDS,
    NON_BREAKING,
    OpenApiDiff,
    SpecChange,
    diff_openapi,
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
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})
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


class DiffOpenApiTests(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_body = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self):
        diff = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("path_removed", "/health", "", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("response_status_removed", "/users", "post", "response.400")])
        self.assertTrue(diff.has_breaking_changes)

    def test_added_endpoints_and_statuses_are_non_breaking(self):
        self.paths["/teams"] = {"get": {"responses": {"200": {}}}}
        self.paths["/health"]["head"] = {"responses": {"200": {}}}
        self.paths["/users/{id}"]["delete"]["responses"]["404"] = {}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("operation_added", "/health", "head", ""),
                ("path_added", "/teams", "", ""),
                ("response_status_added", "/users/{id}", "delete", "response.404"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff), [("required_parameter_added", "/users", "get", "header.X-Tenant")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("required_parameter_added", "/users", "get", "query.limit")])

    def test_path_level_parameters_apply_to_every_operation(self):
        self.paths["/users/{id}"]["parameters"].append({"name": "v", "in": "query", "required": True})
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("required_parameter_added", "/users/{id}", "get", "query.v"),
                ("required_parameter_added", "/users/{id}", "delete", "query.v"),
            ],
        )

    def test_additive_optional_parameter_and_field_are_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        self.post_body["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("optional_parameter_added", "/users", "get", "query.cursor"),
                ("request_field_added", "/users", "post", "request.body.nickname"),
            ],
        )
        self.assertTrue(all(change.severity == NON_BREAKING for change in diff.changes))
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        self.post_body["required"] = ["name", "role"]
        self.post_body["properties"]["email"] = {"type": "string"}
        self.post_body["required"].append("email")
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("request_field_required", "/users", "post", "request.body.email"),
                ("request_field_required", "/users", "post", "request.body.role"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_newly_required_request_body_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("request_field_required", "/users", "post", "request.body")])

    def test_nested_request_field_changes(self):
        address = self.post_body["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("request_field_added", "/users", "post", "request.body.address.country"),
                ("request_field_required", "/users", "post", "request.body.address.zip"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.post_body["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("enum_narrowed", "/users", "post", "request.body.role")])
        self.assertTrue(diff.has_breaking_changes)

        self.post_body["properties"]["role"]["enum"] = ["admin", "member", "guest", "owner"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(diff), [("enum_widened", "/users", "post", "request.body.role")])
        self.assertFalse(diff.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        self.paths["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        diff = diff_openapi(base, self.candidate)
        self.assertEqual(_kinds(diff), [("enum_narrowed", "/users", "get", "query.limit")])

    def test_nested_response_property_diffs_through_refs_and_arrays(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.user["properties"]["email"] = {"type": "string"}
        diff = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("response_property_added", "/users", "get", "response.200[].email"),
                ("response_property_removed", "/users", "get", "response.200[].profile.avatar"),
                ("response_property_added", "/users", "post", "response.201.email"),
                ("response_property_removed", "/users", "post", "response.201.profile.avatar"),
                ("response_property_added", "/users/{id}", "get", "response.200.email"),
                ("response_property_removed", "/users/{id}", "get", "response.200.profile.avatar"),
            ],
        )
        severities = {change.kind: change.severity for change in diff.changes}
        self.assertEqual(
            severities,
            {"response_property_added": NON_BREAKING, "response_property_removed": BREAKING},
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schemas_terminate(self):
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
        }
        base = {
            "paths": {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            "components": {"schemas": {"Node": node}},
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        diff = diff_openapi(base, candidate)
        self.assertEqual(_kinds(diff), [("response_property_added", "/tree", "get", "response.200.label")])

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/health"]
        del self.paths["/users/{id}"]["delete"]
        self.paths["/users"]["get"]["parameters"].append({"name": "q", "in": "query", "required": True})
        self.post_body["properties"]["role"]["enum"] = ["admin"]
        del self.paths["/users"]["post"]["responses"]["400"]
        first = diff_openapi(BASE, self.candidate)
        reordered = copy.deepcopy(self.candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first),
            [
                ("path_removed", "/health", "", ""),
                ("required_parameter_added", "/users", "get", "query.q"),
                ("enum_narrowed", "/users", "post", "request.body.role"),
                ("response_status_removed", "/users", "post", "response.400"),
                ("operation_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(first.has_breaking_changes)

    def test_records_serialise_and_severity_matches_kind(self):
        del self.paths["/health"]
        diff = diff_openapi(BASE, self.candidate)
        self.assertIsInstance(diff, OpenApiDiff)
        change = diff.changes[0]
        self.assertIsInstance(change, SpecChange)
        self.assertEqual(change.severity, CHANGE_KINDS[change.kind])
        self.assertEqual(
            diff.to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "kind": "path_removed",
                        "severity": "breaking",
                        "path": "/health",
                        "method": "",
                        "location": "",
                        "message": "path /health was removed",
                    }
                ],
            },
        )
        self.assertEqual(diff.breaking_changes, diff.changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_unresolved_ref(self):
        self.user.clear()
        del self.candidate["components"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
