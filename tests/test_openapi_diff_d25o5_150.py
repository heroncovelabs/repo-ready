import copy
import unittest

from repo_ready.openapi_diff_d25o5_150 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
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
                                "properties": {"city": {"type": "string"}},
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
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                    "manager": {"$ref": "#/components/schemas/User"},
                },
            }
        }
    },
}


def _summary(report):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in report.changes]


class CompareOpenApiTests(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.post_schema = self.paths["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        self.user = self.candidate["components"]["schemas"]["User"]

    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/health"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(_summary(report), [(BREAKING, "path_removed", "/health", None, "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report), [(BREAKING, "method_removed", "/users/{id}", "delete", "")]
        )

    def test_added_path_and_method_are_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (NON_BREAKING, "method_added", "/health", "head", ""),
                (NON_BREAKING, "path_added", "/teams", None, ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        del self.paths["/users"]["post"]["responses"]["400"]
        self.paths["/users"]["post"]["responses"]["409"] = {}
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "response_status_removed", "/users", "post", "responses.400"),
                (NON_BREAKING, "response_status_added", "/users", "post", "responses.409"),
            ],
        )

    def test_newly_required_parameters_are_breaking(self):
        get = self.paths["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "required_parameter_added", "/users", "get", "parameters.header.X-Tenant"),
                (NON_BREAKING, "optional_parameter_added", "/users", "get", "parameters.query.cursor"),
                (BREAKING, "parameter_became_required", "/users", "get", "parameters.query.limit"),
            ],
        )

    def test_path_level_parameter_applies_to_operations(self):
        self.paths["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in report.changes],
            [("get", "required_parameter_added"), ("delete", "required_parameter_added")],
        )

    def test_newly_required_request_fields_are_breaking(self):
        self.post_schema["properties"]["team"] = {"type": "string"}
        self.post_schema["required"] = ["name", "team", "role"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "request_field_became_required", "/users", "post",
                 "requestBody.application/json.role"),
                (BREAKING, "required_request_field_added", "/users", "post",
                 "requestBody.application/json.team"),
            ],
        )

    def test_additive_optional_fields_are_non_breaking(self):
        self.post_schema["properties"]["nickname"] = {"type": "string"}
        self.user["properties"]["created_at"] = {"type": "string"}
        report = compare_openapi(BASE, self.candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertIn(
            (NON_BREAKING, "optional_request_field_added", "/users", "post",
             "requestBody.application/json.nickname"),
            _summary(report),
        )
        self.assertIn(
            (NON_BREAKING, "response_property_added", "/users", "get",
             "responses.200.application/json[].created_at"),
            _summary(report),
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.post_schema["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = compare_openapi(BASE, self.candidate)
        location = "requestBody.application/json.role"
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "enum_narrowed", "/users", "post", location),
                (NON_BREAKING, "enum_widened", "/users", "post", location),
            ],
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_removed_response_property_is_breaking(self):
        self.paths["/users/{id}"]["get"]["responses"]["200"] = _json(
            {"type": "object", "properties": {"id": {"type": "string"}}}
        )
        report = compare_openapi(BASE, self.candidate)
        removed = [c.location for c in report.breaking if c.path == "/users/{id}"]
        self.assertEqual(
            removed,
            [
                "responses.200.application/json.email",
                "responses.200.application/json.manager",
                "responses.200.application/json.profile",
            ],
        )

    def test_nested_schema_diffs_follow_refs_and_items(self):
        del self.user["properties"]["profile"]["properties"]["avatar"]
        self.post_schema["properties"]["address"]["properties"]["zip"] = {"type": "string"}
        self.post_schema["properties"]["address"]["required"] = ["zip"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "response_property_removed", "/users", "get",
                 "responses.200.application/json[].profile.avatar"),
                (BREAKING, "required_request_field_added", "/users", "post",
                 "requestBody.application/json.address.zip"),
                (BREAKING, "response_property_removed", "/users", "post",
                 "responses.201.application/json.profile.avatar"),
                (BREAKING, "response_property_removed", "/users/{id}", "get",
                 "responses.200.application/json.profile.avatar"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        del self.post_schema["properties"]["address"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [(NON_BREAKING, "request_field_removed", "/users", "post",
              "requestBody.application/json.address")],
        )

    def test_request_body_becoming_required_is_breaking(self):
        self.paths["/users"]["post"]["requestBody"]["required"] = True
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "request_body_became_required", "/users", "post", "requestBody")],
        )

    def test_result_is_deterministic_and_sorted(self):
        del self.paths["/health"]
        self.paths["/alpha"] = {"get": {}}
        del self.paths["/users"]["post"]["responses"]["400"]
        self.post_schema["properties"]["nickname"] = {"type": "string"}
        shuffled = copy.deepcopy(self.candidate)
        shuffled["paths"] = dict(reversed(list(shuffled["paths"].items())))
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(BASE, shuffled)
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/alpha", None), ("/health", None), ("/users", "post"), ("/users", "post")],
        )
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(first.changes[0].to_dict()["kind"], "path_added")

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, "not a spec")

    def test_rejects_unresolvable_ref(self):
        self.paths["/users"]["get"]["parameters"] = [{"$ref": "#/components/parameters/Missing"}]
        with self.assertRaises(ValueError):
            compare_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
