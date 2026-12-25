import copy
import unittest

from repo_ready.openapi_diff_d25o5_126 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    DiffReport,
    diff_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "array",
                                    "items": {"$ref": "#/components/schemas/User"},
                                }
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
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
                        }
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "User": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(report):
    return [(change.kind, change.severity) for change in report.changes]


class OpenApiDiffTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def diff(self):
        return diff_openapi(BASE, self.candidate)

    def test_identical_documents_have_no_changes(self):
        report = self.diff()
        self.assertEqual(report, DiffReport(()))
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.candidate["paths"]["/health"]
        report = self.diff()
        self.assertEqual(
            report.changes,
            (ApiChange("/health", "", "", "path_removed", BREAKING, "path /health was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_and_status_code_are_breaking(self):
        del self.candidate["paths"]["/users"]["get"]
        del self.candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = self.diff()
        self.assertEqual(
            [(c.method, c.location, c.kind) for c in report.breaking],
            [("get", "", "operation_removed"), ("post", "response.400", "response_status_removed")],
        )

    def test_added_path_operation_and_status_are_non_breaking(self):
        self.candidate["paths"]["/teams"] = {"get": {}}
        self.candidate["paths"]["/health"]["head"] = {}
        self.candidate["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        report = self.diff()
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            sorted(c.kind for c in report.non_breaking),
            ["operation_added", "path_added", "response_status_added"],
        )

    def test_new_required_parameter_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = self.diff()
        self.assertEqual(_kinds(report), [("required_parameter_added", BREAKING)])
        self.assertEqual(report.changes[0].location, "parameter.header.tenant")

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(_kinds(self.diff()), [("parameter_became_required", BREAKING)])

    def test_path_level_required_parameter_applies_to_operations(self):
        self.candidate["paths"]["/health"]["parameters"] = [
            {"name": "region", "in": "query", "required": True}
        ]
        self.assertEqual(_kinds(self.diff()), [("required_parameter_added", BREAKING)])

    def test_optional_parameter_added_is_non_breaking(self):
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query"}
        )
        report = self.diff()
        self.assertEqual(_kinds(report), [("optional_parameter_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = self.diff()
        self.assertEqual(_kinds(report), [("request_field_added", NON_BREAKING)])
        self.assertEqual(report.changes[0].location, "request.application/json.nickname")
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["team"] = {"type": "string"}
        schema["required"] = ["name", "role", "team"]
        report = self.diff()
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in report.changes],
            [
                ("request.application/json.role", "request_field_required", BREAKING),
                ("request.application/json.team", "request_field_required", BREAKING),
            ],
        )

    def test_nested_request_field_required_is_breaking(self):
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = self.diff()
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [("request.application/json.address.zip", "request_field_required")],
        )

    def test_narrowed_request_enum_is_breaking_and_widened_is_not(self):
        role = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        report = self.diff()
        self.assertEqual(
            _kinds(report), [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)]
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        report = self.diff()
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in report.changes],
            [
                ("response.200.application/json[].profile.avatar", "response_field_removed",
                 BREAKING),
                ("response.200.application/json[].profile.website", "response_field_added",
                 NON_BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_changed_nested_type_is_breaking(self):
        user = self.candidate["components"]["schemas"]["User"]
        user["properties"]["id"] = {"type": "string"}
        self.assertEqual(_kinds(self.diff()), [("type_changed", BREAKING)])

    def test_request_body_becoming_required_is_breaking(self):
        self.candidate["paths"]["/health"]["post"] = {}
        base = copy.deepcopy(self.candidate)
        self.candidate["paths"]["/health"]["post"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = diff_openapi(base, self.candidate)
        self.assertEqual(_kinds(report), [("request_body_required", BREAKING)])

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        for document in (base, self.candidate):
            node = document["components"]["schemas"]["User"]["properties"]
            node["manager"] = {"$ref": "#/components/schemas/User"}
        self.candidate["components"]["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, self.candidate)
        self.assertEqual(
            [c.location for c in report.changes], ["response.200.application/json[].age"]
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/admin"] = {"get": {}}
        del self.candidate["paths"]["/users"]["post"]["responses"]["201"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        first, second = self.diff(), diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in first.changes],
            [
                ("/admin", "", "path_added"),
                ("/health", "", "path_removed"),
                ("/users", "get", "required_parameter_added"),
                ("/users", "post", "response_status_removed"),
            ],
        )

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_external_ref(self):
        self.candidate["components"]["schemas"]["User"]["properties"]["id"] = {
            "$ref": "other.yaml#/Id"
        }
        with self.assertRaises(ValueError):
            self.diff()


if __name__ == "__main__":
    unittest.main()
