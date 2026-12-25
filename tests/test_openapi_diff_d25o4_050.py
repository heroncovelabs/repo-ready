import copy
import unittest

from repo_ready.openapi_diff_d25o4_050 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)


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
                "responses": {"201": _json({"$ref": "#/components/schemas/User"})},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
    },
    components={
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
)


def _kinds(report):
    return [(change.path, change.method, change.pointer, change.kind) for change in report.changes]


class CompareOpenApiTest(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)

    def test_identical_documents_have_no_changes(self):
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        del self.candidate["paths"]["/health"]
        del self.candidate["paths"]["/users/{id}"]["delete"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/health", "", "", "endpoint_removed"),
                ("/users/{id}", "delete", "", "operation_removed"),
            ],
        )
        self.assertTrue(all(change.severity == BREAKING for change in report.changes))
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_not_breaking(self):
        self.candidate["paths"]["/status"] = {"get": {}}
        self.candidate["paths"]["/health"]["head"] = {}
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/health", "head", "", "operation_added"),
                ("/status", "", "", "endpoint_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        get = self.candidate["paths"]["/users"]["get"]
        get["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
            {"name": "cursor", "in": "query"},
        ]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.pointer, c.kind, c.severity) for c in report.changes],
            [
                ("parameters.header.X-Tenant", "required_parameter_added", BREAKING),
                ("parameters.query.cursor", "optional_parameter_added", NON_BREAKING),
                ("parameters.query.limit", "parameter_became_required", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_and_referenced_parameters_are_merged(self):
        candidate = self.candidate
        candidate["components"]["parameters"] = {
            "Version": {"name": "version", "in": "query", "required": True}
        }
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"$ref": "#/components/parameters/Version"}
        )
        report = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users/{id}", "delete", "parameters.query.version", "required_parameter_added"),
                ("/users/{id}", "get", "parameters.query.version", "required_parameter_added"),
            ],
        )

    def test_additive_optional_request_field_is_not_breaking(self):
        body = self.candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/json"]["schema"]["properties"]["nickname"] = {
            "type": "string"
        }
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.pointer, c.kind, c.severity) for c in report.changes],
            [
                (
                    "requestBody.application/json.nickname",
                    "optional_request_property_added",
                    NON_BREAKING,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        schema = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        self.candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.pointer, c.kind) for c in report.changes],
            [
                ("requestBody", "request_body_became_required"),
                ("requestBody.application/json.email", "required_request_property_added"),
                ("requestBody.application/json.role", "request_property_became_required"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        role = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]
        role["enum"] = ["admin", "member", "owner"]
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.kind, c.severity) for c in report.changes],
            [("enum_narrowed", BREAKING), ("enum_widened", NON_BREAKING)],
        )
        self.assertIn("'guest'", report.changes[0].message)
        self.assertIn("'owner'", report.changes[1].message)

    def test_nested_request_schema_diff(self):
        address = self.candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["zip"] = {"type": "integer"}
        address["properties"]["country"] = {"type": "string"}
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.pointer, c.kind, c.severity) for c in report.changes],
            [
                ("requestBody.application/json.address.city", "request_property_became_required", BREAKING),
                ("requestBody.application/json.address.country", "optional_request_property_added", NON_BREAKING),
                ("requestBody.application/json.address.zip", "type_changed", BREAKING),
            ],
        )

    def test_removed_nested_response_property_is_breaking(self):
        profile = self.candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        report = compare_openapi(BASE, self.candidate)
        breaking = [(c.path, c.method, c.pointer) for c in report.breaking_changes]
        self.assertEqual(
            breaking,
            [
                ("/users", "get", "responses.200.application/json[].profile.avatar"),
                ("/users", "post", "responses.201.application/json.profile.avatar"),
                ("/users/{id}", "get", "responses.200.application/json.profile.avatar"),
            ],
        )
        added = [c for c in report.changes if c.kind == "response_property_added"]
        self.assertEqual(len(added), 3)
        self.assertTrue(all(c.severity == NON_BREAKING for c in added))
        self.assertTrue(report.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.candidate["paths"]["/users/{id}"]["delete"]["responses"]
        del responses["204"]
        responses["200"] = {}
        responses["404"] = {}
        report = compare_openapi(BASE, self.candidate)
        self.assertEqual(
            [(c.pointer, c.kind, c.severity) for c in report.changes],
            [
                ("responses.200", "response_status_added", NON_BREAKING),
                ("responses.204", "response_status_removed", BREAKING),
                ("responses.404", "response_status_added", NON_BREAKING),
            ],
        )

    def test_integer_status_codes_match_string_codes(self):
        self.candidate["paths"]["/health"]["get"]["responses"] = {200: {}}
        self.assertEqual(compare_openapi(BASE, self.candidate).changes, ())

    def test_recursive_schema_terminates(self):
        def tree(extra):
            node = {
                "type": "object",
                "properties": {
                    "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
                    **extra,
                },
            }
            return _spec(
                {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
                components={"schemas": {"Node": node}},
            )

        report = compare_openapi(tree({"label": {"type": "string"}}), tree({}))
        self.assertEqual(
            [c.pointer for c in report.changes], ["responses.200.application/json.label"]
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.candidate["paths"]["/health"]
        self.candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "required": True}
        )
        self.candidate["paths"]["/users/{id}"]["delete"]["responses"]["410"] = {}
        first = compare_openapi(BASE, self.candidate)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(
            first.to_dict()["changes"][0],
            {
                "path": "/health",
                "method": "",
                "pointer": "",
                "kind": "endpoint_removed",
                "severity": BREAKING,
                "message": "path /health was removed",
            },
        )

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            compare_openapi(BASE, ["not", "a", "spec"])

    def test_rejects_unresolved_ref(self):
        self.candidate["paths"]["/health"]["get"]["responses"]["200"] = {
            "$ref": "#/components/responses/Missing"
        }
        with self.assertRaises(ValueError):
            compare_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
