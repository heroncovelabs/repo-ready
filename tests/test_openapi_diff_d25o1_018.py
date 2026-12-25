import copy
import unittest

from repo_ready.openapi_diff_d25o1_018 import (
    BREAKING,
    NON_BREAKING,
    ApiChange,
    DiffReport,
    diff_openapi,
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
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "email": {"type": "string"},
                                },
                            },
                        }
                    ),
                    "404": {"description": "missing"},
                },
            },
            "post": {
                "requestBody": _json({"$ref": "#/components/schemas/NewUser"}),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    components={
        "schemas": {
            "NewUser": {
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
        }
    },
)


def _kinds(report):
    return [(change.kind, change.path, change.method, change.location) for change in report.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]
        self.new_user = self.candidate["components"]["schemas"]["NewUser"]

    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        del self.paths["/health"]
        del self.paths["/users/{id}"]["delete"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("path_removed", "/health", "", ""),
                ("method_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertTrue(all(change.severity == BREAKING for change in report.changes))
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self):
        self.paths["/teams"] = {"get": {}}
        self.paths["/health"]["head"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("method_added", "/health", "head", ""),
                ("path_added", "/teams", "", ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_parameters_are_breaking(self):
        self.paths["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "X-Tenant", "in": "header", "required": True},
        ]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("required_parameter_added", "/users", "get", "parameters.header.X-Tenant"),
                ("parameter_became_required", "/users", "get", "parameters.query.limit"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_path_parameter_is_required(self):
        self.paths["/users/{id}"]["parameters"].append({"name": "org", "in": "path"})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [change.kind for change in report.changes],
            ["required_parameter_added", "required_parameter_added"],
        )
        self.assertEqual({change.method for change in report.changes}, {"get", "delete"})

    def test_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_parameter_added", "/users", "get", "parameters.query.sort")],
        )
        self.assertEqual(report.changes[0].severity, NON_BREAKING)
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        self.new_user["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "request_field_optional_added",
                    "/users",
                    "post",
                    "requestBody.application/json.nickname",
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        self.new_user["properties"]["password"] = {"type": "string"}
        self.new_user["required"] = ["name", "password", "role"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "request_field_required_added",
                    "/users",
                    "post",
                    "requestBody.application/json.password",
                ),
                (
                    "request_field_became_required",
                    "/users",
                    "post",
                    "requestBody.application/json.role",
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_schema_diff(self):
        address = self.new_user["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["city"] = {"type": "integer"}
        report = diff_openapi(BASE, self.candidate)
        prefix = "requestBody.application/json.address"
        self.assertEqual(
            [(change.kind, change.location, change.severity) for change in report.changes],
            [
                ("type_changed", f"{prefix}.city", BREAKING),
                ("request_field_optional_added", f"{prefix}.country", NON_BREAKING),
                ("request_field_became_required", f"{prefix}.zip", BREAKING),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        self.new_user["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.severity, change.message) for change in report.changes],
            [
                ("enum_narrowed", BREAKING, "enum values removed: 'guest'"),
                ("enum_widened", NON_BREAKING, "enum values added: 'owner'"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_nested_response_property_is_breaking(self):
        item = self.paths["/users"]["get"]["responses"]["200"]["content"]["application/json"]
        properties = item["schema"]["items"]["properties"]
        del properties["email"]
        properties["created"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        prefix = "responses.200.application/json[]"
        self.assertEqual(
            [(change.kind, change.location, change.severity) for change in report.changes],
            [
                ("response_field_added", f"{prefix}.created", NON_BREAKING),
                ("response_field_removed", f"{prefix}.email", BREAKING),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_response_status_codes(self):
        responses = self.paths["/users"]["get"]["responses"]
        del responses["404"]
        responses["429"] = {"description": "slow down"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.location, change.severity) for change in report.changes],
            [
                ("response_status_removed", "responses.404", BREAKING),
                ("response_status_added", "responses.429", NON_BREAKING),
            ],
        )

    def test_changes_are_sorted_deterministically(self):
        del self.paths["/health"]
        self.paths["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        self.new_user["properties"]["nickname"] = {"type": "string"}
        del self.paths["/users/{id}"]["delete"]
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            [(change.path, change.method) for change in first.changes],
            [("/health", ""), ("/users", "get"), ("/users", "post"), ("/users/{id}", "delete")],
        )

    def test_recursive_schema_terminates(self):
        base = _spec(
            {"/tree": {"post": {"requestBody": _json({"$ref": "#/components/schemas/Node"})}}},
            components={
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {"child": {"$ref": "#/components/schemas/Node"}},
                    }
                }
            },
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [change.location for change in report.changes],
            ["requestBody.application/json.label"],
        )

    def test_report_helpers_and_record_dict(self):
        del self.paths["/health"]
        self.paths["/teams"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertIsInstance(report, DiffReport)
        self.assertEqual([change.kind for change in report.breaking], ["path_removed"])
        self.assertEqual([change.kind for change in report.non_breaking], ["path_added"])
        self.assertEqual(
            report.changes[0].to_dict(),
            {
                "path": "/health",
                "method": "",
                "location": "",
                "kind": "path_removed",
                "severity": BREAKING,
                "message": "path /health was removed",
            },
        )
        self.assertIsInstance(report.changes[0], ApiChange)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_unresolved_ref(self):
        self.paths["/users"]["post"]["requestBody"] = _json({"$ref": "#/components/schemas/Nope"})
        with self.assertRaises(ValueError):
            diff_openapi(BASE, self.candidate)


if __name__ == "__main__":
    unittest.main()
