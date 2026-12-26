import copy
import unittest

from repo_ready.openapi_diff_d26o8b_162 import DiffReport, diff_openapi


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
                    )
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
                        "properties": {"bio": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(report):
    return [(change.path, change.method, change.location, change.kind) for change in report.changes]


class TestDiffOpenApi(unittest.TestCase):
    def setUp(self):
        self.candidate = copy.deepcopy(BASE)
        self.paths = self.candidate["paths"]

    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report, DiffReport(()))
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        del self.paths["/users/{id}"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("/users/{id}", "", "", "path_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        del self.paths["/users/{id}"]["delete"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(_kinds(report), [("/users/{id}", "delete", "", "method_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self):
        self.paths["/health"] = {"get": {"responses": {"200": {}}}}
        self.paths["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/health", "", "", "path_added"), ("/users/{id}", "patch", "", "method_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking_and_added_is_not(self):
        responses = self.paths["/users/{id}"]["delete"]["responses"]
        del responses["204"]
        responses["200"] = {}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [("responses.200", "response_added", False), ("responses.204", "response_removed", True)],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_required_parameter_is_breaking(self):
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report), [("/users", "get", "parameters.header.tenant", "parameter_added")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        self.paths["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "get", "parameters.query.limit", "parameter_became_required")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_non_breaking(self):
        self.paths["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report), [("/users", "get", "parameters.query.offset", "parameter_added")]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_optional_request_field_is_non_breaking(self):
        schema = self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [("/users", "post", "requestBody.application/json.nickname", "property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        schema = self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].extend(["email", "role"])
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [
                ("requestBody.application/json.email", "property_added", True),
                ("requestBody.application/json.role", "property_became_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        schema = self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member", "owner"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.kind, change.breaking) for change in report.changes],
            [("enum_narrowed", True), ("enum_widened", False)],
        )
        self.assertIn("'guest'", report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_nested_request_schema_diff(self):
        schema = self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["country"] = {"type": "string"}
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            [(change.location, change.kind, change.breaking) for change in report.changes],
            [
                ("requestBody.application/json.address.city", "property_became_required", True),
                ("requestBody.application/json.address.country", "property_added", False),
            ],
        )

    def test_removed_nested_response_property_through_ref_is_breaking(self):
        del self.candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "get", "responses.200.application/json[].profile.bio", "property_removed"),
                ("/users", "post", "responses.201.application/json.profile.bio", "property_removed"),
                ("/users/{id}", "get", "responses.200.application/json.profile.bio", "property_removed"),
            ],
        )
        self.assertTrue(all(change.breaking for change in report.changes))
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_and_removed_request_field_are_non_breaking(self):
        self.candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        schema = self.paths["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["address"]
        report = diff_openapi(BASE, self.candidate)
        self.assertEqual(len(report.changes), 4)
        self.assertFalse(report.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = _spec(
            {"/nodes": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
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
            ["responses.200.application/json.label"],
        )

    def test_changes_are_sorted_and_deterministic(self):
        del self.paths["/users/{id}"]
        self.paths["/accounts"] = {"get": {}}
        self.paths["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        first = diff_openapi(BASE, self.candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(self.candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [change.path for change in first.changes], ["/accounts", "/users", "/users/{id}"]
        )

    def test_to_dict(self):
        del self.paths["/users/{id}"]
        self.assertEqual(
            diff_openapi(BASE, self.candidate).to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "path": "/users/{id}",
                        "method": "",
                        "location": "",
                        "kind": "path_removed",
                        "breaking": True,
                        "message": "path /users/{id} was removed",
                    }
                ],
            },
        )

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)
        with self.assertRaises(ValueError):
            diff_openapi(BASE, _spec({"/users": "nope"}))


if __name__ == "__main__":
    unittest.main()
