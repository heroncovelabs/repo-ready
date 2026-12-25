import copy
import unittest

from repo_ready.openapi_diff_d25o5_189 import ChangeRecord, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "parameters": [{"name": "X-Tenant", "in": "header", "required": True}],
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {
                        "name": "sort",
                        "in": "query",
                        "schema": {"type": "string", "enum": ["asc", "desc"]},
                    },
                ],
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
                    },
                    "404": {"description": "missing"},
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
                },
                "responses": {"201": {"$ref": "#/components/responses/Created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    },
    "components": {
        "schemas": {
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"},
                    "role": {"type": "string", "enum": ["admin", "member"]},
                },
            }
        },
        "responses": {
            "Created": {
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/User"}}
                }
            }
        },
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_endpoint_and_method_are_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/users"]["delete"] = {"responses": {"204": {}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/health", "GET", "", "endpoint_removed", True),
                ("/users", "DELETE", "", "endpoint_added", False),
                ("/users", "POST", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        responses = candidate["paths"]["/users"]["get"]["responses"]
        del responses["404"]
        responses["429"] = {"description": "slow down"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/users", "GET", "responses/404", "response_removed", True),
                ("/users", "GET", "responses/429", "response_added", False),
            ],
        )

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/users",
                    "GET",
                    "responses/200/application/json/items/properties/email",
                    "property_removed",
                    True,
                ),
                (
                    "/users",
                    "POST",
                    "responses/201/application/json/properties/email",
                    "property_removed",
                    True,
                ),
            ],
        )

    def test_newly_required_params(self):
        candidate = _candidate()
        params = candidate["paths"]["/users"]["get"]["parameters"]
        params[0]["required"] = True
        params.append({"name": "cursor", "in": "query", "required": True})
        params.append({"name": "fields", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/users", "GET", "parameters/query/cursor", "parameter_added", True),
                ("/users", "GET", "parameters/query/fields", "parameter_added", False),
                ("/users", "GET", "parameters/query/limit", "parameter_required", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_parameter_overridden_by_operation(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": False}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("/users", "GET", "parameters/header/X-Tenant", "parameter_optional", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_field_is_breaking(self):
        candidate = _candidate()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"] = ["name", "age", "address"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/users",
                    "POST",
                    "requestBody/application/json/properties/address",
                    "required_added",
                    True,
                ),
                (
                    "/users",
                    "POST",
                    "requestBody/application/json/properties/age",
                    "property_added",
                    True,
                ),
            ],
        )

    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _candidate()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            {c.kind for c in report.changes}, {"property_added"}
        )
        self.assertEqual(len(report.changes), 3)
        self.assertFalse(report.has_breaking_changes)

    def test_nested_schema_diffs(self):
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["required"] = ["city"]
        address["properties"]["zip"] = {"type": "integer"}
        address["properties"]["country"] = {"type": "string", "enum": ["DE", "FR"]}
        report = diff_openapi(BASE, candidate)
        prefix = "requestBody/application/json/properties/address/properties"
        self.assertEqual(
            _summary(report),
            [
                ("/users", "POST", f"{prefix}/city", "required_added", True),
                ("/users", "POST", f"{prefix}/country", "property_added", False),
                ("/users", "POST", f"{prefix}/zip", "type_changed", True),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        candidate["components"]["schemas"]["User"]["properties"]["role"]["enum"] = [
            "admin",
            "member",
            "guest",
        ]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/users",
                    "GET",
                    "parameters/query/sort/schema",
                    "enum_narrowed",
                    True,
                ),
                (
                    "/users",
                    "GET",
                    "responses/200/application/json/items/properties/role",
                    "enum_widened",
                    False,
                ),
                (
                    "/users",
                    "POST",
                    "responses/201/application/json/properties/role",
                    "enum_widened",
                    False,
                ),
            ],
        )
        self.assertEqual(report.changes[0].detail, "removed values ['desc']")

    def test_request_body_and_media_type_changes(self):
        candidate = _candidate()
        body = candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/xml"] = body["content"].pop("application/json")
        candidate["paths"]["/users"]["get"]["requestBody"] = {"content": {}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/users", "GET", "requestBody", "request_body_added", False),
                ("/users", "POST", "requestBody/application/json", "media_type_removed", True),
                ("/users", "POST", "requestBody/application/xml", "media_type_added", False),
            ],
        )

    def test_recursive_refs_terminate(self):
        base = {
            "paths": {
                "/nodes": {
                    "get": {
                        "responses": {
                            "200": {
                                "content": {
                                    "application/json": {
                                        "schema": {"$ref": "#/components/schemas/Node"}
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "child": {"$ref": "#/components/schemas/Node"},
                        },
                    }
                }
            },
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            ["responses/200/application/json/properties/label"],
        )

    def test_report_is_sorted_and_deterministic(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertIsInstance(first, OpenApiDiffReport)
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")
        self.assertEqual(len(first.breaking_changes), len(first.changes))

    def test_rejects_non_mapping_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
