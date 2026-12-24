import copy
import unittest

from repo_ready.openapi_diff_d24a6_256 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffReport,
    diff_openapi,
)


def _base():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "parameters": [{"name": "tenant", "in": "header", "required": True}],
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
                            "description": "ok",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/User"},
                                    }
                                }
                            },
                        },
                        "404": {"description": "missing"},
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/NewUser"}
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "delete": {
                    "parameters": [{"name": "id", "in": "path", "schema": {"type": "string"}}],
                    "responses": {"204": {"description": "deleted"}},
                }
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "zip": {"type": "string"},
                            },
                        },
                    },
                },
                "NewUser": {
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
                },
            }
        },
    }


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


class TestIdenticalDocuments(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents(self):
        self.assertEqual(diff_openapi({}, {}), DiffReport(()))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_records(report), [("/users/{id}", "", "", "path_removed", BREAKING)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report), [("/users", "post", "", "operation_removed", BREAKING)]
        )

    def test_removed_response_status(self):
        candidate = _base()
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report), [("/users", "get", "responses.404", "response_removed", BREAKING)]
        )

    def test_removed_response_property(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "get", "responses.200.application/json[].id",
                    "response_field_removed", BREAKING,
                )
            ],
        )

    def test_narrowed_request_enum(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin",
            "member",
        ]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "post", "requestBody.application/json.role",
                    "request_enum_narrowed", BREAKING,
                )
            ],
        )
        self.assertIn("'guest'", report.changes[0].message)

    def test_narrowed_parameter_enum(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "parameters.query.sort", "request_enum_narrowed", BREAKING)],
        )

    def test_changed_type(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["type"] = "string"
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "parameters.query.limit", "request_type_changed", BREAKING)],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "parameters.query.org", "required_parameter_added", BREAKING)],
        )

    def test_optional_parameter_became_required(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", BREAKING)],
        )

    def test_path_level_required_parameter_applies_to_every_operation(self):
        candidate = _base()
        candidate["paths"]["/users"]["parameters"].append(
            {"name": "region", "in": "header", "required": True}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in report.changes],
            [("get", "required_parameter_added"), ("post", "required_parameter_added")],
        )

    def test_new_required_request_field(self):
        candidate = _base()
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "post", "requestBody.application/json.email",
                    "required_request_field_added", BREAKING,
                )
            ],
        )

    def test_existing_request_field_became_required(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            [c.kind for c in report.changes], ["request_field_became_required"]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_request_body_became_required(self):
        base = _base()
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, _base())
        self.assertEqual(
            _records(report),
            [("/users", "post", "requestBody", "request_body_became_required", BREAKING)],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_is_non_breaking(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {
            "type": "string"
        }
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "post", "requestBody.application/json.nickname",
                    "request_field_added", NON_BREAKING,
                )
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_is_non_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "cursor", "in": "query"}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [("/users", "get", "parameters.query.cursor", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_added_endpoints_responses_and_response_fields(self):
        candidate = _base()
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                ("/teams", "", "", "path_added", NON_BREAKING),
                (
                    "/users", "get", "responses.200.application/json[].email",
                    "response_field_added", NON_BREAKING,
                ),
                ("/users", "post", "responses.409", "response_added", NON_BREAKING),
                ("/users/{id}", "get", "", "operation_added", NON_BREAKING),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_widened_request_enum_is_non_breaking(self):
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append(
            "owner"
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in report.changes], ["request_enum_widened"])
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["address"]["properties"][
            "zip"
        ]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "get", "responses.200.application/json[].address.zip",
                    "response_field_removed", BREAKING,
                )
            ],
        )

    def test_nested_request_fields(self):
        candidate = _base()
        address = candidate["components"]["schemas"]["NewUser"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/users", "post", "requestBody.application/json.address.country",
                    "required_request_field_added", BREAKING,
                ),
                (
                    "/users", "post", "requestBody.application/json.address.zip",
                    "request_field_added", NON_BREAKING,
                ),
            ],
        )

    def test_recursive_schema_terminates(self):
        base = _base()
        user = base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["title"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            ["responses.200.application/json[].title"],
        )


class TestReportAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/accounts"] = {"get": {"responses": {}}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "org", "in": "query", "required": True}
        )
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.kind) for c in first.changes],
            [
                ("/accounts", "path_added"),
                ("/users", "required_parameter_added"),
                ("/users", "response_removed"),
                ("/users/{id}", "path_removed"),
            ],
        )

    def test_to_dict(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(_base(), candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(
            payload["changes"],
            [
                Change(
                    "/users/{id}", "", "", "path_removed", BREAKING,
                    "path /users/{id} was removed",
                ).to_dict()
            ],
        )

    def test_rejects_non_mapping_document(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})

    def test_rejects_malformed_paths(self):
        with self.assertRaises(ValueError):
            diff_openapi({"paths": []}, {})

    def test_rejects_unresolved_ref(self):
        candidate = _base()
        del candidate["components"]["schemas"]["NewUser"]
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
