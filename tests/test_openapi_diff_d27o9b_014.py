import copy
import unittest

from repo_ready.openapi_diff_d27o9b_014 import Change, DiffReport, diff_openapi


def _base() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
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
                        }
                    },
                },
                "post": {
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/NewUser"}
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "name": {"type": "string"},
                        "address": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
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


def _kinds(report: DiffReport) -> list[tuple[str, str, str, str]]:
    return [(c.kind, c.path, c.method, c.location) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking_and_hides_operations(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("path_removed", "/users/{id}", "", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("response_removed", "/users", "post", "response 400")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "response_property_removed",
                    "/users",
                    "get",
                    "response 200 application/json body[].name",
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("required_parameter_added", "/users", "get", "parameter header.X-Tenant")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("required_parameter_added", "/users", "get", "parameter query.limit")],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("optional_parameter_added", "/users", "get", "parameter query.offset")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_narrowed_parameter_enum_is_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][1]["schema"]["enum"] = ["asc"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("enum_narrowed", "/users", "get", "parameter query.sort")]
        )


class TestRequestFields(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["properties"]["nickname"] = {
            "type": "string"
        }
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("request_field_added", "/users", "post", "request application/json body.nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self) -> None:
        candidate = _base()
        schema = candidate["components"]["schemas"]["NewUser"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("request_field_required", "/users", "post", "request application/json body.email")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        candidate = _base()
        candidate["components"]["schemas"]["NewUser"]["required"].append("role")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [("request_field_required", "/users", "post", "request application/json body.role")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self) -> None:
        narrowed = _base()
        narrowed["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"] = [
            "admin",
            "member",
        ]
        report = diff_openapi(_base(), narrowed)
        self.assertEqual(
            _kinds(report),
            [("enum_narrowed", "/users", "post", "request application/json body.role")],
        )
        self.assertTrue(report.has_breaking_changes)

        widened = _base()
        widened["components"]["schemas"]["NewUser"]["properties"]["role"]["enum"].append("owner")
        report = diff_openapi(_base(), widened)
        self.assertEqual(
            _kinds(report),
            [("enum_widened", "/users", "post", "request application/json body.role")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_changes(self) -> None:
        candidate = _base()
        schemas = candidate["components"]["schemas"]
        new_address = schemas["NewUser"]["properties"]["address"]
        new_address["properties"]["country"] = {"type": "string"}
        new_address["required"] = ["country"]
        user_address = schemas["User"]["properties"]["address"]
        del user_address["properties"]["zip"]
        user_address["properties"]["street"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                (
                    "response_property_added",
                    "/users",
                    "get",
                    "response 200 application/json body[].address.street",
                ),
                (
                    "response_property_removed",
                    "/users",
                    "get",
                    "response 200 application/json body[].address.zip",
                ),
                (
                    "request_field_required",
                    "/users",
                    "post",
                    "request application/json body.address.country",
                ),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_recursive_schema_terminates(self) -> None:
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertIn(
            (
                "response_property_added",
                "/users",
                "get",
                "response 200 application/json body[].email",
            ),
            _kinds(report),
        )
        self.assertFalse(report.has_breaking_changes)


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["404"] = {"description": "missing"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("path_added", "/health", "", ""),
                ("response_added", "/users/{id}", "get", "response 404"),
                ("operation_added", "/users/{id}", "patch", ""),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        candidate["paths"]["/a"] = {}
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [c.kind for c in first.changes],
            ["path_added", "required_parameter_added", "response_removed", "path_removed"],
        )
        self.assertEqual(
            [c.kind for c in first.breaking_changes],
            ["required_parameter_added", "response_removed", "path_removed"],
        )
        self.assertIsInstance(first.changes[0], Change)
        self.assertTrue(first.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
