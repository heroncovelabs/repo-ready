import copy
import unittest

from repo_ready.openapi_diff_d25o3_026 import (
    BREAKING,
    NON_BREAKING,
    Change,
    diff_openapi,
)


def _base():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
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
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {"type": "string", "enum": ["admin", "member"]},
                                        "address": {
                                            "type": "object",
                                            "properties": {
                                                "city": {"type": "string"},
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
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
                            "properties": {"bio": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _post_body(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _user(spec):
    return spec["components"]["schemas"]["User"]


def _records(report):
    return [(c.severity, c.kind, c.path, c.method, c.location) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self):
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _base()
        del candidate["paths"]["/health"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_records(report), [(BREAKING, "endpoint_removed", "/health", "", "")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_records(report), [(BREAKING, "method_removed", "/users", "post", "")])

    def test_removed_response_status(self):
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "response_status_removed", "/users", "post", "responses.400")],
        )

    def test_removed_response_property(self):
        candidate = _base()
        del _user(candidate)["properties"]["email"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "response_property_removed", "/users", "get",
              "responses.200.application/json[].email")],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "required_parameter_added", "/users", "get", "parameters.header.tenant")],
        )

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "parameter_became_required", "/users", "get", "parameters.query.limit")],
        )

    def test_path_level_parameter_applies_to_operations(self):
        candidate = _base()
        candidate["paths"]["/health"]["parameters"] = [{"name": "probe", "in": "query", "required": True}]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "required_parameter_added", "/health", "get", "parameters.query.probe")],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "parameters.query.q")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = _base()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(NON_BREAKING, "optional_request_field_added", "/users", "post",
              "requestBody.application/json.nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = _base()
        body = _post_body(candidate)
        body["properties"]["age"] = {"type": "integer"}
        body["required"].append("age")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "required_request_field_added", "/users", "post",
              "requestBody.application/json.age")],
        )

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = _base()
        _post_body(candidate)["required"].append("role")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "request_field_became_required", "/users", "post",
              "requestBody.application/json.role")],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        narrowed = _base()
        _post_body(narrowed)["properties"]["role"]["enum"] = ["admin"]
        report = diff_openapi(_base(), narrowed)
        self.assertEqual(
            _records(report),
            [(BREAKING, "enum_narrowed", "/users", "post", "requestBody.application/json.role")],
        )

        widened = _base()
        _post_body(widened)["properties"]["role"]["enum"].append("guest")
        report = diff_openapi(_base(), widened)
        self.assertEqual(
            _records(report),
            [(NON_BREAKING, "enum_widened", "/users", "post", "requestBody.application/json.role")],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "request_body_became_required", "/users", "post", "requestBody")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field(self):
        candidate = _base()
        address = _post_body(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "required_request_field_added", "/users", "post",
              "requestBody.application/json.address.zip")],
        )

    def test_nested_response_property_removed_through_ref_and_items(self):
        candidate = _base()
        del _user(candidate)["properties"]["profile"]["properties"]["bio"]
        _user(candidate)["properties"]["profile"]["properties"]["avatar"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        location = "responses.200.application/json[].profile"
        self.assertEqual(
            _records(report),
            [
                (NON_BREAKING, "response_property_added", "/users", "get", f"{location}.avatar"),
                (BREAKING, "response_property_removed", "/users", "get", f"{location}.bio"),
            ],
        )

    def test_nested_type_change(self):
        candidate = _base()
        _post_body(candidate)["properties"]["address"]["properties"]["city"]["type"] = "integer"
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [(BREAKING, "type_changed", "/users", "post",
              "requestBody.application/json.address.city")],
        )

    def test_recursive_schema_terminates(self):
        base = _base()
        _user(base)["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        _user(candidate)["properties"]["team"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertFalse(report.has_breaking_changes)
        self.assertIn(
            (NON_BREAKING, "response_property_added", "/users", "get",
             "responses.200.application/json[].team"),
            _records(report),
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(report),
            [
                (NON_BREAKING, "method_added", "/health", "head", ""),
                (NON_BREAKING, "endpoint_added", "/orders", "", ""),
                (NON_BREAKING, "response_status_added", "/users", "post", "responses.409"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        candidate = _base()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [
                ("/health", "", "endpoint_removed"),
                ("/users", "get", "parameter_became_required"),
                ("/users", "post", "optional_request_field_added"),
                ("/users", "post", "response_status_removed"),
            ],
        )
        self.assertEqual(report.changes, diff_openapi(_base(), candidate).changes)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.breaking_changes), 3)

    def test_to_dict(self):
        candidate = _base()
        del candidate["paths"]["/health"]
        self.assertEqual(
            diff_openapi(_base(), candidate).to_dict(),
            {
                "has_breaking_changes": True,
                "changes": [
                    {
                        "severity": BREAKING,
                        "kind": "endpoint_removed",
                        "path": "/health",
                        "method": "",
                        "location": "",
                        "message": "path /health was removed",
                    }
                ],
            },
        )
        self.assertIsInstance(diff_openapi(_base(), candidate).changes[0], Change)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _base())


if __name__ == "__main__":
    unittest.main()
