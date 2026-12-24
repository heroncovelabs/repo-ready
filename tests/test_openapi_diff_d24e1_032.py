import copy
import unittest

from repo_ready.openapi_diff_d24e1_032 import ApiChange, DiffResult, diff_openapi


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
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "role": {
                                            "type": "string",
                                            "enum": ["admin", "member", "guest"],
                                        },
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
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/users/{id}": {
                "parameters": [
                    {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
                ],
                "get": {"responses": {"200": {"description": "ok"}}},
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "required": ["id"],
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


def _post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self):
        result = diff_openapi(_base(), _base())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_operation(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [
                ("/users/{id}", "get", "", "endpoint_removed", True),
                ("/users/{id}", "delete", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_records(result), [("/users/{id}", "delete", "", "endpoint_removed", True)])

    def test_removed_response_status_code(self):
        candidate = _base()
        candidate["paths"]["/users"]["post"]["responses"] = {"200": {"description": "ok"}}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [
                ("/users", "post", "response[200]", "response_added", False),
                ("/users", "post", "response[201]", "response_removed", True),
            ],
        )

    def test_removed_response_property_via_ref(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "response[200][application/json][].email", "property_removed", True)],
        )

    def test_response_property_no_longer_required(self):
        candidate = _base()
        candidate["components"]["schemas"]["User"]["required"] = []
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "response[200][application/json][].id",
              "property_became_optional", True)],
        )

    def test_removed_request_property_is_not_breaking(self):
        candidate = _base()
        del _post_schema(candidate)["properties"]["role"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role", "property_removed", False)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter header:tenant", "required_parameter_added", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter query:limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "parameter query:offset", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameters_are_inherited(self):
        candidate = _base()
        candidate["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
        ]
        self.assertEqual(diff_openapi(_base(), candidate).changes, ())


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = _base()
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].nickname",
              "optional_property_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = _base()
        schema = _post_schema(candidate)
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].team",
              "required_property_added", True)],
        )

    def test_existing_field_became_required(self):
        candidate = _base()
        _post_schema(candidate)["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role",
              "property_became_required", True)],
        )

    def test_enum_narrowed_is_breaking_and_widened_is_not(self):
        narrowed = _base()
        _post_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(_base(), narrowed)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role", "enum_narrowed", True)],
        )
        self.assertIn("'guest'", result.changes[0].message)

        widened = _base()
        _post_schema(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base(), widened)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].role", "enum_widened", False)],
        )

    def test_type_change_is_breaking(self):
        candidate = _base()
        _post_schema(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].name", "type_changed", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_required_field(self):
        candidate = _base()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].address.country",
              "required_property_added", True)],
        )

    def test_nested_request_optional_field(self):
        candidate = _base()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["street"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [("/users", "post", "request[application/json].address.street",
              "optional_property_added", False)],
        )

    def test_nested_response_property_removed_inside_array_items(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["bio"]
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(result),
            [
                ("/users", "get", "response[200][application/json][].profile.avatar",
                 "optional_property_added", False),
                ("/users", "get", "response[200][application/json][].profile.bio",
                 "property_removed", True),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        spec = _base()
        spec["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(spec)
        candidate["components"]["schemas"]["User"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(spec, candidate)
        self.assertEqual(
            _records(result),
            [("/users", "get", "response[200][application/json][].nickname",
              "optional_property_added", False)],
        )


class TestResultShape(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(copy.deepcopy(_base()), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            _records(first),
            [
                ("/orders", "get", "", "endpoint_added", False),
                ("/users", "get", "parameter header:tenant", "required_parameter_added", True),
                ("/users", "post", "request[application/json].nickname",
                 "optional_property_added", False),
                ("/users/{id}", "delete", "", "endpoint_removed", True),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 2)

    def test_to_dict(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        payload = diff_openapi(_base(), candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")

    def test_types(self):
        result = diff_openapi({}, {"paths": {"/a": {"get": {}}}})
        self.assertIsInstance(result, DiffResult)
        self.assertIsInstance(result.changes[0], ApiChange)
        with self.assertRaises(TypeError):
            diff_openapi([], {})

    def test_external_ref_rejected(self):
        candidate = _base()
        candidate["components"]["schemas"]["User"] = {"$ref": "other.yaml#/User"}
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
