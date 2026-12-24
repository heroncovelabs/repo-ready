import copy
import unittest

from repo_ready.openapi_diff_d24e1_068 import Change, DiffResult, diff_openapi


def _base_spec():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "required": False}],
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
                                            "properties": {"city": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "delete": {"responses": {"204": {"description": "deleted"}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "profile": {
                            "type": "object",
                            "properties": {"email": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _kinds(result):
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class TestIdenticalSpecs(unittest.TestCase):
    def test_no_changes(self):
        result = diff_openapi(_base_spec(), _base_spec())
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_endpoint(self):
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "endpoint_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "", "endpoint_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _base_spec()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "response.400", "response_status_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property(self):
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "response.200.items[].id", "response_field_removed")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_enum(self):
        candidate = _base_spec()
        role = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]
        role["schema"]["properties"]["role"]["enum"] = ["admin"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "request.role", "enum_narrowed")])
        self.assertTrue(result.has_breaking_changes)

    def test_changed_type(self):
        candidate = _base_spec()
        candidate["components"]["schemas"]["User"]["properties"]["id"] = {"type": "string"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users", "get", "response.200.items[].id", "type_changed")])
        self.assertTrue(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameter.header.tenant", "parameter_added_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_became_required(self):
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameter.query.limit", "parameter_became_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _base_spec()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameter.query.offset", "parameter_added_optional")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_is_inherited(self):
        candidate = _base_spec()
        candidate["paths"]["/users/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True}
        ]
        self.assertEqual(diff_openapi(_base_spec(), candidate).changes, ())


class TestRequestFields(unittest.TestCase):
    def _request_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_new_required_request_field(self):
        candidate = _base_spec()
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "request.email", "request_field_added_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_became_required(self):
        candidate = _base_spec()
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "request.role", "request_field_became_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _base_spec()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "response.200.items[].created", "response_field_added"),
                ("/users", "post", "request.nickname", "request_field_added_optional"),
                ("/users", "post", "response.409", "response_status_added"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = _base_spec()
        self._request_schema(candidate)["properties"]["role"]["enum"].append("guest")
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "request.role", "enum_widened")])
        self.assertFalse(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_made_required(self):
        candidate = _base_spec()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "request.address.zip", "request_field_added_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_removed_through_ref(self):
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["email"]
        result = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "response.200.items[].profile.email", "response_field_removed")],
        )
        self.assertIn("GET /users", result.changes[0].message)


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/accounts"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        first = diff_openapi(_base_spec(), candidate)
        second = diff_openapi(_base_spec(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            _kinds(first),
            [
                ("/accounts", "get", "", "endpoint_added"),
                ("/users", "get", "parameter.query.limit", "parameter_became_required"),
                ("/users", "post", "response.400", "response_status_removed"),
                ("/users/{id}", "delete", "", "endpoint_removed"),
            ],
        )
        self.assertTrue(first.has_breaking_changes)

    def test_to_dict(self):
        candidate = _base_spec()
        del candidate["paths"]["/users/{id}"]
        payload = diff_openapi(_base_spec(), candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "endpoint_removed")
        self.assertIsInstance(Change(**payload["changes"][0]), Change)


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_document(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _base_spec())

    def test_unresolved_ref(self):
        candidate = _base_spec()
        del candidate["components"]["schemas"]["User"]
        with self.assertRaises(ValueError):
            diff_openapi(_base_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
