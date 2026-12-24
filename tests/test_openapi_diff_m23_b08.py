import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import ChangeRecord, OpenApiDiff, diff_openapi


def _json_body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _base():
    return {
        "openapi": "3.0.3",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
                    "responses": {
                        "200": _json_body(
                            {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
                        ),
                    },
                },
                "post": {
                    "requestBody": _json_body(
                        {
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
                    ),
                    "responses": {"201": _json_body({"$ref": "#/components/schemas/User"})},
                },
            },
            "/users/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True}],
                "get": {"responses": {"200": {}, "404": {}}},
                "delete": {"responses": {"204": {}}},
            },
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {
                                "email": {"type": "string"},
                                "nickname": {"type": "string"},
                            },
                        },
                    },
                }
            }
        },
    }


def _kinds(result):
    return [(c.path, c.method, c.pointer, c.kind, c.breaking) for c in result.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(_base(), _base())
        self.assertIsInstance(result, OpenApiDiff)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "", "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result), [("/users/{id}", "delete", "", "operation_removed", True)]
        )

    def test_removed_response_status_is_breaking(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]["get"]["responses"]["404"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users/{id}", "get", "responses.404", "response_status_removed", True)],
        )

    def test_removed_response_property_is_breaking(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses.200.application/json[].id",
                 "response_property_removed", True),
                ("/users", "post", "responses.201.application/json.id",
                 "response_property_removed", True),
            ],
        )

    def test_removed_request_property_is_not_breaking(self):
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        del schema["properties"]["address"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.address",
              "request_property_removed", False)],
        )
        self.assertFalse(result.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.header.tenant", "required_parameter_added", True)],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.limit", "parameter_became_required", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameters.query.q", "optional_parameter_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameters_apply_to_every_operation(self):
        candidate = _base()
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            [(c.method, c.kind) for c in result.changes],
            [("delete", "required_parameter_added"), ("get", "required_parameter_added")],
        )


class TestRequestSchema(unittest.TestCase):
    def _request_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]

    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = _base()
        self._request_schema(candidate)["properties"]["bio"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.bio",
              "optional_request_property_added", False)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        candidate = _base()
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.email",
              "required_request_property_added", True)],
        )

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _base()
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.role",
              "request_property_became_required", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_enum_is_not(self):
        narrowed = _base()
        self._request_schema(narrowed)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(_base(), narrowed)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.role", "enum_narrowed", True)],
        )
        self.assertIn("'guest'", result.changes[0].message)

        widened = _base()
        self._request_schema(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(_base(), widened)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "request.application/json.role", "enum_widened", False)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self):
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["country"] = {"type": "string"}
        address["required"] = ["country"]
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "request.application/json.address.country",
                 "required_request_property_added", True),
                ("/users", "post", "request.application/json.address.zip",
                 "optional_request_property_added", False),
            ],
        )

    def test_nested_response_property_removed_through_ref_and_items(self):
        candidate = _base()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["email"]
        profile["properties"]["avatar"] = {"type": "string"}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "responses.200.application/json[].profile.avatar",
                 "optional_response_property_added", False),
                ("/users", "get", "responses.200.application/json[].profile.email",
                 "response_property_removed", True),
                ("/users", "post", "responses.201.application/json.profile.avatar",
                 "optional_response_property_added", False),
                ("/users", "post", "responses.201.application/json.profile.email",
                 "response_property_removed", True),
            ],
        )

    def test_recursive_schema_terminates(self):
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["tags"] = {"type": "array"}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            [c.pointer for c in result.changes],
            ["responses.200.application/json[].tags", "responses.201.application/json.tags"],
        )


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/health"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/users/{id}"]["patch"] = {"responses": {"200": {}}}
        candidate["paths"]["/users/{id}"]["get"]["responses"]["410"] = {}
        result = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_added", False),
                ("/users/{id}", "get", "responses.410", "response_status_added", False),
                ("/users/{id}", "patch", "", "operation_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self):
        candidate = _base()
        del candidate["paths"]["/users/{id}"]
        candidate["paths"]["/a"] = {"get": {}}
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "x", "in": "query", "required": True}
        )
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual([c.path for c in first.changes], ["/a", "/users", "/users/{id}"])
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(first.to_dict()["has_breaking_changes"])
        self.assertIsInstance(first.changes[0], ChangeRecord)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _base())

    def test_rejects_external_ref(self):
        candidate = _base()
        candidate["paths"]["/users"]["post"]["responses"]["201"] = _json_body(
            {"$ref": "other.yaml#/User"}
        )
        with self.assertRaises(ValueError):
            diff_openapi(_base(), candidate)


if __name__ == "__main__":
    unittest.main()
