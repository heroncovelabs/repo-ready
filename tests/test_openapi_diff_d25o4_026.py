import copy
import unittest

from repo_ready.openapi_diff_d25o4_026 import BREAKING, NON_BREAKING, Change, diff_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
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
                                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                    "address": {
                                        "type": "object",
                                        "properties": {"city": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    },
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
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
            "User": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
)


def _kinds(result):
    return [(change.path, change.method, change.location, change.kind) for change in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "not a spec")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/health", "", "", "path_removed")])
        self.assertEqual(result.changes[0].severity, BREAKING)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/users/{id}", "delete", "", "operation_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_code(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(result), [("/users", "post", "responses.400", "response_removed")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property_through_ref(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "responses.200.application/json[].email", "response_property_removed")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_request_media_type(self):
        candidate = copy.deepcopy(BASE)
        body = candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"] = {"application/xml": body["content"]["application/json"]}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(change.kind, change.severity) for change in result.changes],
            [("request_media_type_removed", BREAKING), ("request_media_type_added", NON_BREAKING)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters.header.tenant", "required_parameter_added")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters.query.limit", "parameter_became_required")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users", "get", "parameters.query.offset", "optional_parameter_added")]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_applies_to_every_operation(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users/{id}"]["parameters"].append(
            {"name": "version", "in": "query", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            [change.method for change in result.changes if change.kind == "required_parameter_added"],
            ["delete", "get"],
        )


class TestRequestSchemas(unittest.TestCase):
    def _request_schema(self, spec):
        return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]

    def test_additive_optional_field_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody.application/json.nickname", "optional_request_property_added")],
        )
        self.assertEqual(result.changes[0].severity, NON_BREAKING)
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = self._request_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody.application/json.email", "required_request_property_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(result.changes[0].kind, "request_property_became_required")
        self.assertTrue(result.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result), [("/users", "post", "requestBody.application/json.role", "enum_narrowed")]
        )
        self.assertIn('"guest"', result.changes[0].detail)
        self.assertTrue(result.has_breaking_changes)

    def test_widened_request_enum_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, candidate)
        self.assertEqual([change.kind for change in result.changes], ["enum_widened"])
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._request_schema(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(BASE, candidate)
        self.assertEqual([change.kind for change in result.changes], ["type_changed"])
        self.assertTrue(result.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["post"]["requestBody"]["required"] = False
        result = diff_openapi(base, BASE)
        self.assertEqual([change.kind for change in result.changes], ["request_body_became_required"])
        self.assertTrue(result.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_required_request_field_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "post", "requestBody.application/json.address.zip", "required_request_property_added")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_removed_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "responses.200.application/json[].profile.avatar", "response_property_removed")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_added_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["site"] = {
            "type": "string"
        }
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "responses.200.application/json[].profile.site", "optional_response_property_added")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_response_enum_widening_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["status"] = {"enum": ["active"]}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["status"]["enum"].append("banned")
        result = diff_openapi(base, candidate)
        self.assertEqual([change.kind for change in result.changes], ["enum_widened"])
        self.assertTrue(result.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["team"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertIn(
            "responses.200.application/json[].team", [change.location for change in result.changes]
        )
        self.assertFalse(result.has_breaking_changes)


class TestDeterminism(unittest.TestCase):
    def _candidate(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        return candidate

    def test_changes_are_sorted(self):
        result = diff_openapi(BASE, self._candidate())
        self.assertEqual(list(result.changes), sorted(result.changes))
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_removed"),
                ("/orders", "", "", "path_added"),
                ("/users", "get", "parameters.query.q", "optional_parameter_added"),
                ("/users", "post", "responses.409", "response_added"),
                ("/users/{id}", "delete", "", "operation_removed"),
            ],
        )
        self.assertEqual(
            [change.detail for change in result.breaking_changes],
            ["path /health was removed", "DELETE /users/{id} was removed"],
        )

    def test_result_independent_of_key_order(self):
        candidate = self._candidate()
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        self.assertEqual(diff_openapi(BASE, candidate), diff_openapi(BASE, reordered))
        self.assertIsInstance(diff_openapi(BASE, candidate).changes[0], Change)


if __name__ == "__main__":
    unittest.main()
