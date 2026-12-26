import copy
import unittest

from repo_ready.openapi_diff_d26o7b_126 import (
    BREAKING,
    CHANGE_SEVERITY,
    NON_BREAKING,
    diff_openapi,
)


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": _json(
                        {
                            "type": "array",
                            "items": {"$ref": "#/components/schemas/User"},
                        }
                    ),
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
                "responses": {"201": _json({"$ref": "#/components/schemas/User"}), "400": {}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}},
            "delete": {"responses": {"204": {}}},
        },
        "/health": {"get": {"responses": {"200": {}}}},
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
                        "properties": {
                            "bio": {"type": "string"},
                            "avatar": {"type": "string"},
                        },
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(result):
    return [(c.kind, c.path, c.method, c.location) for c in result.changes]


class TestUnchanged(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_non_mapping_rejected(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, "nope")


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("path_removed", "/health", "", "")])
        self.assertEqual(result.changes[0].severity, BREAKING)
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("operation_removed", "/users/{id}", "delete", "")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("response_status_removed", "/users", "post", "response[400]")]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_property_via_shared_ref(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("response_property_removed", "/users", "get",
                 "response[200][application/json][].email"),
                ("response_property_removed", "/users", "post",
                 "response[201][application/json].email"),
                ("response_property_removed", "/users/{id}", "get",
                 "response[200][application/json].email"),
            ],
        )
        self.assertTrue(all(c.is_breaking for c in result.changes))


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("required_parameter_added", "/users", "get", "parameter[header].tenant")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("required_parameter_added", "/users", "get", "parameter[query].limit")],
        )
        self.assertIn("became required", result.changes[0].message)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("optional_parameter_added", "/users", "get", "parameter[query].q")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_parameter_enum_narrowed_is_breaking(self):
        base = _candidate()
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50, 100]}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"enum": [10, 50]}
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(result), [("enum_narrowed", "/users", "get", "parameter[query].limit")]
        )


class TestRequestSchema(unittest.TestCase):
    def _request_schema(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]

    def test_additive_optional_field_is_not_breaking(self):
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("request_field_added", "/users", "post", "request[application/json].nickname")],
        )
        self.assertEqual(result.changes[0].severity, NON_BREAKING)
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = _candidate()
        schema = self._request_schema(candidate)
        schema["properties"]["password"] = {"type": "string"}
        schema["required"].append("password")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("request_field_required", "/users", "post", "request[application/json].password")],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        self._request_schema(candidate)["required"].append("role")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("request_field_required", "/users", "post", "request[application/json].role")],
        )

    def test_enum_narrowed_and_widened(self):
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["role"]["enum"] = ["admin", "member"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("enum_narrowed", "/users", "post", "request[application/json].role")],
        )
        self.assertTrue(result.has_breaking_changes)

        widened = _candidate()
        self._request_schema(widened)["properties"]["role"]["enum"].append("owner")
        result = diff_openapi(BASE, widened)
        self.assertEqual(
            _summary(result),
            [("enum_widened", "/users", "post", "request[application/json].role")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_type_change_is_breaking(self):
        candidate = _candidate()
        self._request_schema(candidate)["properties"]["name"]["type"] = "integer"
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("type_changed", "/users", "post", "request[application/json].name")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_fields(self):
        candidate = _candidate()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["properties"]["country"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["country"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("request_field_required", "/users", "post",
                 "request[application/json].address.country"),
                ("request_field_added", "/users", "post",
                 "request[application/json].address.street"),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_properties(self):
        candidate = _candidate()
        profile = candidate["components"]["schemas"]["User"]["properties"]["profile"]
        del profile["properties"]["avatar"]
        profile["properties"]["website"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        kinds = {(c.kind, c.location) for c in result.changes if c.path == "/users/{id}"}
        self.assertEqual(
            kinds,
            {
                ("response_property_removed", "response[200][application/json].profile.avatar"),
                ("response_property_added", "response[200][application/json].profile.website"),
            },
        )
        self.assertTrue(result.has_breaking_changes)

    def test_self_referencing_schema_terminates(self):
        base = _candidate()
        user = base["components"]["schemas"]["User"]
        user["properties"]["manager"] = {"$ref": "#/components/schemas/User"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["properties"]["phone"] = {"type": "string"}
        result = diff_openapi(base, candidate)
        self.assertEqual(len(result.changes), 3)
        self.assertFalse(result.has_breaking_changes)


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_additions_are_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/metrics"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {}}}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        candidate["components"]["schemas"]["User"]["properties"]["age"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertFalse(result.has_breaking_changes)
        self.assertIn(("path_added", "/metrics", "", ""), _summary(result))
        self.assertIn(("operation_added", "/health", "head", ""), _summary(result))
        self.assertIn(
            ("response_status_added", "/health", "get", "response[503]"), _summary(result)
        )

    def test_changes_are_sorted_and_deterministic(self):
        candidate = _candidate()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            _summary(first),
            [
                ("path_removed", "/health", "", ""),
                ("required_parameter_added", "/users", "get", "parameter[query].limit"),
                ("response_status_added", "/users", "post", "response[409]"),
                ("operation_removed", "/users/{id}", "delete", ""),
            ],
        )
        self.assertEqual(len(first.breaking_changes), 3)

    def test_every_kind_has_a_known_severity(self):
        self.assertTrue(set(CHANGE_SEVERITY.values()) <= {BREAKING, NON_BREAKING})


if __name__ == "__main__":
    unittest.main()
