import copy
import unittest

from repo_ready.openapi_diff_d27o9b_162 import BREAKING, NON_BREAKING, Change, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = {
    "openapi": "3.0.3",
    "info": {"title": "t", "version": "1"},
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _json({"type": "array", "items": {"$ref": "#/components/schemas/User"}})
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
                                "properties": {"city": {"type": "string"}},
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
                    "name": {"type": "string"},
                    "profile": {
                        "type": "object",
                        "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                    },
                },
            }
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(result):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in result.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_and_method_are_breaking(self):
        cand = _candidate()
        del cand["paths"]["/health"]
        del cand["paths"]["/users/{id}"]["delete"]
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "", "", "path_removed", BREAKING),
                ("/users/{id}", "delete", "", "operation_removed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self):
        cand = _candidate()
        cand["paths"]["/status"] = {"get": {}}
        cand["paths"]["/health"]["head"] = {}
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [
                ("/health", "head", "", "operation_added", NON_BREAKING),
                ("/status", "", "", "path_added", NON_BREAKING),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        cand = _candidate()
        del cand["paths"]["/users"]["post"]["responses"]["400"]
        cand["paths"]["/users"]["post"]["responses"]["409"] = {}
        self.assertEqual(
            _kinds(diff_openapi(BASE, cand)),
            [
                ("/users", "post", "response.400", "response_status_removed", BREAKING),
                ("/users", "post", "response.409", "response_status_added", NON_BREAKING),
            ],
        )

    def test_newly_required_params_are_breaking(self):
        cand = _candidate()
        cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True}
        )
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "parameter.header.X-Tenant", "required_parameter_added", BREAKING),
                ("/users", "get", "parameter.query.limit", "parameter_became_required", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_optional_param_added_is_non_breaking(self):
        cand = _candidate()
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [("/users", "get", "parameter.query.offset", "optional_parameter_added", NON_BREAKING)],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_optional_fields_are_non_breaking(self):
        cand = _candidate()
        body = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]
        body["schema"]["properties"]["nickname"] = {"type": "string"}
        cand["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        result = diff_openapi(BASE, cand)
        self.assertIn(
            ("/users", "post", "request.application/json.nickname", "optional_request_field_added", NON_BREAKING),
            _kinds(result),
        )
        self.assertIn(
            ("/users/{id}", "get", "response.200.application/json.email", "response_property_added", NON_BREAKING),
            _kinds(result),
        )
        self.assertFalse(result.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        cand = _candidate()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["name", "email", "role"]
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "post", "request.application/json.email", "required_request_field_added", BREAKING),
                ("/users", "post", "request.application/json.role", "request_field_became_required", BREAKING),
            ],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        cand = _candidate()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member"]
        narrowed = diff_openapi(BASE, cand)
        self.assertEqual(
            narrowed.changes,
            (
                Change(
                    "/users",
                    "post",
                    "request.application/json.role",
                    "enum_narrowed",
                    BREAKING,
                    "removed ['guest']",
                ),
            ),
        )
        schema["properties"]["role"]["enum"] = ["admin", "member", "guest", "owner"]
        widened = diff_openapi(BASE, cand)
        self.assertEqual([c.kind for c in widened.changes], ["enum_widened"])
        self.assertFalse(widened.has_breaking_changes)

    def test_nested_schema_diffs(self):
        cand = _candidate()
        user = cand["components"]["schemas"]["User"]
        del user["properties"]["profile"]["properties"]["avatar"]
        user["properties"]["profile"]["properties"]["bio"]["type"] = "object"
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        address = schema["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        result = diff_openapi(BASE, cand)
        self.assertEqual(
            _kinds(result),
            [
                ("/users", "get", "response.200.application/json[].profile.avatar", "response_property_removed", BREAKING),
                ("/users", "get", "response.200.application/json[].profile.bio", "type_changed", BREAKING),
                ("/users", "post", "request.application/json.address.zip", "required_request_field_added", BREAKING),
                ("/users", "post", "response.201.application/json.profile.avatar", "response_property_removed", BREAKING),
                ("/users", "post", "response.201.application/json.profile.bio", "type_changed", BREAKING),
                ("/users/{id}", "get", "response.200.application/json.profile.avatar", "response_property_removed", BREAKING),
                ("/users/{id}", "get", "response.200.application/json.profile.bio", "type_changed", BREAKING),
            ],
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self):
        cand = _candidate()
        schema = cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["address"]
        self.assertEqual(
            _kinds(diff_openapi(BASE, cand)),
            [("/users", "post", "request.application/json.address", "request_field_removed", NON_BREAKING)],
        )

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        self.assertEqual(diff_openapi(base, copy.deepcopy(base)).changes, ())

    def test_result_is_deterministic_and_sorted(self):
        cand = _candidate()
        del cand["paths"]["/health"]
        cand["paths"]["/a"] = {"get": {}}
        cand["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        first = diff_openapi(BASE, cand)
        reordered = dict(reversed(list(cand["paths"].items())))
        second = diff_openapi(BASE, {**cand, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))


if __name__ == "__main__":
    unittest.main()
