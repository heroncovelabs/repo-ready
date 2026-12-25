import copy
import unittest

from repo_ready.openapi_diff_d25o4_189 import BREAKING_KINDS, ApiChange, OpenApiDiff, diff_openapi

JSON = "application/json"

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            JSON: {
                                "schema": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "integer"},
                                            "name": {"type": "string"},
                                            "address": {
                                                "type": "object",
                                                "properties": {
                                                    "city": {"type": "string"},
                                                    "zip": {"type": "string"},
                                                },
                                            },
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "404": {"description": "not found"},
                },
            },
            "post": {
                "requestBody": {
                    "content": {
                        JSON: {
                            "schema": {
                                "type": "object",
                                "required": ["name"],
                                "properties": {
                                    "name": {"type": "string"},
                                    "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                    "profile": {
                                        "type": "object",
                                        "properties": {"bio": {"type": "string"}},
                                    },
                                },
                            }
                        }
                    }
                },
                "responses": {"201": {"description": "created"}},
            },
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
}

USERS_ITEM = ("paths", "/users", "get", "responses", "200", "content", JSON, "schema", "items")
CREATE_BODY = ("paths", "/users", "post", "requestBody", "content", JSON, "schema")


def _candidate():
    return copy.deepcopy(BASE)


def _node(spec, keys):
    for key in keys:
        spec = spec[key]
    return spec


def _records(diff):
    return [(c.kind, c.path, c.method, c.location, c.breaking) for c in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        diff = diff_openapi(BASE, _candidate())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_endpoint(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("endpoint_removed", "/users/{id}", "delete", "#", True)])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["post"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("endpoint_removed", "/users", "post", "#", True)])

    def test_removed_response_status_code(self):
        candidate = _candidate()
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(_records(diff), [("response_removed", "/users", "get", "#/responses/404", True)])

    def test_removed_response_property(self):
        candidate = _candidate()
        del _node(candidate, USERS_ITEM)["properties"]["name"]
        diff = diff_openapi(BASE, candidate)
        location = "#/responses/200/content/application~1json/schema/items/properties/name"
        self.assertEqual(_records(diff), [("property_removed", "/users", "get", location, True)])


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("required_parameter_added", "/users", "get", "#/parameters/header/tenant", True)],
        )

    def test_existing_parameter_became_required(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff),
            [("parameter_became_required", "/users", "get", "#/parameters/query/limit", True)],
        )

    def test_new_required_request_field(self):
        candidate = _candidate()
        body = _node(candidate, CREATE_BODY)
        body["properties"]["email"] = {"type": "string"}
        body["required"].append("email")
        diff = diff_openapi(BASE, candidate)
        location = "#/requestBody/content/application~1json/schema/properties/email"
        self.assertEqual(_records(diff), [("required_field_added", "/users", "post", location, True)])

    def test_existing_request_field_became_required(self):
        candidate = _candidate()
        _node(candidate, CREATE_BODY)["required"].append("role")
        diff = diff_openapi(BASE, candidate)
        location = "#/requestBody/content/application~1json/schema/properties/role"
        self.assertEqual(_records(diff), [("field_became_required", "/users", "post", location, True)])

    def test_request_body_became_required(self):
        candidate = _candidate()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(diff), [("request_body_became_required", "/users", "post", "#/requestBody", True)]
        )


class TestNonBreaking(unittest.TestCase):
    def test_additive_optional_request_field(self):
        candidate = _candidate()
        _node(candidate, CREATE_BODY)["properties"]["nickname"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        location = "#/requestBody/content/application~1json/schema/properties/nickname"
        self.assertEqual(_records(diff), [("property_added", "/users", "post", location, False)])
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_optional_parameter_endpoint_and_response(self):
        candidate = _candidate()
        users = candidate["paths"]["/users"]
        users["get"]["parameters"].append({"name": "offset", "in": "query", "schema": {"type": "integer"}})
        users["get"]["responses"]["500"] = {"description": "error"}
        users["put"] = {"responses": {"200": {"description": "ok"}}}
        _node(candidate, USERS_ITEM)["properties"]["email"] = {"type": "string"}
        diff = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.method, c.breaking) for c in diff.changes],
            [
                ("optional_parameter_added", "get", False),
                ("property_added", "get", False),
                ("response_added", "get", False),
                ("endpoint_added", "put", False),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_widened_enum(self):
        candidate = _candidate()
        _node(candidate, CREATE_BODY)["properties"]["role"]["enum"].append("owner")
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["enum_widened"])
        self.assertFalse(diff.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_narrowed_enum(self):
        candidate = _candidate()
        _node(candidate, CREATE_BODY)["properties"]["role"]["enum"] = ["admin", "member"]
        diff = diff_openapi(BASE, candidate)
        location = "#/requestBody/content/application~1json/schema/properties/role"
        self.assertEqual(_records(diff), [("enum_narrowed", "/users", "post", location, True)])
        self.assertIn("'guest'", diff.changes[0].message)

    def test_nested_response_property_removed_inside_array_items(self):
        candidate = _candidate()
        del _node(candidate, USERS_ITEM)["properties"]["address"]["properties"]["zip"]
        diff = diff_openapi(BASE, candidate)
        location = "#/responses/200/content/application~1json/schema/items/properties/address/properties/zip"
        self.assertEqual(_records(diff), [("property_removed", "/users", "get", location, True)])

    def test_nested_request_field_added_required_and_optional(self):
        candidate = _candidate()
        profile = _node(candidate, CREATE_BODY)["properties"]["profile"]
        profile["properties"]["avatar"] = {"type": "string"}
        profile["properties"]["age"] = {"type": "integer"}
        profile["required"] = ["age"]
        diff = diff_openapi(BASE, candidate)
        prefix = "#/requestBody/content/application~1json/schema/properties/profile/properties/"
        self.assertEqual(
            _records(diff),
            [
                ("required_field_added", "/users", "post", prefix + "age", True),
                ("property_added", "/users", "post", prefix + "avatar", False),
            ],
        )

    def test_nested_type_change(self):
        candidate = _candidate()
        _node(candidate, USERS_ITEM)["properties"]["address"]["properties"]["city"]["type"] = "integer"
        diff = diff_openapi(BASE, candidate)
        self.assertEqual([(c.kind, c.breaking) for c in diff.changes], [("type_changed", True)])


class TestGateAndOrdering(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/users/{id}"]
        _node(candidate, CREATE_BODY)["properties"]["nickname"] = {"type": "string"}
        del candidate["paths"]["/users"]["get"]["responses"]["404"]
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        first = diff_openapi(BASE, self._mixed_candidate())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed_candidate())
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(
            [c.kind for c in first.changes],
            ["endpoint_added", "response_removed", "property_added", "endpoint_removed"],
        )

    def test_gate_verdict_and_serialisation(self):
        diff = diff_openapi(BASE, self._mixed_candidate())
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertIs(diff.has_breaking_changes, True)
        self.assertEqual(
            [c.kind for c in diff.breaking_changes], ["response_removed", "endpoint_removed"]
        )
        payload = diff.to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0], diff.changes[0].to_dict())
        self.assertTrue(all(isinstance(c, ApiChange) for c in diff.changes))
        self.assertTrue(all(c.breaking == (c.kind in BREAKING_KINDS) for c in diff.changes))


if __name__ == "__main__":
    unittest.main()
