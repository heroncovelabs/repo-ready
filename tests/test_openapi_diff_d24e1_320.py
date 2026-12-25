import copy
import unittest

from repo_ready.openapi_diff_d24e1_320 import Change, diff_openapi


def _base():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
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
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
        "components": {
            "schemas": {
                "User": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "email": {"type": "string"},
                        "profile": {
                            "type": "object",
                            "properties": {"bio": {"type": "string"}, "avatar": {"type": "string"}},
                        },
                    },
                }
            }
        },
    }


def _post_schema(spec):
    return spec["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _records(diff):
    return [(c.path, c.method, c.location, c.kind) for c in diff.changes]


class TestIdentical(unittest.TestCase):
    def test_no_changes(self):
        diff = diff_openapi(_base(), _base())
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _base()
        del candidate["paths"]["/health"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(_records(diff), [("/health", None, "", "path_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(_records(diff), [("/users", "post", "", "operation_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status(self):
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(_records(diff), [("/users", "post", "responses[400]", "response_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_via_ref(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["email"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users",
                    "get",
                    "responses[200][application/json].items[].email",
                    "response_field_removed",
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)


class TestRequiredParamsAndFields(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter[header:tenant]", "required_parameter_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_parameter_became_required(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "get", "parameter[query:limit]", "parameter_became_required")],
        )

    def test_path_level_path_parameter_is_required(self):
        base = _base()
        base["paths"]["/users/{id}"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users/{id}"]["parameters"] = [{"name": "id", "in": "path"}]
        diff = diff_openapi(base, candidate)
        self.assertEqual(diff.changes[0].kind, "required_parameter_added")

    def test_new_required_request_field(self):
        candidate = _base()
        schema = _post_schema(candidate)
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].email", "required_field_added")],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_existing_field_became_required(self):
        candidate = _base()
        _post_schema(candidate)["required"].append("role")
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].role", "field_became_required")],
        )

    def test_request_body_became_required(self):
        candidate = _base()
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(diff.changes[0].kind, "request_body_became_required")
        self.assertTrue(diff.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self):
        candidate = _base()
        _post_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [("/users", "post", "requestBody[application/json].role", "enum_narrowed")],
        )
        self.assertIn("'admin'", diff.changes[0].detail)
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self):
        candidate = _base()
        _post_schema(candidate)["properties"]["role"]["enum"].append("guest")
        diff = diff_openapi(_base(), candidate)
        self.assertEqual([c.kind for c in diff.changes], ["enum_widened"])
        self.assertFalse(diff.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_changes_are_non_breaking(self):
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        _post_schema(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["User"]["properties"]["created"] = {"type": "string"}
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/users"]["delete"] = {"responses": {"204": {"description": "gone"}}}
        candidate["paths"]["/orgs"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/orgs", None, "", "path_added"),
                ("/users", "get", "parameter[query:offset]", "optional_parameter_added"),
                (
                    "/users",
                    "get",
                    "responses[200][application/json].items[].created",
                    "response_field_added",
                ),
                ("/users", "post", "requestBody[application/json].nickname", "optional_field_added"),
                ("/users", "post", "responses[409]", "response_added"),
                ("/users", "delete", "", "operation_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)
        self.assertTrue(all(not c.breaking for c in diff.changes))


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_changes(self):
        candidate = _base()
        address = _post_schema(candidate)["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["required"] = ["zip"]
        address["properties"]["city"]["type"] = "integer"
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [
                ("/users", "post", "requestBody[application/json].address.city", "type_changed"),
                (
                    "/users",
                    "post",
                    "requestBody[application/json].address.zip",
                    "required_field_added",
                ),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_response_property_removed(self):
        candidate = _base()
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"]["avatar"]
        diff = diff_openapi(_base(), candidate)
        self.assertEqual(
            _records(diff),
            [
                (
                    "/users",
                    "get",
                    "responses[200][application/json].items[].profile.avatar",
                    "response_field_removed",
                )
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_recursive_schema_terminates(self):
        base = _base()
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        diff = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in diff.changes], ["response_field_removed"])


class TestDeterminism(unittest.TestCase):
    def test_order_independent_of_input_order(self):
        candidate = _base()
        del candidate["paths"]["/health"]
        _post_schema(candidate)["properties"]["role"]["enum"] = ["member"]
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        reordered = dict(reversed(list(candidate["paths"].items())))
        reordered_candidate = dict(candidate, paths=reordered)
        first = diff_openapi(_base(), candidate)
        second = diff_openapi(_base(), reordered_candidate)
        self.assertEqual(first, second)
        self.assertEqual(
            [c.path for c in first.changes], sorted(c.path for c in first.changes)
        )

    def test_to_dict(self):
        change = Change("/a", "get", "", "operation_removed", "GET /a was removed")
        self.assertEqual(
            change.to_dict(),
            {
                "path": "/a",
                "method": "get",
                "location": "",
                "kind": "operation_removed",
                "breaking": True,
                "detail": "GET /a was removed",
            },
        )


if __name__ == "__main__":
    unittest.main()
