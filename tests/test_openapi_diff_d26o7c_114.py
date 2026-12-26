import copy
import unittest

from repo_ready.openapi_diff_d26o7c_114 import Change, OpenApiDiff, compare_openapi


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
                        {"type": "array", "items": {"$ref": "#/components/schemas/User"}}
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


def _kinds(diff):
    return [(c.path, c.method, c.location, c.kind) for c in diff.changes]


class IdenticalTest(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        diff = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(diff, OpenApiDiff)
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", BASE)


class RemovalTest(unittest.TestCase):
    def test_removed_endpoint_is_breaking_and_hides_its_methods(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users/{id}", "", "", "endpoint_removed")])
        self.assertTrue(diff.changes[0].breaking)
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users/{id}"]["delete"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users/{id}", "delete", "", "method_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "post", "response.400", "response_removed")])
        self.assertTrue(diff.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["name"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "response.200.body[].name", "response_field_removed"),
                ("/users", "post", "response.201.body.name", "response_field_removed"),
                ("/users/{id}", "get", "response.200.body.name", "response_field_removed"),
            ],
        )
        self.assertTrue(all(change.breaking for change in diff.changes))


class AdditionTest(unittest.TestCase):
    def test_additions_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/teams"] = {"get": {"responses": {"200": {}}}}
        candidate["paths"]["/health"]["head"] = {"responses": {"200": {}}}
        candidate["paths"]["/health"]["get"]["responses"]["503"] = {}
        candidate["components"]["schemas"]["User"]["properties"]["email"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/health", "get", "response.503", "response_added"),
                ("/health", "head", "", "method_added"),
                ("/teams", "", "", "endpoint_added"),
                ("/users", "get", "response.200.body[].email", "response_field_added"),
                ("/users", "post", "response.201.body.email", "response_field_added"),
                ("/users/{id}", "get", "response.200.body.email", "response_field_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_additive_optional_request_field_and_param_are_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        body = candidate["paths"]["/users"]["post"]["requestBody"]
        body["content"]["application/json"]["schema"]["properties"]["nickname"] = {
            "type": "string"
        }
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "get", "parameter.query.q", "optional_param_added"),
                ("/users", "post", "request.body.nickname", "optional_field_added"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)


class RequiredTest(unittest.TestCase):
    def test_new_required_param_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter.header.tenant", "required_param_added")]
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_optional_param_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter.query.limit", "required_param_added")]
        )

    def test_parameter_ref_is_resolved(self):
        base = copy.deepcopy(BASE)
        base["components"]["parameters"] = {"Limit": {"name": "limit", "in": "query"}}
        base["paths"]["/users"]["get"]["parameters"] = [
            {"$ref": "#/components/parameters/Limit"}
        ]
        candidate = copy.deepcopy(base)
        candidate["components"]["parameters"]["Limit"]["required"] = True
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter.query.limit", "required_param_added")]
        )

    def test_newly_required_request_fields_are_breaking(self):
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]
        schema["required"].append("role")
        schema["properties"]["team"] = {"type": "string"}
        schema["required"].append("team")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request.body.role", "required_field_added"),
                ("/users", "post", "request.body.team", "required_field_added"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "post", "request.body", "request_body_required")]
        )


class EnumTest(unittest.TestCase):
    def _role(self, document):
        return document["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["role"]

    def test_narrowed_enum_is_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._role(candidate)["enum"] = ["admin", "member"]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "post", "request.body.role", "enum_narrowed")])
        self.assertIn('"guest"', diff.changes[0].message)
        self.assertTrue(diff.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = copy.deepcopy(BASE)
        self._role(candidate)["enum"].append("owner")
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(_kinds(diff), [("/users", "post", "request.body.role", "enum_widened")])
        self.assertFalse(diff.has_breaking_changes)

    def test_imposing_enum_on_parameter_is_breaking(self):
        base = copy.deepcopy(BASE)
        base["paths"]["/users"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/users"]["get"]["parameters"][0]["schema"]["enum"] = ["10", "50"]
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            _kinds(diff), [("/users", "get", "parameter.query.limit", "enum_narrowed")]
        )


class NestedSchemaTest(unittest.TestCase):
    def test_nested_request_field_changes(self):
        candidate = copy.deepcopy(BASE)
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"
        ]["schema"]["properties"]["address"]
        address["required"] = ["zip"]
        address["properties"]["country"] = {"type": "string"}
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(diff),
            [
                ("/users", "post", "request.body.address.country", "optional_field_added"),
                ("/users", "post", "request.body.address.zip", "required_field_added"),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_nested_response_property_removed_through_ref(self):
        candidate = copy.deepcopy(BASE)
        del candidate["components"]["schemas"]["User"]["properties"]["profile"]["properties"][
            "avatar"
        ]
        diff = compare_openapi(BASE, candidate)
        self.assertEqual(
            [c.location for c in diff.changes],
            [
                "response.200.body[].profile.avatar",
                "response.201.body.profile.avatar",
                "response.200.body.profile.avatar",
            ],
        )
        self.assertTrue(all(c.kind == "response_field_removed" for c in diff.changes))

    def test_recursive_schema_terminates(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["User"]["properties"]["manager"] = {
            "$ref": "#/components/schemas/User"
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["User"]["properties"]["id"]
        diff = compare_openapi(base, candidate)
        self.assertIn(
            ("/users/{id}", "get", "response.200.body.id", "response_field_removed"),
            _kinds(diff),
        )
        # The User/User reference pair is compared once, so the cycle stops at manager.
        self.assertNotIn(
            ("/users/{id}", "get", "response.200.body.manager.id", "response_field_removed"),
            _kinds(diff),
        )


class DeterminismTest(unittest.TestCase):
    def test_order_is_independent_of_key_order(self):
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users/{id}"]["delete"]
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        reordered_base = dict(reversed(list(BASE.items())))
        reordered_base["paths"] = dict(reversed(list(BASE["paths"].items())))
        reordered_candidate = copy.deepcopy(candidate)
        reordered_candidate["paths"] = dict(reversed(list(candidate["paths"].items())))
        first = compare_openapi(BASE, candidate)
        second = compare_openapi(reordered_base, reordered_candidate)
        self.assertEqual(first, second)
        self.assertEqual(
            _kinds(first),
            [
                ("/health", "", "", "endpoint_removed"),
                ("/users", "get", "parameter.query.limit", "required_param_added"),
                ("/users/{id}", "delete", "", "method_removed"),
            ],
        )
        self.assertEqual(
            [c.message for c in first.breaking_changes], [c.message for c in first.changes]
        )

    def test_change_to_dict(self):
        change = Change("/a", "get", "", "method_removed", True, "GET /a was removed")
        self.assertEqual(
            change.to_dict(),
            {
                "path": "/a",
                "method": "get",
                "location": "",
                "kind": "method_removed",
                "breaking": True,
                "message": "GET /a was removed",
            },
        )


if __name__ == "__main__":
    unittest.main()
