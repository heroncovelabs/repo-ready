import copy
import unittest

from repo_ready.openapi_diff_d25o4_002 import diff_openapi


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "q", "in": "query", "schema": {"type": "string"}}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "profile": {"type": "object",
                                            "properties": {"name": {"type": "string"}}},
                            }}}}},
                        "404": {},
                    },
                },
                "post": {
                    "requestBody": {"content": {"application/json": {"schema": {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string", "enum": ["a", "b"]},
                        }}}}},
                    "responses": {"201": {}},
                },
            },
            "/health": {"get": {"responses": {"200": {}}}},
        },
    }


def kinds(diff):
    return {(c.kind, c.location) for c in diff.changes}


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertIs(d.has_breaking_changes, False)

    def test_removed_endpoint_and_method(self):
        c = spec()
        del c["paths"]["/health"]
        del c["paths"]["/users"]["post"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn(("path_removed", "/health"), kinds(d))
        self.assertIn(("method_removed", "POST /users"), kinds(d))

    def test_removed_response_status(self):
        c = spec()
        del c["paths"]["/users"]["get"]["responses"]["404"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn(("response_removed", "GET /users response 404"), kinds(d))

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}})
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn("parameter_added", {x.kind for x in d.changes})

    def test_optional_param_non_breaking(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"].append({"name": "x", "in": "query"})
        d = diff_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(len(d.changes), 1)

    def test_additive_optional_fields(self):
        c = spec()
        post = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        post["properties"]["nick"] = {"type": "string"}
        get = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        get["properties"]["extra"] = {"type": "string"}
        d = diff_openapi(spec(), c)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(len(d.changes), 2)

    def test_new_required_request_field(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["email"] = {"type": "string"}
        s["required"].append("email")
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn("required_property_added", {x.kind for x in d.changes})

    def test_enum_narrowed(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["role"]["enum"] = ["a"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertIn("enum_narrowed", {x.kind for x in d.changes})

    def test_nested_response_property_removed(self):
        c = spec()
        schema = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["properties"]["profile"]["properties"]["name"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertTrue(any(x.location.endswith("profile.name") and x.breaking for x in d.changes))

    def test_ref_resolution(self):
        b = {"paths": {"/a": {"get": {"responses": {"200": {"content": {"application/json": {
            "schema": {"$ref": "#/components/schemas/A"}}}}}}}},
            "components": {"schemas": {"A": {"type": "object",
                                             "properties": {"x": {"type": "string"}}}}}}
        c = copy.deepcopy(b)
        c["components"]["schemas"]["A"]["properties"] = {}
        self.assertTrue(diff_openapi(b, c).has_breaking_changes)

    def test_deterministic_sorted(self):
        c = spec()
        del c["paths"]["/health"]
        del c["paths"]["/users"]["post"]
        d1, d2 = diff_openapi(spec(), c), diff_openapi(spec(), c)
        self.assertEqual(d1, d2)
        locs = [x.location for x in d1.changes]
        self.assertEqual(locs, sorted(locs))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
