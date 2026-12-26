import copy
import unittest

from repo_ready.openapi_diff_d26o8a_177 import diff_openapi


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "q", "in": "query"}],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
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
                            }
                        },
                        "404": {},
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
                                        "role": {"type": "string", "enum": ["a", "b"]},
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {}},
                },
            },
            "/old": {"get": {"responses": {"200": {}}}},
        },
    }


def kinds(result):
    return {(c.kind, c.location) for c in result.changes}


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        r = diff_openapi(spec(), spec())
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals(self):
        c = spec()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        r = diff_openapi(spec(), c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            kinds(r),
            {("path_removed", "/old"), ("method_removed", "post"), ("response_removed", "responses.404")},
        )

    def test_required_param_added(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"] = [
            {"name": "q", "in": "query", "required": True},
            {"name": "tenant", "in": "header", "required": True},
            {"name": "page", "in": "query"},
        ]
        r = diff_openapi(spec(), c)
        k = kinds(r)
        self.assertIn(("parameter_became_required", "parameters.query.q"), k)
        self.assertIn(("required_parameter_added", "parameters.header.tenant"), k)
        self.assertIn(("optional_parameter_added", "parameters.query.page"), k)
        self.assertEqual(len(r.breaking), 2)

    def test_additive_optional_non_breaking(self):
        c = spec()
        props = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]
        props["nick"] = {"type": "string"}
        c["paths"]["/new"] = {"get": {}}
        c["paths"]["/users"]["post"]["responses"]["400"] = {}
        r = diff_openapi(spec(), c)
        self.assertFalse(r.has_breaking_changes)
        self.assertTrue(r.changes)

    def test_new_required_field_and_enum(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["required"] = ["name", "age"]
        s["properties"]["age"] = {"type": "integer"}
        s["properties"]["role"]["enum"] = ["a"]
        k = kinds(diff_openapi(spec(), c))
        self.assertIn(("required_property_added", "requestBody.application/json.age"), k)
        self.assertIn(("enum_narrowed", "requestBody.application/json.role"), k)

    def test_nested_response_property_removed(self):
        c = spec()
        sch = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del sch["properties"]["profile"]["properties"]["email"]
        r = diff_openapi(spec(), c)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            kinds(r),
            {("response_property_removed", "responses.200.application/json.profile.email")},
        )

    def test_ref_and_determinism(self):
        b = {"paths": {"/a": {"post": {"requestBody": {"$ref": "#/components/requestBodies/R"}}}},
             "components": {"requestBodies": {"R": {"content": {"application/json": {
                 "schema": {"$ref": "#/components/schemas/S"}}}}},
                 "schemas": {"S": {"type": "object", "properties": {"x": {"type": "string"}}}}}}
        c = copy.deepcopy(b)
        c["components"]["schemas"]["S"]["required"] = ["x"]
        r1, r2 = diff_openapi(b, c), diff_openapi(b, c)
        self.assertEqual(r1, r2)
        self.assertEqual(kinds(r1), {("property_became_required", "requestBody.application/json.x")})
        keys = [ch.sort_key() for ch in diff_openapi(spec(), {"paths": {}}).changes]
        self.assertEqual(keys, sorted(keys))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
