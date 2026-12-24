import copy
import unittest

from repo_ready.openapi_diff_d24a6_295 import diff_openapi


def spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
                            },
                        }}}},
                        "404": {},
                    },
                },
                "post": {"requestBody": {"content": {"application/json": {"schema": {
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "role": {"type": "string", "enum": ["a", "b"]},
                        "addr": {"type": "object", "properties": {"zip": {"type": "string"}}},
                    },
                }}}}},
            },
            "/old": {"get": {}},
        },
    }


def kinds(d):
    return {(c.kind, c.severity) for c in d.changes}


class TestDiff(unittest.TestCase):
    def test_identical(self):
        d = diff_openapi(spec(), spec())
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removals_breaking(self):
        c = spec()
        del c["paths"]["/old"]
        del c["paths"]["/users"]["post"]
        del c["paths"]["/users"]["get"]["responses"]["404"]
        d = diff_openapi(spec(), c)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(
            kinds(d),
            {("path_removed", "breaking"), ("method_removed", "breaking"), ("response_removed", "breaking")},
        )

    def test_new_required_param(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"] += [{"name": "tenant", "in": "header", "required": True}]
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {("required_parameter_added", "breaking")})

    def test_optional_param_and_became_required(self):
        c = spec()
        c["paths"]["/users"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True},
            {"name": "q", "in": "query"},
        ]
        d = diff_openapi(spec(), c)
        self.assertEqual(
            kinds(d), {("parameter_became_required", "breaking"), ("optional_parameter_added", "non-breaking")}
        )

    def test_additive_optional_field_non_breaking(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["nick"] = {"type": "string"}
        r = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        r["properties"]["email"] = {"type": "string"}
        d = diff_openapi(spec(), c)
        self.assertEqual(kinds(d), {("property_added", "non-breaking")})
        self.assertFalse(d.has_breaking_changes)

    def test_new_required_request_field_and_enum_narrowed(self):
        c = spec()
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["required"] = ["name", "role"]
        s["properties"]["role"]["enum"] = ["a"]
        d = diff_openapi(spec(), c)
        self.assertEqual(
            kinds(d), {("request_field_required_added", "breaking"), ("enum_narrowed", "breaking")}
        )

    def test_nested_diffs(self):
        c = spec()
        r = c["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del r["properties"]["owner"]["properties"]["name"]
        s = c["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        s["properties"]["addr"]["required"] = ["zip"]
        d = diff_openapi(spec(), c)
        details = {(x.kind, x.detail) for x in d.changes}
        self.assertIn(("response_property_removed", "/owner/name"), details)
        self.assertIn(("request_field_required_added", "/addr/zip"), details)

    def test_ref_resolution_and_determinism(self):
        b = spec()
        b["components"] = {"schemas": {"U": {"type": "object", "properties": {"x": {"type": "string"}}}}}
        b["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
            "$ref": "#/components/schemas/U"
        }
        c = copy.deepcopy(b)
        del c["components"]["schemas"]["U"]["properties"]["x"]
        del c["paths"]["/old"]
        d1, d2 = diff_openapi(b, c), diff_openapi(b, c)
        self.assertEqual(d1, d2)
        self.assertEqual(list(d1.changes), sorted(d1.changes, key=lambda x: x.sort_key()))
        self.assertIn("response_property_removed", {x.kind for x in d1.changes})


if __name__ == "__main__":
    unittest.main()
