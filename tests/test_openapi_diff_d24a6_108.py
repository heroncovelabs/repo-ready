import copy
import unittest

from repo_ready.openapi_diff_d24a6_108 import BREAKING, NON_BREAKING, diff_openapi

JSON = "application/json"


def make_spec():
    return {
        "openapi": "3.0.0",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {
                        "200": {"content": {JSON: {"schema": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "name": {"type": "string"},
                                "owner": {"type": "object",
                                          "properties": {"email": {"type": "string"}}},
                            },
                        }}}},
                        "404": {"description": "not found"},
                    },
                },
                "post": {
                    "requestBody": {"content": {JSON: {"schema": {
                        "type": "object",
                        "required": ["name"],
                        "properties": {
                            "name": {"type": "string"},
                            "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                            "address": {"type": "object",
                                        "properties": {"zip": {"type": "string"}}},
                        },
                    }}}},
                    "responses": {"201": {"description": "ok"}},
                },
            },
            "/owners": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
    }


def kinds(result, severity=None):
    return {(c.location, c.kind) for c in result.changes if severity in (None, c.severity)}


def post_schema(spec):
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"][JSON]["schema"]


def get_schema(spec):
    return spec["paths"]["/pets"]["get"]["responses"]["200"]["content"][JSON]["schema"]


class OpenApiDiffTest(unittest.TestCase):
    def setUp(self):
        self.base = make_spec()
        self.cand = copy.deepcopy(self.base)

    def test_identical(self):
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(r.changes, ())
        self.assertIs(r.has_breaking_changes, False)

    def test_removed_endpoint_and_method(self):
        del self.cand["paths"]["/owners"]
        del self.cand["paths"]["/pets"]["post"]
        r = diff_openapi(self.base, self.cand)
        self.assertIs(r.has_breaking_changes, True)
        self.assertEqual(kinds(r, BREAKING),
                         {("/owners", "path-removed"), ("POST /pets", "method-removed")})

    def test_removed_response_code(self):
        del self.cand["paths"]["/pets"]["get"]["responses"]["404"]
        r = diff_openapi(self.base, self.cand)
        self.assertIn(("GET /pets response 404", "response-removed"), kinds(r, BREAKING))

    def test_new_required_param(self):
        self.cand["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}})
        r = diff_openapi(self.base, self.cand)
        self.assertIn(("GET /pets param header:tenant", "required-parameter-added"),
                      kinds(r, BREAKING))

    def test_optional_param_is_non_breaking(self):
        self.cand["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "schema": {"type": "string"}})
        r = diff_openapi(self.base, self.cand)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(r.changes), 1)

    def test_additive_optional_field(self):
        post_schema(self.cand)["properties"]["nick"] = {"type": "string"}
        r = diff_openapi(self.base, self.cand)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(kinds(r, NON_BREAKING),
                         {("POST /pets request.nick", "optional-property-added")})

    def test_new_required_request_field(self):
        schema = post_schema(self.cand)
        schema["properties"]["nick"] = {"type": "string"}
        schema["required"] += ["nick", "kind"]
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(r, BREAKING),
                         {("POST /pets request.nick", "required-property-added"),
                          ("POST /pets request.kind", "property-now-required")})

    def test_narrowed_enum(self):
        post_schema(self.cand)["properties"]["kind"]["enum"] = ["cat", "dog"]
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(r, BREAKING), {("POST /pets request.kind", "enum-narrowed")})

    def test_widened_request_enum_non_breaking(self):
        post_schema(self.cand)["properties"]["kind"]["enum"].append("fish")
        self.assertFalse(diff_openapi(self.base, self.cand).has_breaking_changes)

    def test_removed_response_property_nested(self):
        del get_schema(self.cand)["properties"]["owner"]["properties"]["email"]
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(r, BREAKING),
                         {("GET /pets response 200.owner.email", "property-removed")})

    def test_nested_request_schema_diff(self):
        addr = post_schema(self.cand)["properties"]["address"]["properties"]
        addr["zip"]["type"] = "integer"
        addr["city"] = {"type": "string"}
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(r, BREAKING), {("POST /pets request.address.zip", "type-changed")})
        self.assertIn(("POST /pets request.address.city", "optional-property-added"),
                      kinds(r, NON_BREAKING))

    def test_ref_resolution(self):
        self.base["components"] = {"schemas": {"P": {
            "type": "object", "properties": {"a": {"type": "string"}}}}}
        self.base["paths"]["/owners"]["get"]["responses"]["200"] = {
            "content": {JSON: {"schema": {"$ref": "#/components/schemas/P"}}}}
        self.cand = copy.deepcopy(self.base)
        del self.cand["components"]["schemas"]["P"]["properties"]["a"]
        r = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(r, BREAKING), {("GET /owners response 200.a", "property-removed")})

    def test_deterministic_sorted(self):
        del self.cand["paths"]["/owners"]
        del self.cand["paths"]["/pets"]["post"]
        self.cand["paths"]["/new"] = {"get": {}}
        r1 = diff_openapi(self.base, self.cand)
        self.assertEqual(r1, diff_openapi(self.base, self.cand))
        keys = [c.sort_key() for c in r1.changes]
        self.assertEqual(keys, sorted(keys))


if __name__ == "__main__":
    unittest.main()
