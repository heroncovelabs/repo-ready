import copy
import unittest

from repo_ready.openapi_diff_d24a6_220 import BREAKING, NON_BREAKING, diff_openapi


def make_spec() -> dict:
    return {
        "openapi": "3.0.0",
        "paths": {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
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
                        "404": {"description": "nf"},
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
                                        "address": {
                                            "type": "object",
                                            "properties": {"zip": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        }
                    },
                    "responses": {"201": {"description": "ok"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        },
    }


def kinds(diff) -> set:
    return {c.kind for c in diff.changes}


class OpenApiDiffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.base = make_spec()
        self.cand = copy.deepcopy(self.base)

    def test_identical(self) -> None:
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removed_path_and_method(self) -> None:
        del self.cand["paths"]["/health"]
        del self.cand["paths"]["/users"]["post"]
        d = diff_openapi(self.base, self.cand)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(kinds(d), {"path-removed", "method-removed"})

    def test_removed_response_code(self) -> None:
        del self.cand["paths"]["/users"]["get"]["responses"]["404"]
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"response-removed"})
        self.assertTrue(d.has_breaking_changes)

    def test_new_required_param(self) -> None:
        self.cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"required-parameter-added"})
        self.assertTrue(d.has_breaking_changes)

    def test_optional_param_and_additions_non_breaking(self) -> None:
        self.cand["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "schema": {"type": "string"}}
        )
        self.cand["paths"]["/new"] = {"get": {"responses": {"200": {"description": "x"}}}}
        self.cand["paths"]["/users"]["get"]["responses"]["500"] = {"description": "err"}
        d = diff_openapi(self.base, self.cand)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual({c.severity for c in d.changes}, {NON_BREAKING})

    def test_param_becomes_required(self) -> None:
        self.cand["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"parameter-now-required"})

    def test_additive_optional_request_field(self) -> None:
        schema = self.cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["nick"] = {"type": "string"}
        d = diff_openapi(self.base, self.cand)
        self.assertFalse(d.has_breaking_changes)
        self.assertEqual(kinds(d), {"optional-field-added"})

    def test_new_required_request_field(self) -> None:
        schema = self.cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["age"] = {"type": "integer"}
        schema["required"].append("age")
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"required-field-added"})
        self.assertTrue(d.has_breaking_changes)

    def test_narrowed_enum(self) -> None:
        schema = self.cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["a"]
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"enum-narrowed"})
        self.assertTrue(d.has_breaking_changes)

    def test_widened_enum_non_breaking(self) -> None:
        schema = self.cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["a", "b", "c"]
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"enum-widened"})
        self.assertFalse(d.has_breaking_changes)

    def test_removed_response_property_nested(self) -> None:
        schema = self.cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        del schema["properties"]["profile"]["properties"]["email"]
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(len(d.changes), 1)
        change = d.changes[0]
        self.assertEqual(change.kind, "response-property-removed")
        self.assertTrue(change.location.endswith("profile.email"))
        self.assertTrue(d.has_breaking_changes)

    def test_nested_request_required_field(self) -> None:
        schema = self.cand["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["address"]["properties"]["city"] = {"type": "string"}
        schema["properties"]["address"]["required"] = ["city"]
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"required-field-added"})
        self.assertTrue(d.changes[0].location.endswith("address.city"))

    def test_type_change(self) -> None:
        schema = self.cand["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        schema["properties"]["id"]["type"] = "string"
        d = diff_openapi(self.base, self.cand)
        self.assertEqual(kinds(d), {"type-changed"})

    def test_ref_resolution(self) -> None:
        base = {"paths": {"/a": {"get": {"responses": {"200": {"content": {"application/json": {
            "schema": {"$ref": "#/components/schemas/A"}}}}}}}},
            "components": {"schemas": {"A": {"type": "object", "properties": {"x": {"type": "string"}}}}}}
        cand = copy.deepcopy(base)
        del cand["components"]["schemas"]["A"]["properties"]["x"]
        d = diff_openapi(base, cand)
        self.assertEqual(kinds(d), {"response-property-removed"})

    def test_deterministic_sorted(self) -> None:
        del self.cand["paths"]["/health"]
        del self.cand["paths"]["/users"]["get"]["responses"]["404"]
        self.cand["paths"]["/zzz"] = {}
        first = diff_openapi(self.base, self.cand)
        second = diff_openapi(self.base, self.cand)
        self.assertEqual(first, second)
        locs = [c.location for c in first.changes]
        self.assertEqual(locs, sorted(locs))
        self.assertIs(first.has_breaking_changes, True)
        self.assertEqual(first.as_dict()["changes"][0]["severity"], BREAKING)

    def test_bad_input(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
