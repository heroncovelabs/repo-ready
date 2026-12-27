import unittest

from repo_ready.openapi_diff_d27o9a_126 import diff_openapi


def spec(paths):
    return {"openapi": "3.0.0", "paths": paths}


def body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def resp(schema):
    return {"content": {"application/json": {"schema": schema}}}


def kinds(result):
    return [(c.kind, c.location, c.breaking) for c in result.changes]


class OpenApiDiffTests(unittest.TestCase):
    def test_identical(self):
        s = spec({"/a": {"get": {"responses": {"200": {}}}}})
        r = diff_openapi(s, s)
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals_breaking(self):
        base = spec({
            "/a": {"get": {"responses": {"200": {}, "404": {}}}, "post": {}},
            "/b": {"get": {}},
        })
        cand = spec({"/a": {"get": {"responses": {"200": {}}}}})
        r = diff_openapi(base, cand)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in r.changes],
            [("/a", "get", "response_removed"), ("/a", "post", "operation_removed"),
             ("/b", "", "path_removed")],
        )

    def test_required_param(self):
        base = spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True},
            {"name": "x", "in": "header", "required": True},
            {"name": "o", "in": "query"}]}}})
        r = diff_openapi(base, cand)
        self.assertEqual(
            kinds(r),
            [("required_parameter_added", "header:x", True),
             ("optional_parameter_added", "query:o", False),
             ("required_parameter_added", "query:q", True)],
        )

    def test_additive_optional_non_breaking(self):
        base = spec({"/a": {"post": {
            "requestBody": body({"type": "object", "properties": {"a": {"type": "string"}}}),
            "responses": {"200": resp({"type": "object", "properties": {}})}}}})
        cand = spec({"/a": {"post": {
            "requestBody": body({"type": "object", "properties": {
                "a": {"type": "string"}, "b": {"type": "string"}}}),
            "responses": {"200": resp({"type": "object", "properties": {"id": {}}}),
                          "201": {}}}}})
        r = diff_openapi(base, cand)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(len(r.changes), 3)

    def test_new_required_field_and_nested(self):
        def sch(extra_req, enum):
            return {"type": "object", "properties": {
                "user": {"type": "object", "required": extra_req,
                         "properties": {"name": {"type": "string"},
                                        "role": {"type": "string", "enum": enum}}}}}
        base = spec({"/a": {"post": {"requestBody": body(sch([], ["a", "b"]))}}})
        cand = spec({"/a": {"post": {"requestBody": body(sch(["name"], ["a"]))}}})
        r = diff_openapi(base, cand)
        self.assertEqual(
            kinds(r),
            [("required_field_added", "request:$.user.name", True),
             ("enum_narrowed", "request:$.user.role", True)],
        )

    def test_response_property_removed_nested_and_ref(self):
        base = {"paths": {"/a": {"get": {"responses": {"200": resp(
            {"$ref": "#/components/schemas/U"})}}}},
            "components": {"schemas": {"U": {"type": "object", "properties": {
                "p": {"type": "array", "items": {"type": "object",
                                                 "properties": {"id": {}, "x": {}}}}}}}}}
        cand = {"paths": {"/a": {"get": {"responses": {"200": resp(
            {"$ref": "#/components/schemas/U"})}}}},
            "components": {"schemas": {"U": {"type": "object", "properties": {
                "p": {"type": "array", "items": {"type": "object",
                                                 "properties": {"id": {}}}}}}}}}
        r = diff_openapi(base, cand)
        self.assertEqual(kinds(r), [("response_property_removed", "response:200:$.p[].x", True)])

    def test_deterministic_and_json_text(self):
        import json
        base = spec({"/b": {}, "/a": {}})
        r1 = diff_openapi(json.dumps(base), spec({}))
        r2 = diff_openapi(base, spec({}))
        self.assertEqual(r1, r2)
        self.assertEqual([c.path for c in r1.changes], ["/a", "/b"])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
