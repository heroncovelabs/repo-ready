import unittest

from repo_ready.openapi_diff_m23_a08 import diff_openapi


def spec(paths, schemas=None):
    return {"openapi": "3.0.0", "paths": paths, "components": {"schemas": schemas or {}}}


def body(schema):
    return {"content": {"application/json": {"schema": schema}}}


def kinds(result):
    return [(c.path, c.method, c.kind, c.location) for c in result.changes]


class TestDiff(unittest.TestCase):
    def test_identical(self):
        s = spec({"/a": {"get": {"responses": {"200": {}}}}})
        r = diff_openapi(s, s)
        self.assertEqual(r.changes, ())
        self.assertFalse(r.has_breaking_changes)

    def test_removals_breaking(self):
        base = spec({"/a": {"get": {}, "post": {"responses": {"200": {}, "404": {}}}}, "/b": {"get": {}}})
        cand = spec({"/a": {"post": {"responses": {"200": {}}}}})
        r = diff_openapi(base, cand)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            kinds(r),
            [("/a", "get", "operation_removed", ""),
             ("/a", "post", "response_status_removed", "404"),
             ("/b", "", "path_removed", "")],
        )

    def test_required_param(self):
        base = spec({"/a": {"get": {"parameters": [{"name": "q", "in": "query"}]}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True},
            {"name": "n", "in": "query", "required": True},
            {"name": "o", "in": "query"}]}}})
        r = diff_openapi(base, cand)
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in r.changes],
            [("required_parameter_added", "query:n", True),
             ("optional_parameter_added", "query:o", False),
             ("parameter_became_required", "query:q", True)],
        )

    def test_additive_optional_non_breaking(self):
        base = spec({"/a": {"post": {"requestBody": body(
            {"type": "object", "properties": {"x": {"type": "string"}}})}}})
        cand = spec({"/a": {"post": {"requestBody": body(
            {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}}}),
            "responses": {"201": {}}}}})
        r = diff_openapi(base, cand)
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(
            sorted(c.kind for c in r.changes),
            ["request_field_added_optional", "response_status_added"],
        )

    def test_new_required_field_and_enum(self):
        mk = lambda props, req: spec({"/a": {"post": {"requestBody": body(
            {"type": "object", "required": req, "properties": props})}}})
        base = mk({"c": {"enum": ["a", "b"]}}, [])
        cand = mk({"c": {"enum": ["a"]}, "z": {"type": "string"}}, ["z"])
        r = diff_openapi(base, cand)
        self.assertEqual(
            sorted(c.kind for c in r.changes),
            ["request_enum_narrowed", "request_field_required_added"],
        )
        self.assertTrue(all(c.breaking for c in r.changes))

    def test_nested_refs_response(self):
        def mk(props):
            return spec(
                {"/u": {"get": {"responses": {"200": body({"$ref": "#/components/schemas/U"})}}}},
                {"U": {"type": "object", "properties": {"addr": {
                    "type": "object", "properties": props}}}},
            )
        r = diff_openapi(mk({"zip": {}, "city": {}}), mk({"city": {}, "geo": {}}))
        self.assertEqual(
            [(c.kind, c.location, c.breaking) for c in r.changes],
            [("response_property_added", "response 200[application/json].addr.geo", False),
             ("response_property_removed", "response 200[application/json].addr.zip", True)],
        )
        self.assertTrue(r.has_breaking_changes)

    def test_nested_request_required(self):
        def mk(req):
            return spec({"/a": {"post": {"requestBody": body({"type": "object", "properties": {
                "o": {"type": "object", "required": req, "properties": {"k": {}}}}})}}})
        r = diff_openapi(mk([]), mk(["k"]))
        self.assertEqual(r.changes[0].kind, "request_field_became_required")
        self.assertEqual(r.changes[0].location, "requestBody[application/json].o.k")

    def test_deterministic(self):
        base = spec({"/b": {"get": {}}, "/a": {"get": {}}})
        cand = spec({})
        self.assertEqual([c.path for c in diff_openapi(base, cand).changes], ["/a", "/b"])

    def test_bad_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
