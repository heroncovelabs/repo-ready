import unittest

from repo_ready.openapi_diff_d24e1_108 import diff_openapi


def spec(paths):
    return {"openapi": "3.0.0", "paths": paths}


def body(schema, required=True):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def kinds(diff):
    return [c.kind for c in diff.changes]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        s = spec({"/a": {"get": {"responses": {"200": {"description": "x"}}}}})
        d = diff_openapi(s, s)
        self.assertEqual(d.changes, ())
        self.assertFalse(d.has_breaking_changes)

    def test_removed_endpoint_method_and_response(self):
        base = spec({"/a": {"get": {"responses": {"200": {}, "404": {}}}, "post": {}},
                     "/b": {"get": {}}})
        cand = spec({"/a": {"get": {"responses": {"200": {}}}}})
        d = diff_openapi(base, cand)
        self.assertTrue(d.has_breaking_changes)
        self.assertEqual(sorted(kinds(d)),
                         ["method-removed", "path-removed", "response-removed"])
        self.assertTrue(all(c.breaking for c in d.changes))

    def test_new_required_param_breaking_optional_not(self):
        base = spec({"/a": {"get": {}}})
        cand = spec({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True},
            {"name": "p", "in": "query"}]}}})
        d = diff_openapi(base, cand)
        by = {c.location: c.severity for c in d.changes}
        self.assertEqual(by["GET /a param query:q"], "breaking")
        self.assertEqual(by["GET /a param query:p"], "non-breaking")
        self.assertTrue(d.has_breaking_changes)

    def test_param_becomes_required(self):
        def mk(r):
            return {"get": {"parameters": [{"name": "q", "in": "query", "required": r}]}}
        d = diff_openapi(spec({"/a": mk(False)}), spec({"/a": mk(True)}))
        self.assertEqual(d.changes[0].kind, "param-required")
        self.assertTrue(d.has_breaking_changes)

    def test_additive_optional_field_non_breaking(self):
        def mk(props):
            return spec({"/a": {"post": {"requestBody": body(
                {"type": "object", "properties": props})}}})
        d = diff_openapi(mk({"a": {"type": "string"}}),
                         mk({"a": {"type": "string"}, "b": {"type": "string"}}))
        self.assertEqual(len(d.changes), 1)
        self.assertEqual(d.changes[0].kind, "property-added")
        self.assertFalse(d.has_breaking_changes)

    def test_new_required_request_field(self):
        def mk(props, req):
            return spec({"/a": {"post": {"requestBody": body(
                {"type": "object", "properties": props, "required": req})}}})
        d = diff_openapi(mk({"a": {}}, []), mk({"a": {}, "b": {}}, ["b"]))
        self.assertTrue(d.has_breaking_changes)
        d = diff_openapi(mk({"a": {}}, []), mk({"a": {}}, ["a"]))
        self.assertEqual(d.changes[0].kind, "property-required")
        self.assertTrue(d.has_breaking_changes)

    def test_enum_narrowed_and_widened(self):
        def mk(e):
            return spec({"/a": {"post": {"requestBody": body(
                {"type": "object", "properties": {"s": {"type": "string", "enum": e}}})}}})
        d = diff_openapi(mk(["a", "b"]), mk(["a"]))
        self.assertEqual(d.changes[0].kind, "enum-narrowed")
        self.assertTrue(d.has_breaking_changes)
        d = diff_openapi(mk(["a"]), mk(["a", "b"]))
        self.assertFalse(d.has_breaking_changes)

    def test_nested_response_property_removed(self):
        def mk(inner):
            return spec({"/a": {"get": {"responses": {"200": resp(
                {"type": "object", "properties": {
                    "user": {"type": "object", "properties": inner}}})}}}})
        d = diff_openapi(mk({"id": {}, "name": {}}), mk({"id": {}}))
        self.assertEqual(len(d.changes), 1)
        self.assertEqual(d.changes[0].location,
                         "GET /a response 200 application/json.user.name")
        self.assertTrue(d.has_breaking_changes)

    def test_ref_resolution_and_array_items(self):
        def mk(props):
            return {
                "paths": {"/a": {"get": {"responses": {"200": resp(
                    {"type": "array", "items": {"$ref": "#/components/schemas/U"}})}}}},
                "components": {"schemas": {"U": {"type": "object", "properties": props}}},
            }
        d = diff_openapi(mk({"id": {}, "x": {}}), mk({"id": {}}))
        self.assertTrue(d.has_breaking_changes)
        self.assertTrue(d.changes[0].location.endswith("[].x"))

    def test_type_change_breaking(self):
        def mk(t):
            return spec({"/a": {"get": {"responses": {"200": resp({"type": t})}}}})
        self.assertTrue(diff_openapi(mk("string"), mk("integer")).has_breaking_changes)

    def test_added_response_and_path_non_breaking(self):
        base = spec({"/a": {"get": {"responses": {"200": {}}}}})
        cand = spec({"/a": {"get": {"responses": {"200": {}, "404": {}}}}, "/b": {"get": {}}})
        d = diff_openapi(base, cand)
        self.assertEqual(sorted(kinds(d)), ["path-added", "response-added"])
        self.assertFalse(d.has_breaking_changes)

    def test_deterministic_sorted(self):
        base = spec({"/z": {"get": {}}, "/a": {"get": {}}})
        cand = spec({"/n": {"get": {}}})
        d1, d2 = diff_openapi(base, cand), diff_openapi(base, cand)
        self.assertEqual(d1, d2)
        self.assertEqual(list(d1.changes), sorted(d1.changes))

    def test_bad_input(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
