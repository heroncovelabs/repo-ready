import unittest

from repo_ready.openapi_diff_d26o7a_189 import BREAKING, NON_BREAKING, diff_openapi


def _doc(paths):
    return {"openapi": "3.0.0", "paths": paths}


def _body(schema, required=True):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _resp(schema):
    return {"200": {"content": {"application/json": {"schema": schema}}}}


def _codes(diff, severity=None):
    return [c.code for c in diff.changes if severity in (None, c.severity)]


class TestOpenApiDiff(unittest.TestCase):
    def test_identical(self):
        d = _doc({"/a": {"get": {"responses": {"200": {}}}}})
        r = diff_openapi(d, d)
        self.assertEqual(r.changes, ())
        self.assertIs(r.has_breaking_changes, False)

    def test_removals_are_breaking(self):
        base = _doc({"/a": {"get": {"responses": {"200": {}, "404": {}}}, "post": {}}, "/b": {"get": {}}})
        cand = _doc({"/a": {"get": {"responses": {"200": {}}}}})
        r = diff_openapi(base, cand)
        self.assertTrue(r.has_breaking_changes)
        self.assertEqual(
            sorted(_codes(r, BREAKING)), ["method-removed", "path-removed", "response-removed"]
        )

    def test_new_required_param(self):
        base = _doc({"/a": {"get": {}}})
        cand = _doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True},
            {"name": "o", "in": "query"},
        ]}}})
        r = diff_openapi(base, cand)
        self.assertEqual(_codes(r, BREAKING), ["param-required-added"])
        self.assertEqual(_codes(r, NON_BREAKING), ["param-optional-added"])

    def test_additive_optional_field(self):
        s1 = {"type": "object", "properties": {"x": {"type": "string"}}}
        s2 = {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "string"}}}
        r = diff_openapi(
            _doc({"/a": {"post": {"requestBody": _body(s1)}}}),
            _doc({"/a": {"post": {"requestBody": _body(s2)}}}),
        )
        self.assertFalse(r.has_breaking_changes)
        self.assertEqual(_codes(r), ["optional-field-added"])

    def test_new_required_request_field(self):
        s1 = {"type": "object", "properties": {"x": {"type": "string"}}}
        s2 = {"type": "object", "required": ["y"], "properties": {"x": {"type": "string"}, "y": {"type": "string"}}}
        r = diff_openapi(
            _doc({"/a": {"post": {"requestBody": _body(s1)}}}),
            _doc({"/a": {"post": {"requestBody": _body(s2)}}}),
        )
        self.assertEqual(_codes(r, BREAKING), ["request-field-required-added"])

    def test_nested_schema_and_response_removal(self):
        s1 = {"type": "object", "properties": {"u": {"type": "object", "properties": {"id": {"type": "integer"}, "n": {"type": "string"}}}}}
        s2 = {"type": "object", "properties": {"u": {"type": "object", "properties": {"id": {"type": "integer"}}}}}
        r = diff_openapi(
            _doc({"/a": {"get": {"responses": _resp(s1)}}}),
            _doc({"/a": {"get": {"responses": _resp(s2)}}}),
        )
        self.assertTrue(r.has_breaking_changes)
        self.assertTrue(r.changes[0].location.endswith(".u.n"))
        self.assertEqual(r.changes[0].code, "response-property-removed")

    def test_enum_narrowing_and_ref(self):
        def mk(vals):
            return {
                "paths": {"/a": {"post": {"requestBody": _body({"$ref": "#/components/schemas/E"})}}},
                "components": {"schemas": {"E": {"type": "object", "properties": {"k": {"type": "string", "enum": vals}}}}},
            }

        narrowed = diff_openapi(mk(["a", "b"]), mk(["a"]))
        self.assertEqual(_codes(narrowed, BREAKING), ["enum-narrowed"])
        widened = diff_openapi(mk(["a"]), mk(["a", "b"]))
        self.assertFalse(widened.has_breaking_changes)

    def test_deterministic_order(self):
        base = _doc({"/b": {"get": {}}, "/a": {"get": {}}})
        locs = [c.location for c in diff_openapi(base, _doc({})).changes]
        self.assertEqual(locs, sorted(locs))

    def test_type_error(self):
        with self.assertRaises(TypeError):
            diff_openapi([], {})


if __name__ == "__main__":
    unittest.main()
