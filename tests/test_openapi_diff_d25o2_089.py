import unittest

from repo_ready.openapi_diff_d25o2_089 import (
    BREAKING,
    NON_BREAKING,
    compare_specs,
)


def _spec(paths):
    return {"openapi": "3.0.3", "paths": paths}


def _kinds(report):
    return [(c.severity, c.kind) for c in report.changes]


def _body_op(properties, required=None, enum=None):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return {
        "requestBody": {"content": {"application/json": {"schema": schema}}},
        "responses": {"200": {"description": "ok"}},
    }


class TestCompareSpecsPaths(unittest.TestCase):
    def test_identical_specs_have_no_changes(self):
        spec = _spec({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_specs(spec, spec)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_specs_have_no_changes(self):
        report = compare_specs({}, {"paths": {}})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {}}}, "/b": {"get": {"responses": {}}}})
        cand = _spec({"/a": {"get": {"responses": {}}}})
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(BREAKING, "endpoint_removed")])
        self.assertEqual(report.changes[0].location, "GET /b")

    def test_removed_method_is_breaking(self):
        base = _spec({"/a": {"get": {"responses": {}}, "delete": {"responses": {}}}})
        cand = _spec({"/a": {"get": {"responses": {}}}})
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "endpoint_removed")])
        self.assertEqual(report.changes[0].location, "DELETE /a")

    def test_added_path_is_non_breaking(self):
        base = _spec({})
        cand = _spec({"/new": {"post": {"responses": {}}}})
        report = compare_specs(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "endpoint_added")])
        self.assertEqual(report.changes[0].location, "POST /new")

    def test_malformed_spec_raises(self):
        with self.assertRaises(TypeError):
            compare_specs(None, {})
        with self.assertRaises(ValueError):
            compare_specs({"paths": []}, {})


class TestCompareSpecsParameters(unittest.TestCase):
    def _op(self, params):
        return _spec({"/items": {"get": {"parameters": params, "responses": {}}}})

    def test_new_required_query_param_is_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "q", "in": "query", "required": True}])
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_added_required")])

    def test_new_optional_query_param_is_non_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "q", "in": "query"}])
        report = compare_specs(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "parameter_added")])

    def test_param_becoming_required_is_breaking(self):
        base = self._op([{"name": "q", "in": "query"}])
        cand = self._op([{"name": "q", "in": "query", "required": True}])
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_became_required")])

    def test_removed_param_is_non_breaking(self):
        base = self._op([{"name": "q", "in": "query"}])
        cand = self._op([])
        report = compare_specs(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "parameter_removed")])

    def test_new_path_parameter_is_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "id", "in": "path"}])
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "parameter_added_required")])

    def test_same_name_different_location_is_distinct(self):
        base = self._op([{"name": "id", "in": "query"}])
        cand = self._op([{"name": "id", "in": "header"}])
        report = compare_specs(base, cand)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "parameter_added"), (NON_BREAKING, "parameter_removed")],
        )


class TestCompareSpecsRequestBody(unittest.TestCase):
    def _spec_with(self, schema):
        return _spec(
            {
                "/users": {
                    "post": {
                        "requestBody": {
                            "content": {"application/json": {"schema": schema}}
                        },
                        "responses": {},
                    }
                }
            }
        )

    def test_new_required_request_field_is_breaking(self):
        base = self._spec_with({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                },
                "required": ["email"],
            }
        )
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(BREAKING, "required_field_added")])
        self.assertEqual(report.changes[0].location, "POST /users request field email")

    def test_additive_optional_field_is_non_breaking(self):
        base = self._spec_with({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "nickname": {"type": "string"},
                },
            }
        )
        report = compare_specs(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "property_added")])

    def test_existing_field_becoming_required_is_breaking(self):
        base = self._spec_with({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        )
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "field_became_required")])

    def test_narrowed_enum_is_breaking(self):
        base = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "color": {"type": "string", "enum": ["red", "green", "blue"]}
                },
            }
        )
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {"color": {"type": "string", "enum": ["red", "green"]}},
            }
        )
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(BREAKING, "enum_narrowed")])
        self.assertIn("'blue'", report.changes[0].message)
        self.assertEqual(report.changes[0].location, "POST /users request field color")

    def test_widened_enum_is_non_breaking(self):
        base = self._spec_with(
            {"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}}
        )
        cand = self._spec_with(
            {"type": "object", "properties": {"c": {"type": "string", "enum": ["a", "b"]}}}
        )
        report = compare_specs(base, cand)
        self.assertEqual(report.changes, ())

    def test_nested_object_field_diff(self):
        base = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {"zip": {"type": "string"}},
                    }
                },
            }
        )
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "address": {
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "country": {"type": "string"},
                        },
                        "required": ["country"],
                    }
                },
            }
        )
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "required_field_added")])
        self.assertEqual(
            report.changes[0].location,
            "POST /users request field address field country",
        )

    def test_nested_array_items_diff(self):
        base = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"a": {"type": "string"}}},
                    }
                },
            }
        )
        cand = self._spec_with(
            {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": ["a"],
                        },
                    }
                },
            }
        )
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "field_became_required")])
        self.assertEqual(
            report.changes[0].location, "POST /users request field tags items field a"
        )

    def test_changed_type_is_breaking(self):
        base = self._spec_with({"type": "object", "properties": {"n": {"type": "string"}}})
        cand = self._spec_with({"type": "object", "properties": {"n": {"type": "integer"}}})
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "type_changed")])


class TestCompareSpecsResponses(unittest.TestCase):
    def _spec_with(self, responses):
        return _spec({"/u": {"get": {"responses": responses}}})

    def test_removed_status_code_is_breaking(self):
        base = self._spec_with({"200": {"description": "ok"}, "404": {"description": "nf"}})
        cand = self._spec_with({"200": {"description": "ok"}})
        report = compare_specs(base, cand)
        self.assertEqual(_kinds(report), [(BREAKING, "status_removed")])
        self.assertIn("404", report.changes[0].message)

    def test_added_status_code_is_non_breaking(self):
        base = self._spec_with({"200": {"description": "ok"}})
        cand = self._spec_with({"200": {"description": "ok"}, "404": {"description": "nf"}})
        report = compare_specs(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(NON_BREAKING, "status_added")])

    def test_removed_response_property_is_breaking(self):
        base = self._spec_with(
            {
                "200": {
                    "description": "ok",
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "name": {"type": "string"},
                                },
                            }
                        }
                    },
                }
            }
        )
        cand = self._spec_with(
            {
                "200": {
                    "description": "ok",
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}},
                            }
                        }
                    },
                }
            }
        )
        report = compare_specs(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [(BREAKING, "property_removed")])
        self.assertEqual(report.changes[0].location, "GET /u response 200 field name")


class TestCompareSpecsOrdering(unittest.TestCase):
    def test_breaking_changes_sort_first_and_output_is_deterministic(self):
        base = _spec(
            {
                "/z": {"get": {"responses": {}}},
                "/a": {"get": {"responses": {}}},
            }
        )
        cand = _spec({"/n": {"get": {"responses": {}}}})
        report = compare_specs(base, cand)
        self.assertEqual(
            [(c.severity, c.location) for c in report.changes],
            [
                (BREAKING, "GET /a"),
                (BREAKING, "GET /z"),
                (NON_BREAKING, "GET /n"),
            ],
        )
        self.assertEqual(len(report.breaking_changes), 2)
        self.assertEqual(len(report.non_breaking_changes), 1)
        self.assertEqual(report, compare_specs(base, cand))


if __name__ == "__main__":
    unittest.main()
