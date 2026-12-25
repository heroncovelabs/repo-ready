import unittest

from repo_ready.openapi_diff_d25o1_194 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)


def doc(paths):
    return {"openapi": "3.0.3", "paths": paths}


def body_schema(schema, required=False):
    return {
        "requestBody": {
            "required": required,
            "content": {"application/json": {"schema": schema}},
        },
        "responses": {},
    }


def response_schema(schema):
    return {
        "responses": {
            "200": {"content": {"application/json": {"schema": schema}}}
        }
    }


def kinds(report):
    return [(c.location, c.kind, c.severity) for c in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = doc({"/a": {"get": {"responses": {"200": {}}}}})
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = doc({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("/b", "path-removed", BREAKING)])
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {}}, "/b": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("/b", "path-added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = doc({"/a": {"get": {}, "delete": {}}})
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("DELETE /a", "operation-removed", BREAKING)]
        )

    def test_added_operation_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {}, "post": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /a", "operation-added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {}, "404": {}}}}})
        cand = doc({"/a": {"get": {"responses": {"200": {}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /a", "response-removed", BREAKING)])

    def test_added_response_status_is_non_breaking(self):
        base = doc({"/a": {"get": {"responses": {"200": {}}}}})
        cand = doc({"/a": {"get": {"responses": {"200": {}, "201": {}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /a", "response-added", NON_BREAKING)])


class TestParameters(unittest.TestCase):
    def _op(self, params):
        return doc({"/items": {"get": {"parameters": params, "responses": {}}}})

    def test_new_required_query_param_is_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "page", "in": "query", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("GET /items", "parameter-required-added", BREAKING)],
        )

    def test_new_optional_query_param_is_non_breaking(self):
        base = self._op([])
        cand = self._op([{"name": "page", "in": "query"}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("GET /items", "parameter-optional-added", NON_BREAKING)],
        )

    def test_param_becoming_required_is_breaking(self):
        base = self._op([{"name": "q", "in": "query"}])
        cand = self._op([{"name": "q", "in": "query", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("GET /items", "parameter-became-required", BREAKING)],
        )

    def test_param_becoming_optional_is_non_breaking(self):
        base = self._op([{"name": "q", "in": "query", "required": True}])
        cand = self._op([{"name": "q", "in": "query"}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("GET /items", "parameter-became-optional", NON_BREAKING)],
        )

    def test_removed_param_is_non_breaking(self):
        base = self._op([{"name": "q", "in": "query"}])
        cand = self._op([])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("GET /items", "parameter-removed", NON_BREAKING)],
        )

    def test_same_name_different_location_is_a_different_parameter(self):
        base = self._op([{"name": "id", "in": "query"}])
        cand = self._op([{"name": "id", "in": "header", "required": True}])
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [
                ("GET /items", "parameter-removed", NON_BREAKING),
                ("GET /items", "parameter-required-added", BREAKING),
            ],
        )

    def test_parameter_without_name_is_rejected(self):
        base = self._op([])
        cand = self._op([{"in": "query"}])
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)

    def test_parameters_must_be_a_list(self):
        base = self._op([])
        cand = self._op({"name": "q", "in": "query"})
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)


class TestRequestBody(unittest.TestCase):
    def test_request_body_added_required_is_breaking(self):
        base = doc({"/a": {"post": {"responses": {}}}})
        cand = doc({"/a": {"post": body_schema({"type": "object"}, required=True)}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /a", "request-body-added", BREAKING)]
        )

    def test_request_body_becoming_required_is_breaking(self):
        base = doc({"/a": {"post": body_schema({"type": "object"})}})
        cand = doc({"/a": {"post": body_schema({"type": "object"}, required=True)}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /a", "request-body-became-required", BREAKING)]
        )

    def test_request_body_removed_is_non_breaking(self):
        base = doc({"/a": {"post": body_schema({"type": "object"})}})
        cand = doc({"/a": {"post": {"responses": {}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /a", "request-body-removed", NON_BREAKING)]
        )


class TestRequestSchemaFields(unittest.TestCase):
    def _post(self, schema):
        return doc({"/users": {"post": body_schema(schema)}})

    def test_new_required_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string"},
                },
                "required": ["email"],
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("POST /users", "request-field-required-added", BREAKING)],
        )

    def test_additive_optional_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "nickname": {"type": "string"},
                },
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /users", "field-added", NON_BREAKING)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_becoming_required_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post(
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("POST /users", "request-field-became-required", BREAKING)],
        )

    def test_request_field_removed_is_non_breaking(self):
        base = self._post(
            {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            }
        )
        cand = self._post({"type": "object", "properties": {"a": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /users", "request-field-removed", NON_BREAKING)]
        )

    def test_request_enum_narrowed_is_breaking(self):
        base = self._post(
            {
                "type": "object",
                "properties": {
                    "color": {"type": "string", "enum": ["red", "green", "blue"]}
                },
            }
        )
        cand = self._post(
            {
                "type": "object",
                "properties": {"color": {"type": "string", "enum": ["red", "green"]}},
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("POST /users", "enum-narrowed", BREAKING)]
        )
        self.assertIn("'blue'", report.changes[0].message)

    def test_request_enum_widened_is_non_breaking(self):
        base = self._post(
            {"type": "object", "properties": {"c": {"type": "string", "enum": ["a"]}}}
        )
        cand = self._post(
            {
                "type": "object",
                "properties": {"c": {"type": "string", "enum": ["a", "b"]}},
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("POST /users", "enum-widened", NON_BREAKING)])


class TestResponseSchema(unittest.TestCase):
    def _get(self, schema):
        return doc({"/users": {"get": response_schema(schema)}})

    def test_removed_response_property_is_breaking(self):
        base = self._get(
            {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
            }
        )
        cand = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("GET /users", "response-field-removed", BREAKING)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        cand = self._get(
            {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "createdAt": {"type": "string"},
                },
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /users", "field-added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_response_enum_narrowed_is_breaking(self):
        base = self._get(
            {"type": "object", "properties": {"s": {"enum": ["on", "off", "auto"]}}}
        )
        cand = self._get({"type": "object", "properties": {"s": {"enum": ["on", "off"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /users", "enum-narrowed", BREAKING)])

    def test_new_required_response_field_is_non_breaking(self):
        base = self._get({"type": "object", "properties": {}})
        cand = self._get(
            {
                "type": "object",
                "properties": {"id": {"type": "integer"}},
                "required": ["id"],
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /users", "field-added", NON_BREAKING)])

    def test_media_type_without_schema_is_ignored(self):
        base = doc(
            {
                "/a": {
                    "get": {
                        "responses": {
                            "200": {"content": {"text/plain": {}}}
                        }
                    }
                }
            }
        )
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_removed_property_is_breaking(self):
        base = doc(
            {
                "/o": {
                    "get": response_schema(
                        {
                            "type": "object",
                            "properties": {
                                "address": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string"},
                                        "zip": {"type": "string"},
                                    },
                                }
                            },
                        }
                    )
                }
            }
        )
        cand = doc(
            {
                "/o": {
                    "get": response_schema(
                        {
                            "type": "object",
                            "properties": {
                                "address": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                }
                            },
                        }
                    )
                }
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report), [("GET /o", "response-field-removed", BREAKING)]
        )
        self.assertIn("address field zip was removed", report.changes[0].message)

    def test_nested_required_field_added_in_request_is_breaking(self):
        base = doc(
            {
                "/o": {
                    "post": body_schema(
                        {
                            "type": "object",
                            "properties": {
                                "owner": {
                                    "type": "object",
                                    "properties": {"name": {"type": "string"}},
                                }
                            },
                        }
                    )
                }
            }
        )
        cand = doc(
            {
                "/o": {
                    "post": body_schema(
                        {
                            "type": "object",
                            "properties": {
                                "owner": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string"},
                                        "id": {"type": "string"},
                                    },
                                    "required": ["id"],
                                }
                            },
                        }
                    )
                }
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [("POST /o", "request-field-required-added", BREAKING)],
        )
        self.assertIn("owner new required field id was added", report.changes[0].message)

    def test_array_items_enum_narrowed_is_breaking(self):
        base = doc(
            {
                "/t": {
                    "get": response_schema(
                        {
                            "type": "object",
                            "properties": {
                                "tags": {
                                    "type": "array",
                                    "items": {"enum": ["a", "b"]},
                                }
                            },
                        }
                    )
                }
            }
        )
        cand = doc(
            {
                "/t": {
                    "get": response_schema(
                        {
                            "type": "object",
                            "properties": {
                                "tags": {
                                    "type": "array",
                                    "items": {"enum": ["a"]},
                                }
                            },
                        }
                    )
                }
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [("GET /t", "enum-narrowed", BREAKING)])
        self.assertIn("tags[]", report.changes[0].message)


class TestDeterminismAndValidation(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_input_order(self):
        base = doc({"/z": {"get": {}}, "/a": {"get": {}}})
        cand = doc({"/m": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [c.location for c in report.changes], ["/a", "/m", "/z"]
        )
        self.assertEqual(report, compare_openapi(base, cand))
        self.assertIsInstance(report.changes[0], ChangeRecord)

    def test_breaking_changes_filter(self):
        base = doc({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = doc({"/a": {"get": {}}, "/c": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.breaking_changes), 1)
        self.assertEqual(report.breaking_changes[0].location, "/b")

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc({}))
        with self.assertRaises(TypeError):
            compare_openapi(doc({}), "x")

    def test_document_without_paths_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "3.0.3"}, doc({}))

    def test_paths_must_be_mapping(self):
        with self.assertRaises(ValueError):
            compare_openapi(doc([]), doc({}))

    def test_empty_paths_produce_no_changes(self):
        report = compare_openapi(doc({}), doc({}))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
