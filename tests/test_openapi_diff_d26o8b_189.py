import copy
import unittest

from repo_ready.openapi_diff_d26o8b_189 import (
    BREAKING,
    NON_BREAKING,
    Change,
    DiffReport,
    compare_openapi,
)


def doc(paths: dict) -> dict:
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def get_op(**extra) -> dict:
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return {"get": op}


def body_op(schema: dict) -> dict:
    return {
        "post": {
            "requestBody": {"content": {"application/json": {"schema": schema}}},
            "responses": {"200": {"description": "ok"}},
        }
    }


def kinds(report: DiffReport) -> list[tuple[str, str, str]]:
    return [(c.severity, c.kind, c.location) for c in report.changes]


class TestPathsAndMethods(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        base = doc({"/pets": get_op()})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = doc({"/pets": get_op(), "/owners": get_op()})
        cand = doc({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "path-removed", "/owners")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self) -> None:
        base = doc({"/pets": get_op()})
        cand = doc({"/pets": get_op(), "/owners": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "path-added", "/owners")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        base = doc({"/pets": {**get_op(), "delete": {"responses": {}}}})
        cand = doc({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "operation-removed", "DELETE /pets")],
        )

    def test_added_method_is_non_breaking(self) -> None:
        base = doc({"/pets": get_op()})
        cand = doc({"/pets": {**get_op(), "post": {"responses": {}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "operation-added", "POST /pets")],
        )

    def test_missing_paths_key_is_empty(self) -> None:
        report = compare_openapi({"openapi": "3.0.0"}, doc({"/a": get_op()}))
        self.assertEqual(kinds(report), [(NON_BREAKING, "path-added", "/a")])

    def test_changes_are_sorted_breaking_first(self) -> None:
        base = doc({"/b": get_op(), "/a": get_op()})
        cand = doc({"/c": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [
                (BREAKING, "path-removed", "/a"),
                (BREAKING, "path-removed", "/b"),
                (NON_BREAKING, "path-added", "/c"),
            ],
        )
        self.assertEqual(report.breaking, report.changes[:2])
        self.assertEqual(report.non_breaking, report.changes[2:])


class TestParameters(unittest.TestCase):
    def test_newly_required_parameter_is_breaking(self) -> None:
        base = doc({"/pets": get_op()})
        params = [{"name": "limit", "in": "query", "required": True}]
        cand = doc({"/pets": get_op(parameters=params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "parameter-added-required", "GET /pets param query:limit")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_newly_optional_parameter_is_non_breaking(self) -> None:
        base = doc({"/pets": get_op()})
        params = [{"name": "limit", "in": "query", "required": False}]
        cand = doc({"/pets": get_op(parameters=params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "parameter-added-optional", "GET /pets param query:limit")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_breaking(self) -> None:
        params = [{"name": "limit", "in": "query"}]
        base = doc({"/pets": get_op(parameters=params)})
        cand = doc({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "parameter-removed", "GET /pets param query:limit")],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base_params = [{"name": "id", "in": "path", "required": False}]
        cand_params = [{"name": "id", "in": "path", "required": True}]
        base = doc({"/pets": get_op(parameters=base_params)})
        cand = doc({"/pets": get_op(parameters=cand_params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "parameter-became-required", "GET /pets param path:id")],
        )

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        base_params = [{"name": "id", "in": "path", "required": True}]
        cand_params = [{"name": "id", "in": "path", "required": False}]
        base = doc({"/pets": get_op(parameters=base_params)})
        cand = doc({"/pets": get_op(parameters=cand_params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "parameter-became-optional", "GET /pets param path:id")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_same_name_in_different_location_is_a_different_parameter(self) -> None:
        base_params = [{"name": "id", "in": "query"}]
        cand_params = [{"name": "id", "in": "header"}]
        base = doc({"/pets": get_op(parameters=base_params)})
        cand = doc({"/pets": get_op(parameters=cand_params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [
                (BREAKING, "parameter-removed", "GET /pets param query:id"),
                (NON_BREAKING, "parameter-added-optional", "GET /pets param header:id"),
            ],
        )

    def test_parameter_enum_narrowed_is_breaking(self) -> None:
        base_params = [
            {"name": "sort", "in": "query", "schema": {"enum": ["asc", "desc"]}}
        ]
        cand_params = [{"name": "sort", "in": "query", "schema": {"enum": ["asc"]}}]
        base = doc({"/pets": get_op(parameters=base_params)})
        cand = doc({"/pets": get_op(parameters=cand_params)})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "enum-narrowed", "GET /pets param query:sort")],
        )
        self.assertIn("'desc'", report.changes[0].detail)


class TestRequestBody(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self) -> None:
        base = doc({"/pets": body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        cand = doc(
            {
                "/pets": body_op(
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "tag": {"type": "string"},
                        },
                        "required": ["tag"],
                    }
                )
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "field-added-required", "POST /pets request.tag")],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        schema_base = {"type": "object", "properties": {"name": {"type": "string"}}}
        schema_cand = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
        report = compare_openapi(
            doc({"/pets": body_op(schema_base)}),
            doc({"/pets": body_op(schema_cand)}),
        )
        self.assertEqual(
            kinds(report),
            [(BREAKING, "field-became-required", "POST /pets request.name")],
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = doc({"/pets": body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        cand = doc(
            {
                "/pets": body_op(
                    {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "color": {"type": "string"},
                        },
                    }
                )
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "field-added-optional", "POST /pets request.color")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        base = doc(
            {
                "/pets": body_op(
                    {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "old": {"type": "string"}},
                    }
                )
            }
        )
        cand = doc({"/pets": body_op({"type": "object", "properties": {"name": {"type": "string"}}})})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "field-removed", "POST /pets request.old")],
        )

    def test_removed_request_body_is_breaking(self) -> None:
        base = doc({"/pets": body_op({"type": "object", "properties": {}})})
        cand = doc({"/pets": {"post": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "request-body-removed", "POST /pets")],
        )

    def test_added_request_body_is_non_breaking(self) -> None:
        base = doc({"/pets": {"post": {"responses": {"200": {"description": "ok"}}}}})
        cand = doc({"/pets": body_op({"type": "object", "properties": {}})})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "request-body-added", "POST /pets")],
        )


class TestResponses(unittest.TestCase):
    def test_removed_status_code_is_breaking(self) -> None:
        base = doc(
            {
                "/pets": {
                    "get": {
                        "responses": {
                            "200": {"description": "ok"},
                            "404": {"description": "missing"},
                        }
                    }
                }
            }
        )
        cand = doc({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "status-removed", "GET /pets response 404")],
        )

    def test_added_status_code_is_non_breaking(self) -> None:
        base = doc({"/pets": get_op()})
        cand = doc(
            {
                "/pets": {
                    "get": {
                        "responses": {
                            "200": {"description": "ok"},
                            "500": {"description": "boom"},
                        }
                    }
                }
            }
        )
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "status-added", "GET /pets response 500")],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        def resp(props: dict) -> dict:
            schema = {"type": "object", "properties": props}
            return doc(
                {
                    "/pets": {
                        "get": {
                            "responses": {
                                "200": {
                                    "description": "ok",
                                    "content": {"application/json": {"schema": schema}},
                                }
                            }
                        }
                    }
                }
            )

        base = resp({"id": {"type": "integer"}, "name": {"type": "string"}})
        cand = resp({"id": {"type": "integer"}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "property-removed", "GET /pets response 200.name")],
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        def resp(props: dict) -> dict:
            schema = {"type": "object", "properties": props}
            return doc(
                {
                    "/pets": {
                        "get": {
                            "responses": {
                                "200": {
                                    "description": "ok",
                                    "content": {"application/json": {"schema": schema}},
                                }
                            }
                        }
                    }
                }
            )

        base = resp({"id": {"type": "integer"}})
        cand = resp({"id": {"type": "integer"}, "color": {"type": "string"}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "field-added-optional", "GET /pets response 200.color")],
        )


class TestNestedAndEnums(unittest.TestCase):
    def test_nested_object_field_diff_uses_dotted_path(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                }
            },
        }
        cand_schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"zip": {"type": "string"}},
                    "required": ["zip"],
                }
            },
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [
                (BREAKING, "field-became-required", "POST /pets request.address.zip"),
                (NON_BREAKING, "field-removed", "POST /pets request.address.city"),
            ],
        )

    def test_nested_array_item_diff_is_reported(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}},
                    },
                }
            },
        }
        cand_schema = {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"label": {"type": "string"}, "rank": {"type": "integer"}},
                    },
                }
            },
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "field-added-optional", "POST /pets request.tags[].rank")],
        )

    def test_field_enum_narrowed_is_breaking(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "green", "blue"]}},
        }
        cand_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "green"]}},
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [(BREAKING, "enum-narrowed", "POST /pets request.color")],
        )
        self.assertEqual(report.changes[0].detail, "field enum values removed: 'blue'")

    def test_field_enum_widened_is_non_breaking(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red"]}},
        }
        cand_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "enum-widened", "POST /pets request.color")],
        )

    def test_enum_constraint_removed_is_non_breaking(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red"]}},
        }
        cand_schema = {
            "type": "object",
            "properties": {"color": {"type": "string"}},
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "enum-widened", "POST /pets request.color")],
        )

    def test_enum_constraint_added_is_breaking(self) -> None:
        base_schema = {
            "type": "object",
            "properties": {"color": {"type": "string"}},
        }
        cand_schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red"]}},
        }
        report = compare_openapi(
            doc({"/pets": body_op(base_schema)}),
            doc({"/pets": body_op(cand_schema)}),
        )
        self.assertEqual(
            kinds(report),
            [(BREAKING, "enum-narrowed", "POST /pets request.color")],
        )


class TestValidationAndDeterminism(unittest.TestCase):
    def test_non_dict_documents_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], doc({}))
        with self.assertRaises(TypeError):
            compare_openapi(doc({}), None)

    def test_paths_must_be_mapping(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, doc({}))

    def test_path_item_must_be_mapping(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi(doc({"/a": "nope"}), doc({"/a": get_op()}))

    def test_parameter_needs_name_and_location(self) -> None:
        bad = doc({"/a": get_op(parameters=[{"in": "query"}])})
        with self.assertRaises(ValueError):
            compare_openapi(bad, doc({"/a": get_op()}))

    def test_enum_must_be_list(self) -> None:
        base_schema = {"type": "object", "properties": {"c": {"enum": "red"}}}
        with self.assertRaises(ValueError):
            compare_openapi(
                doc({"/pets": body_op(base_schema)}),
                doc({"/pets": body_op({"type": "object", "properties": {"c": {}}})}),
            )

    def test_report_splits_breaking_and_non_breaking_views(self) -> None:
        base = doc({"/a": get_op(), "/b": get_op()})
        cand = doc({"/a": get_op(), "/c": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [c.location for c in report.breaking], ["/b"]
        )
        self.assertEqual(
            [c.location for c in report.non_breaking], ["/c"]
        )
        self.assertTrue(report.has_breaking_changes)
        empty = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(empty.breaking, ())
        self.assertEqual(empty.non_breaking, ())
        self.assertFalse(empty.has_breaking_changes)

    def test_change_record_fields(self) -> None:
        change = Change(BREAKING, "path-removed", "/a", "path no longer exists")
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "path-removed")
        self.assertEqual(change.location, "/a")
        self.assertEqual(change.detail, "path no longer exists")

    def test_report_is_deterministic_and_inputs_are_unchanged(self) -> None:
        base = doc({"/b": get_op(), "/a": get_op()})
        cand = doc({"/c": get_op()})
        base_copy = copy.deepcopy(base)
        cand_copy = copy.deepcopy(cand)
        first = compare_openapi(base, cand)
        second = compare_openapi(base, cand)
        self.assertEqual(first, second)
        self.assertEqual(base, base_copy)
        self.assertEqual(cand, cand_copy)


if __name__ == "__main__":
    unittest.main()
