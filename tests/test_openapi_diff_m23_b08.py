import copy
import unittest

from repo_ready.openapi_diff_m23_b08 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compareOpenApiSpecs,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _kinds(report):
    return [(c.kind, c.subject) for c in report.changes]


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"id": {"type": "string"}, "name": {"type": "string"}},
                                }
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": _body({"type": "object", "properties": {"name": {"type": "string"}}}),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/orders": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


class TestIdentityAndShape(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = compareOpenApiSpecs(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_report_and_change_types(self) -> None:
        report = compareOpenApiSpecs(BASE, _spec({}))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIsInstance(report.changes, tuple)
        self.assertIsInstance(report.changes[0], OpenApiChange)
        self.assertIs(report.has_breaking_changes, True)

    def test_non_mapping_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compareOpenApiSpecs("{}", BASE)
        with self.assertRaises(TypeError):
            compareOpenApiSpecs(BASE, None)
        with self.assertRaises(TypeError):
            compareOpenApiSpecs({"paths": []}, BASE)

    def test_missing_paths_is_treated_as_empty(self) -> None:
        report = compareOpenApiSpecs({"openapi": "3.0.3"}, {"openapi": "3.0.3"})
        self.assertEqual(report.changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking_and_hides_its_operations(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/orders"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [("/orders", None, "path_removed")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [("/users", "post", "operation_removed")],
        )
        self.assertTrue(report.changes[0].breaking)

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        del candidate["paths"]["/users"]["post"]["responses"]["201"]
        candidate["paths"]["/users"]["post"]["responses"]["400"] = {"description": "bad"}
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertIn(("response_status_removed", "201"), _kinds(report))
        self.assertIn(("response_status_added", "400"), _kinds(report))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        props = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]
        del props["name"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("response_property_removed", "name")])
        self.assertTrue(report.has_breaking_changes)


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_required_added", "query:page")])
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_became_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_required_added", "query:limit")])
        self.assertTrue(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "tenant", "in": "path"})
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_required_added", "path:tenant")])

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_added", "query:q")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["get"]["parameters"] = []
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("parameter_removed", "query:limit")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_is_inherited(self) -> None:
        base = _spec({"/a": {"parameters": [{"name": "x", "in": "query"}], "get": {}}})
        candidate = _spec({"/a": {"parameters": [{"name": "x", "in": "query", "required": True}], "get": {}}})
        report = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(report), [("parameter_required_added", "query:x")])

    def test_new_required_request_body_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["required"] = True
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_body_required_added", "(body)")])
        self.assertTrue(report.has_breaking_changes)


class TestRequestFields(unittest.TestCase):
    def test_additive_optional_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["nickname"] = {"type": "string"}
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_added", "nickname")])
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"] = ["email"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_required_added", "email")])
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_became_required_is_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["required"] = ["name"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_required_added", "name")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_field_is_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        del schema["properties"]["name"]
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(_kinds(report), [("request_field_removed", "name")])
        self.assertFalse(report.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def _with_enum(self, old_enum, new_enum, side="request"):
        base = copy.deepcopy(BASE)
        candidate = copy.deepcopy(BASE)
        if side == "request":
            base_schema = base["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            new_schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        else:
            base_schema = base["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
            new_schema = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
        base_schema["properties"]["name"]["enum"] = old_enum
        new_schema["properties"]["name"]["enum"] = new_enum
        return compareOpenApiSpecs(base, candidate)

    def test_narrowed_request_enum_is_breaking(self) -> None:
        report = self._with_enum(["a", "b", "c"], ["a", "b"])
        self.assertEqual(_kinds(report), [("enum_narrowed", "name")])
        self.assertTrue(report.has_breaking_changes)

    def test_enum_introduced_is_breaking(self) -> None:
        report = self._with_enum(None, ["a"])
        self.assertEqual(_kinds(report), [("enum_narrowed", "name")])
        self.assertTrue(report.has_breaking_changes)

    def test_widened_enum_is_non_breaking(self) -> None:
        report = self._with_enum(["a"], ["a", "b"])
        self.assertEqual(report.changes, ())

    def test_enum_dropped_is_non_breaking(self) -> None:
        report = self._with_enum(["a"], None)
        self.assertEqual(report.changes, ())

    def test_narrowed_response_enum_is_breaking(self) -> None:
        report = self._with_enum([1, 2, 3], [1], side="response")
        self.assertEqual(_kinds(report), [("enum_narrowed", "name")])
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_and_array_items_are_diffed(self) -> None:
        base = _spec(
            {
                "/t": {
                    "post": {
                        "requestBody": _body(
                            {
                                "type": "object",
                                "properties": {
                                    "address": {
                                        "type": "object",
                                        "properties": {"zip": {"type": "string"}},
                                    },
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "object", "properties": {"sku": {"type": "string"}}},
                                    },
                                },
                            }
                        ),
                        "responses": {"200": {"description": "ok"}},
                    }
                }
            }
        )
        candidate = copy.deepcopy(base)
        root = candidate["paths"]["/t"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        root["properties"]["address"]["properties"]["zip"]["enum"] = ["12345"]
        root["properties"]["address"]["properties"]["city"] = {"type": "string"}
        root["properties"]["address"]["required"] = ["city"]
        root["properties"]["items"]["items"]["required"] = ["sku"]
        report = compareOpenApiSpecs(base, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("request_field_required_added", "address.city"),
                ("request_field_required_added", "items[].sku"),
                ("enum_narrowed", "address.zip"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_response_property_removal_is_breaking(self) -> None:
        def spec(inner):
            return _spec(
                {
                    "/r": {
                        "get": {
                            "responses": {
                                "200": {
                                    "description": "ok",
                                    "content": {
                                        "application/json": {
                                            "schema": {
                                                "type": "object",
                                                "properties": {"owner": {"type": "object", "properties": inner}},
                                            }
                                        }
                                    },
                                }
                            }
                        }
                    }
                }
            )

        base = spec({"id": {"type": "integer"}, "email": {"type": "string"}})
        candidate = spec({"id": {"type": "integer"}})
        report = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(report), [("response_property_removed", "owner.email")])
        self.assertTrue(report.has_breaking_changes)

    def test_local_ref_is_resolved(self) -> None:
        base = _spec(
            {"/u": {"post": {"requestBody": _body({"$ref": "#/components/schemas/User"}), "responses": {}}}},
            components={"schemas": {"User": {"type": "object", "properties": {"name": {"type": "string"}}}}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["User"]["required"] = ["name"]
        report = compareOpenApiSpecs(base, candidate)
        self.assertEqual(_kinds(report), [("request_field_required_added", "name")])

    def test_recursive_schema_terminates(self) -> None:
        node = {"type": "object", "properties": {"child": {"$ref": "#/components/schemas/Node"}}}
        base = _spec(
            {"/n": {"post": {"requestBody": _body({"$ref": "#/components/schemas/Node"}), "responses": {}}}},
            components={"schemas": {"Node": node}},
        )
        report = compareOpenApiSpecs(base, copy.deepcopy(base))
        self.assertEqual(report.changes, ())


class TestAdditionsAndOrdering(unittest.TestCase):
    def test_added_path_and_operation_are_non_breaking(self) -> None:
        candidate = copy.deepcopy(BASE)
        candidate["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/users"]["put"] = {"responses": {}}
        report = compareOpenApiSpecs(BASE, candidate)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [("/new", None, "path_added"), ("/users", "put", "operation_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_changes_are_sorted_and_deterministic(self) -> None:
        candidate = _spec({})
        first = compareOpenApiSpecs(BASE, candidate)
        second = compareOpenApiSpecs(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], sorted(c.path for c in first.changes))
        self.assertEqual([c.kind for c in first.changes if c.path == "/users"], ["path_removed"])
        self.assertEqual(first.changes, compareOpenApiSpecs(BASE, candidate).changes)

    def test_kind_tables_are_consistent(self) -> None:
        self.assertTrue(BREAKING_KINDS <= set(CHANGE_KINDS))
        self.assertIn("enum_narrowed", BREAKING_KINDS)
        self.assertNotIn("request_field_added", BREAKING_KINDS)
        self.assertTrue(OpenApiChange("/a", None, "path_removed").breaking)
        self.assertFalse(OpenApiChange("/a", None, "path_added").breaking)


if __name__ == "__main__":
    unittest.main()
