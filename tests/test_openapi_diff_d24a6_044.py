import copy
import unittest

from repo_ready.openapi_diff_d24a6_044 import ApiChange, OpenApiDiffReport, diff_openapi

_BODY = "requestBody/content/application/json/schema"
_OK = "responses/200/content/application/json/schema"


def _base():
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "parameters": [{"name": "X-Trace", "in": "header", "schema": {"type": "string"}}],
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                        {"name": "status", "in": "query", "schema": {"type": "string", "enum": ["a", "b"]}},
                    ],
                    "responses": {
                        "200": {
                            "description": "ok",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}},
                        },
                        "404": {"description": "missing"},
                    },
                },
                "post": {
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["name"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                                        "owner": {
                                            "type": "object",
                                            "properties": {"email": {"type": "string"}},
                                        },
                                    },
                                }
                            }
                        },
                    },
                    "responses": {"201": {"description": "created"}},
                },
            },
            "/pets/{id}": {
                "delete": {
                    "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"204": {"description": "gone"}},
                }
            },
        },
        "components": {
            "schemas": {
                "Pet": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "tags": {"type": "array", "items": {"$ref": "#/components/schemas/Tag"}},
                    },
                },
                "Tag": {"type": "object", "properties": {"label": {"type": "string"}, "color": {"type": "string"}}},
            }
        },
    }


def _post_body(spec):
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self):
        report = diff_openapi(_base(), _base())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_operation(self):
        candidate = _base()
        del candidate["paths"]["/pets"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "get", "", "endpoint_removed", True),
                ("/pets", "post", "", "endpoint_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _base()
        del candidate["paths"]["/pets/{id}"]["delete"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets/{id}", "delete", "", "endpoint_removed", True)],
        )

    def test_removed_response_status(self):
        candidate = _base()
        del candidate["paths"]["/pets"]["get"]["responses"]["404"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "get", "responses/404", "response_removed", True)],
        )

    def test_removed_response_property_via_ref(self):
        candidate = _base()
        del candidate["components"]["schemas"]["Pet"]["properties"]["id"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "get", f"{_OK}/properties/id", "property_removed", True)],
        )

    def test_removed_request_property_is_not_breaking(self):
        candidate = _base()
        del _post_body(candidate)["properties"]["kind"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_summary(report), [("/pets", "post", f"{_BODY}/properties/kind", "property_removed", False)])
        self.assertFalse(report.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "owner", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_summary(report), [("/pets", "get", "parameters/query/owner", "parameter_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "schema": {"type": "string"}}
        )
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_summary(report), [("/pets", "get", "parameters/query/sort", "parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_became_required_at_path_level(self):
        candidate = _base()
        candidate["paths"]["/pets"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [
                ("/pets", "get", "parameters/header/X-Trace", "parameter_became_required", True),
                ("/pets", "post", "parameters/header/X-Trace", "parameter_became_required", True),
            ],
        )

    def test_parameter_became_optional(self):
        base = _base()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(base, _base())),
            [("/pets", "get", "parameters/query/limit", "parameter_became_optional", False)],
        )

    def test_parameter_enum_narrowed(self):
        candidate = _base()
        candidate["paths"]["/pets"]["get"]["parameters"][1]["schema"]["enum"] = ["a"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "get", "parameters/query/status/schema", "enum_narrowed", True)],
        )


class TestRequestSchemaFields(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = _base()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _summary(report), [("/pets", "post", f"{_BODY}/properties/nickname", "property_added", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        candidate = _base()
        body = _post_body(candidate)
        body["properties"]["age"] = {"type": "integer"}
        body["required"].append("age")
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_summary(report), [("/pets", "post", f"{_BODY}/properties/age", "property_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_existing_field_became_required(self):
        candidate = _base()
        _post_body(candidate)["required"].append("kind")
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "post", f"{_BODY}/properties/kind", "property_became_required", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        narrowed = _base()
        _post_body(narrowed)["properties"]["kind"]["enum"] = ["cat", "dog"]
        widened = _base()
        _post_body(widened)["properties"]["kind"]["enum"] = ["cat", "dog", "bird", "fish"]
        location = f"{_BODY}/properties/kind"
        self.assertEqual(
            _summary(diff_openapi(_base(), narrowed)), [("/pets", "post", location, "enum_narrowed", True)]
        )
        self.assertEqual(
            _summary(diff_openapi(_base(), widened)), [("/pets", "post", location, "enum_widened", False)]
        )

    def test_type_change_is_breaking(self):
        candidate = _base()
        _post_body(candidate)["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "post", f"{_BODY}/properties/name", "type_changed", True)],
        )

    def test_request_body_became_required(self):
        base = _base()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        self.assertEqual(
            _summary(diff_openapi(base, _base())),
            [("/pets", "post", "requestBody", "request_body_became_required", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_field_became_required(self):
        candidate = _base()
        owner = _post_body(candidate)["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "post", f"{_BODY}/properties/owner/properties/phone", "property_added", True)],
        )

    def test_nested_optional_request_field(self):
        candidate = _base()
        _post_body(candidate)["properties"]["owner"]["properties"]["phone"] = {"type": "string"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _summary(report),
            [("/pets", "post", f"{_BODY}/properties/owner/properties/phone", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_nested_response_property_removed_through_array_items(self):
        candidate = _base()
        del candidate["components"]["schemas"]["Tag"]["properties"]["color"]
        self.assertEqual(
            _summary(diff_openapi(_base(), candidate)),
            [("/pets", "get", f"{_OK}/properties/tags/items/properties/color", "property_removed", True)],
        )

    def test_response_additions_are_not_breaking(self):
        candidate = _base()
        candidate["components"]["schemas"]["Tag"]["properties"]["icon"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["responses"]["500"] = {"description": "error"}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "get", f"{_OK}/properties/tags/items/properties/icon", "property_added", False),
                ("/pets", "get", "responses/500", "response_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_recursive_refs_terminate(self):
        base = _base()
        base["components"]["schemas"]["Tag"]["properties"]["parent"] = {"$ref": "#/components/schemas/Tag"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Tag"]["properties"]["icon"] = {"type": "string"}
        kinds = [change.kind for change in diff_openapi(base, candidate).changes]
        self.assertEqual(kinds, ["property_added"])


class TestAdditiveEndpoints(unittest.TestCase):
    def test_new_path_and_method_are_not_breaking(self):
        candidate = _base()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/owners", "get", "", "endpoint_added", False),
                ("/pets/{id}", "get", "", "endpoint_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestReportShape(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _base()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["get"]["responses"]["404"]
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        first = diff_openapi(_base(), self._mixed_candidate())
        second = diff_openapi(_base(), self._mixed_candidate())
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind, c.message) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(first.changes), 4)

    def test_gate_verdict_and_dict_form(self):
        report = diff_openapi(_base(), self._mixed_candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertIs(report.has_breaking_changes, True)
        self.assertEqual(len(report.breaking_changes), 2)
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0], report.changes[0].to_dict())
        self.assertIsInstance(report.changes[0], ApiChange)

    def test_inputs_are_not_mutated(self):
        base, candidate = _base(), self._mixed_candidate()
        snapshot = copy.deepcopy((base, candidate))
        diff_openapi(base, candidate)
        self.assertEqual((base, candidate), snapshot)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], _base())
        with self.assertRaises(TypeError):
            diff_openapi(_base(), "openapi: 3.0.0")


if __name__ == "__main__":
    unittest.main()
