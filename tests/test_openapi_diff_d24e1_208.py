import copy
import unittest

from repo_ready.openapi_diff_d24e1_208 import (
    BREAKING_KINDS,
    CHANGE_KINDS,
    ApiChange,
    OpenApiDiffReport,
    diff_openapi,
)

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "required": False, "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                            }
                        },
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "owner": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "phone": {"type": "string"}},
                    },
                },
            },
            "NewPet": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "kind": {"type": "string", "enum": ["cat", "dog", "bird"]},
                    "tags": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}}}},
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.path, c.method, c.location, c.kind) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])

    def test_breaking_kinds_are_known(self):
        self.assertLessEqual(BREAKING_KINDS, set(CHANGE_KINDS))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "POST", "", "endpoint_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_path_reports_each_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "", "endpoint_removed"), ("/pets", "POST", "", "endpoint_removed")],
        )

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "POST", "responses/400", "response_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "responses/200/application/json/items/properties/name", "response_field_removed")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "POST", "requestBody/application/json", "media_type_removed"),
                ("/pets", "POST", "requestBody/application/xml", "media_type_added"),
            ],
        )
        self.assertTrue(report.has_breaking_changes)


class TestRequiredParams(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters/header/X-Tenant", "parameter_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters/query/limit", "parameter_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "sort", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters/query/sort", "parameter_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameter_overridden_by_operation(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{id}"]["delete"]["parameters"] = [
            {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
        ]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{id}", "DELETE", "parameters/path/id/schema", "type_changed")])

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["age"] = {"type": "integer"}
        new_pet["required"] = ["name", "age"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody/application/json/properties/age", "request_field_required")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"] = ["name", "kind"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody/application/json/properties/kind", "request_field_required")],
        )


class TestAdditiveOptional(unittest.TestCase):
    def test_additive_changes_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["born"] = {"type": "string"}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/pets"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/pets", "GET", "responses/200/application/json/items/properties/born", "response_field_added"),
                ("/pets", "POST", "requestBody/application/json/properties/nickname", "request_field_added"),
                ("/pets", "POST", "responses/409", "response_added"),
                ("/pets", "PUT", "", "endpoint_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"].append("fish")
        report = diff_openapi(BASE, candidate)
        self.assertEqual([c.kind for c in report.changes], ["enum_widened"])
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                (
                    "/pets",
                    "GET",
                    "responses/200/application/json/items/properties/owner/properties/phone",
                    "response_field_removed",
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_enum_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody/application/json/properties/kind", "enum_narrowed")],
        )
        self.assertIn('"bird"', report.changes[0].message)
        self.assertTrue(report.has_breaking_changes)

    def test_nested_array_item_changes(self):
        candidate = _candidate()
        item = candidate["components"]["schemas"]["NewPet"]["properties"]["tags"]["items"]
        item["properties"]["color"] = {"type": "string"}
        item["required"] = ["color"]
        item["properties"]["label"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        prefix = "requestBody/application/json/properties/tags/items/properties"
        self.assertEqual(
            _records(report),
            [
                ("/pets", "POST", f"{prefix}/color", "request_field_required"),
                ("/pets", "POST", f"{prefix}/label", "type_changed"),
            ],
        )

    def test_recursive_refs_terminate(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["born"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["response_field_added"])


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        candidate["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        first = diff_openapi(BASE, candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(BASE, {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            _records(first),
            [
                ("/orders", "GET", "", "endpoint_added"),
                ("/pets", "GET", "parameters/query/limit", "parameter_required"),
                ("/pets", "POST", "responses/400", "response_removed"),
                ("/pets/{id}", "DELETE", "", "endpoint_removed"),
            ],
        )

    def test_to_dict(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        data = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(
            data["changes"],
            [
                ApiChange(
                    "/pets/{id}", "DELETE", "", "endpoint_removed", True, "DELETE /pets/{id}: endpoint was removed"
                ).to_dict()
            ],
        )


if __name__ == "__main__":
    unittest.main()
