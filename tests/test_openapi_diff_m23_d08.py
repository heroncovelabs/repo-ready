import copy
import unittest

from repo_ready.openapi_diff_m23_d08 import ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": {
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}
                            }
                        }
                    }
                },
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}},
                },
                "responses": {"201": {"description": "created"}, "400": {"description": "bad request"}},
            },
        },
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"responses": {"200": {"description": "ok"}}},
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
                    "species": {"type": "string", "enum": ["cat", "dog", "bird"]},
                    "owner": {
                        "type": "object",
                        "properties": {"email": {"type": "string"}, "address": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets/{petId}", "", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets/{petId}", "DELETE", "", "operation_removed", True)])

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets", "POST", "responses/400", "response_removed", True)])

    def test_removed_response_property(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/pets", "GET", "responses/200/application/json/items/properties/name",
                    "response_property_removed", True,
                )
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets", "GET", "parameters/query/limit", "parameter_removed", True)])


class TestRequiredParams(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report), [("/pets", "GET", "parameters/header/X-Tenant", "parameter_added_required", True)]
        )

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report), [("/pets", "GET", "parameters/query/limit", "parameter_became_required", True)]
        )

    def test_parameter_becoming_optional_is_not_breaking(self):
        base = _candidate()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base, BASE)
        self.assertEqual(
            _summary(report), [("/pets", "GET", "parameters/query/limit", "parameter_became_optional", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_level_parameters_are_inherited(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{petId}"]["get"]["parameters"] = [
            {"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}
        ]
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["age"] = {"type": "integer"}
        new_pet["required"] = ["name", "age", "species"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "POST", "requestBody/application/json/properties/age", "request_property_added_required", True),
                (
                    "/pets", "POST", "requestBody/application/json/properties/species",
                    "request_property_became_required", True,
                ),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        base = _candidate()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, BASE)
        self.assertEqual(_summary(report), [("/pets", "POST", "requestBody", "request_body_became_required", True)])


class TestAdditiveChanges(unittest.TestCase):
    def test_optional_request_field_and_parameter_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "GET", "parameters/query/offset", "parameter_added_optional", False),
                ("/pets", "POST", "requestBody/application/json/properties/nickname", "request_property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_endpoint_operation_response_and_response_field(self):
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets/{petId}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["Pet"]["properties"]["born"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/owners", "", "", "endpoint_added", False),
                (
                    "/pets", "GET", "responses/200/application/json/items/properties/born",
                    "response_property_added", False,
                ),
                ("/pets", "POST", "responses/409", "response_added", False),
                ("/pets/{petId}", "PATCH", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestEnumsAndTypes(unittest.TestCase):
    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["species"]["enum"] = ["cat", "dog", "fish"]
        report = diff_openapi(BASE, candidate)
        location = "requestBody/application/json/properties/species"
        self.assertEqual(
            _summary(report),
            [("/pets", "POST", location, "enum_narrowed", True), ("/pets", "POST", location, "enum_widened", False)],
        )
        self.assertIn("'bird'", report.changes[0].message)

    def test_changed_type_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"]["type"] = "string"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report), [("/pets", "GET", "parameters/query/limit/schema", "type_changed", True)]
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_diffs(self):
        candidate = _candidate()
        schemas = candidate["components"]["schemas"]
        del schemas["Pet"]["properties"]["owner"]["properties"]["phone"]
        owner = schemas["NewPet"]["properties"]["owner"]
        owner["properties"]["zip"] = {"type": "string"}
        owner["required"] = ["zip"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                (
                    "/pets", "GET", "responses/200/application/json/items/properties/owner/properties/phone",
                    "response_property_removed", True,
                ),
                (
                    "/pets", "POST", "requestBody/application/json/properties/owner/properties/zip",
                    "request_property_added_required", True,
                ),
            ],
        )

    def test_recursive_refs_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            ["responses/200/application/json/items/properties/tag"],
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_and_independent_of_key_order(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        candidate["paths"]["/aardvarks"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(reordered["paths"].items())))
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(BASE, reordered)
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(first.breaking_changes), 2)
        self.assertTrue(first.has_breaking_changes)

    def test_to_dict(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            payload["changes"],
            [
                ApiChange(
                    "/pets", "GET", "", "operation_removed", True, "GET /pets was removed"
                ).to_dict()
            ],
        )


if __name__ == "__main__":
    unittest.main()
