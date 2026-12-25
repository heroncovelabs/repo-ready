import copy
import unittest

from repo_ready.openapi_diff_d25o1_106 import ApiChange, OpenApiDiffReport, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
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
                "responses": {"201": {"description": "created"}},
            },
        },
        "/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Pet"}}},
                    },
                    "404": {"description": "missing"},
                }
            },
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
                    "status": {"type": "string", "enum": ["available", "pending", "sold"]},
                    "tag": {"type": "string"},
                    "owner": {"type": "object", "properties": {"email": {"type": "string"}}},
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestUnchanged(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.to_dict(), {"changes": [], "has_breaking_changes": False})

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])

    def test_unresolvable_ref_raises(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{id}"]["get"]["responses"]["200"]["content"]["application/json"]["schema"] = {
            "$ref": "#/components/schemas/Missing"
        }
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "", "", "endpoint_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]["delete"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "DELETE", "", "operation_removed", True)])

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]["get"]["responses"]["404"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "GET", "responses/404", "response_removed", True)])

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses/200/application/json/items/properties/name", "property_removed", True),
                ("/pets/{id}", "GET", "responses/200/application/json/properties/name", "property_removed", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_parameter_and_request_body_are_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]["parameters"]
        del candidate["paths"]["/pets"]["post"]["requestBody"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters/query/limit", "parameter_removed", True),
                ("/pets", "POST", "requestBody", "request_body_removed", True),
            ],
        )


class TestRequiredChanges(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameters/header/X-Tenant", "parameter_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_existing_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report), [("/pets", "GET", "parameters/query/limit", "parameter_became_required", True)]
        )

    def test_parameter_becoming_optional_is_not_breaking(self):
        base = _candidate()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base, BASE)
        self.assertEqual(
            _kinds(report), [("/pets", "GET", "parameters/query/limit", "parameter_became_optional", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"] = ["name", "species", "tag"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "POST", "requestBody/application/json/properties/species", "property_added", True),
                ("/pets", "POST", "requestBody/application/json/properties/tag", "property_became_required", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        base = _candidate()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, BASE)
        self.assertEqual(_kinds(report), [("/pets", "POST", "requestBody", "request_body_became_required", True)])


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameters/query/offset", "parameter_added", False),
                ("/pets", "GET", "responses/200/application/json/items/properties/age", "property_added", False),
                ("/pets", "POST", "requestBody/application/json/properties/nickname", "property_added", False),
                ("/pets/{id}", "GET", "responses/200/application/json/properties/age", "property_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_added_required_response_property_is_not_breaking(self):
        candidate = _candidate()
        pet = candidate["components"]["schemas"]["Pet"]
        pet["properties"]["age"] = {"type": "integer"}
        pet["required"].append("age")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(len(report.changes), 2)
        self.assertFalse(report.has_breaking_changes)

    def test_added_endpoints_methods_and_responses_are_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets/{id}"]["patch"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/pets/{id}"]["delete"]["responses"]["404"] = {"description": "missing"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/owners", "", "", "endpoint_added", False),
                ("/pets/{id}", "DELETE", "responses/404", "response_added", False),
                ("/pets/{id}", "PATCH", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestSchemaDiffs(unittest.TestCase):
    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        narrowed = _candidate()
        narrowed["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"] = ["available", "pending"]
        report = diff_openapi(BASE, narrowed)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody/application/json/properties/status", "enum_narrowed", True)],
        )
        self.assertIn('"sold"', report.changes[0].message)

        widened = _candidate()
        widened["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"].append("adopted")
        report = diff_openapi(BASE, widened)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "requestBody/application/json/properties/status", "enum_widened", False)],
        )

    def test_nested_schema_changes_are_located(self):
        candidate = _candidate()
        owner = candidate["components"]["schemas"]["Pet"]["properties"]["owner"]
        del owner["properties"]["phone"]
        owner["properties"]["email"]["type"] = "integer"
        candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]["required"] = ["email"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "responses/200/application/json/items/properties/owner/properties/email", "type_changed", True),
                ("/pets", "GET", "responses/200/application/json/items/properties/owner/properties/phone", "property_removed", True),
                ("/pets", "POST", "requestBody/application/json/properties/owner/properties/email", "property_became_required", True),
                ("/pets/{id}", "GET", "responses/200/application/json/properties/owner/properties/email", "type_changed", True),
                ("/pets/{id}", "GET", "responses/200/application/json/properties/owner/properties/phone", "property_removed", True),
            ],
        )

    def test_removed_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets/{id}"]["get"]["responses"]["200"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets/{id}", "GET", "responses/200/application/json", "media_type_removed", True),
                ("/pets/{id}", "GET", "responses/200/application/xml", "media_type_added", False),
            ],
        )

    def test_recursive_schemas_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"] = {"type": "string"}
        report = diff_openapi(base, candidate)
        self.assertEqual(
            [c.location for c in report.changes],
            [
                "responses/200/application/json/items/properties/tag",
                "responses/200/application/json/properties/tag",
            ],
        )


class TestDeterminism(unittest.TestCase):
    def test_changes_are_sorted_regardless_of_input_order(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]["delete"]
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        candidate["components"]["schemas"]["Pet"]["properties"]["zeta"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["alpha"] = {"type": "string"}
        reordered = copy.deepcopy(candidate)
        reordered["paths"] = dict(reversed(list(candidate["paths"].items())))
        pet = reordered["components"]["schemas"]["Pet"]
        pet["properties"] = dict(reversed(list(pet["properties"].items())))

        report = diff_openapi(BASE, candidate)
        self.assertEqual(report, diff_openapi(BASE, reordered))
        keys = [(c.path, c.method, c.location, c.kind, c.message) for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, (
            ApiChange("/pets/{id}", "DELETE", "", "operation_removed", True, "DELETE /pets/{id} was removed"),
        ))
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)


if __name__ == "__main__":
    unittest.main()
