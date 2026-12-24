import copy
import unittest

from repo_ready.openapi_diff_d24a6_156 import ChangeRecord, OpenApiDiffReport, diff_openapi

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
                "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
            },
        },
        "/pets/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id"],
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


def _summary(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets/{id}", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking_and_added_is_not(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "", "operation_removed", True),
                ("/pets/{id}", "GET", "", "operation_added", False),
            ],
        )

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        responses = candidate["paths"]["/pets"]["post"]["responses"]
        del responses["400"]
        responses["409"] = {"description": "conflict"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "response:400", "response_removed", True),
                ("/pets", "POST", "response:409", "response_added", False),
            ],
        )

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "/pets", "GET", "response:200:application/json#/items/properties/name",
                    "property_removed", True,
                ),
            ],
        )

    def test_removed_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "request:application/json", "media_type_removed", True),
                ("/pets", "POST", "request:application/xml", "media_type_added", False),
            ],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets", "GET", "parameter:header:X-Tenant", "parameter_added", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("/pets", "GET", "parameter:query:offset", "parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "parameter:query:limit", "parameter_required", True)],
        )
        self.assertEqual(
            _summary(diff_openapi(candidate, BASE)),
            [("/pets", "GET", "parameter:query:limit", "parameter_optional", False)],
        )

    def test_path_level_parameters_are_inherited_and_ref_resolved(self):
        candidate = _candidate()
        item = candidate["paths"]["/pets/{id}"]
        candidate["components"]["parameters"] = {"Id": item.pop("parameters")[0]}
        item["delete"]["parameters"] = [{"$ref": "#/components/parameters/Id"}]
        self.assertEqual(diff_openapi(BASE, candidate).changes, ())

    def test_parameter_schema_type_change_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "parameter:query:limit#", "type_changed", True)],
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("/pets", "POST", "request:application/json#/properties/nickname", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_additive_response_field_is_not_breaking(self):
        candidate = _candidate()
        pet = candidate["components"]["schemas"]["Pet"]
        pet["properties"]["age"] = {"type": "integer"}
        pet["required"].append("age")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [("/pets", "GET", "response:200:application/json#/items/properties/age", "property_added", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_newly_required_request_fields_are_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"] += ["species", "kind"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                ("/pets", "POST", "request:application/json#/properties/kind", "property_required", True),
                ("/pets", "POST", "request:application/json#/properties/species", "property_added", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/pets", "POST", "request", "request_body_optional", False)],
        )
        self.assertEqual(
            _summary(diff_openapi(candidate, BASE)),
            [("/pets", "POST", "request", "request_body_required", True)],
        )

    def test_narrowed_enum_is_breaking_and_widened_is_not(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["kind"]["enum"] = ["cat", "dog", "fish"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("/pets", "POST", "request:application/json#/properties/kind", "enum_narrowed", True),
                ("/pets", "POST", "request:application/json#/properties/kind", "enum_widened", False),
            ],
        )
        self.assertIn('"bird"', report.changes[0].message)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_property_removal(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "/pets", "GET", "response:200:application/json#/items/properties/owner/properties/phone",
                    "property_removed", True,
                ),
            ],
        )

    def test_nested_array_item_changes(self):
        candidate = _candidate()
        tag = candidate["components"]["schemas"]["NewPet"]["properties"]["tags"]["items"]
        tag["properties"]["color"] = {"type": "string"}
        tag["properties"]["label"]["type"] = "integer"
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [
                (
                    "/pets", "POST", "request:application/json#/properties/tags/items/properties/color",
                    "property_added", False,
                ),
                (
                    "/pets", "POST", "request:application/json#/properties/tags/items/properties/label",
                    "type_changed", True,
                ),
            ],
        )

    def test_response_property_becoming_optional_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["required"] = []
        self.assertEqual(
            _summary(diff_openapi(BASE, candidate)),
            [("/pets", "GET", "response:200:application/json#/items/properties/id", "property_optional", True)],
        )

    def test_recursive_schemas_terminate(self):
        base = copy.deepcopy(BASE)
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _summary(diff_openapi(base, candidate)),
            [("/pets", "GET", "response:200:application/json#/items/properties/name", "type_changed", True)],
        )


class TestDeterminismAndValidation(unittest.TestCase):
    def test_records_are_sorted_and_stable(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        del candidate["components"]["schemas"]["Pet"]["properties"]["name"]
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.path for c in first.changes], ["/owners", "/pets", "/pets", "/pets/{id}"])
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))
        self.assertEqual(len(first.breaking_changes), 3)

    def test_to_dict(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertIs(payload["has_breaking_changes"], True)
        self.assertEqual(payload["changes"][0]["kind"], "path_removed")

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_unresolvable_ref_raises(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["NewPet"]
        with self.assertRaises(ValueError):
            diff_openapi(BASE, candidate)


if __name__ == "__main__":
    unittest.main()
