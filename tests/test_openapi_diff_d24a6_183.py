import copy
import unittest

from repo_ready.openapi_diff_d24a6_183 import ApiChange, OpenApiDiffReport, diff_openapi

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
        "/pets/{petId}": {
            "parameters": [{"name": "petId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "delete": {"responses": {"204": {"description": "deleted"}}},
        },
    },
    "components": {
        "schemas": {
            "Pet": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "integer"},
                    "name": {"type": "string"},
                    "status": {"type": "string", "enum": ["available", "sold"]},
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
                    "tag": {"type": "string"},
                    "address": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(report):
    return [(c.kind, c.method, c.path, c.breaking) for c in report.changes]


class IdenticalDocumentsTest(unittest.TestCase):
    def test_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class BreakingRemovalTest(unittest.TestCase):
    def test_removed_path_removes_every_endpoint(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("endpoint_removed", "delete", "/pets/{petId}", True)])
        self.assertEqual(report.changes[0].pointer, "#/paths/~1pets~1{petId}/delete")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("endpoint_removed", "post", "/pets", True)])

    def test_removed_response_status_code(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("response_removed", "post", "/pets", True)])
        self.assertEqual(report.changes[0].pointer, "#/paths/~1pets/post/responses/400")

    def test_removed_response_property(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("property_removed", "get", "/pets", True)])
        self.assertIn("field '[].status' was removed", report.changes[0].message)

    def test_removed_parameter(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]["parameters"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("parameter_removed", "get", "/pets", True)])

    def test_removed_media_type(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in report.changes],
            [("media_type_removed", True), ("media_type_added", False)],
        )


class NewlyRequiredTest(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "species", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("parameter_added", "get", "/pets", True)])
        self.assertIn("added as required", report.changes[0].message)

    def test_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("required_added", "get", "/pets", True)])
        self.assertEqual(report.changes[0].pointer, "#/paths/~1pets/get/parameters/query/limit")

    def test_parameter_becoming_optional_is_not_breaking(self):
        candidate = _candidate()
        base = _candidate()
        base["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(base, candidate)
        self.assertEqual(_summary(report), [("required_removed", "get", "/pets", False)])

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"].append("species")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("property_added", "post", "/pets", True)])

    def test_existing_request_field_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"].append("tag")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("required_added", "post", "/pets", True)])

    def test_response_field_becoming_optional_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["required"] = ["id"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("required_removed", "get", "/pets", True)])

    def test_new_required_request_body_is_breaking(self):
        base = _candidate()
        del base["paths"]["/pets/{petId}"]["delete"]
        base["paths"]["/pets/{petId}"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate = copy.deepcopy(base)
        candidate["paths"]["/pets/{petId}"]["put"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = diff_openapi(base, candidate)
        self.assertEqual(_summary(report), [("request_body_added", "put", "/pets/{petId}", True)])


class AdditiveChangeTest(unittest.TestCase):
    def test_additive_optional_changes_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        candidate["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "missing"}
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(report),
            [
                ("endpoint_added", "get", "/owners", False),
                ("parameter_added", "get", "/pets", False),
                ("property_added", "get", "/pets", False),
                ("response_added", "get", "/pets", False),
                ("property_added", "post", "/pets", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking_changes, ())

    def test_new_required_response_field_is_not_breaking(self):
        candidate = _candidate()
        pet = candidate["components"]["schemas"]["Pet"]
        pet["properties"]["age"] = {"type": "integer"}
        pet["required"].append("age")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("property_added", "get", "/pets", False)])

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["status"]["enum"].append("pending")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("enum_widened", "get", "/pets", False)])


class NestedSchemaTest(unittest.TestCase):
    def test_nested_response_property_removed(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(report), [("property_removed", "get", "/pets", True)])
        change = report.changes[0]
        self.assertEqual(
            change.pointer,
            "#/paths/~1pets/get/responses/200/content/application~1json/schema/items/properties/owner/properties/phone",
        )
        self.assertIn("'[].owner.phone'", change.message)

    def test_nested_request_field_added_as_required_and_optional(self):
        candidate = _candidate()
        address = candidate["components"]["schemas"]["NewPet"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.pointer.rsplit("/", 1)[-1], c.kind, c.breaking) for c in report.changes],
            [("street", "property_added", False), ("zip", "property_added", True)],
        )

    def test_narrowed_nested_enum_and_type_change(self):
        candidate = _candidate()
        properties = candidate["components"]["schemas"]["Pet"]["properties"]
        properties["status"]["enum"] = ["available"]
        properties["id"]["type"] = "string"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in report.changes],
            [("type_changed", True), ("enum_narrowed", True)],
        )
        self.assertIn('dropped "sold"', report.changes[1].message)

    def test_recursive_schemas_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["status"]["enum"] = ["sold"]
        report = diff_openapi(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["enum_narrowed"])


class DeterminismTest(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["components"]["schemas"]["Pet"]["properties"].pop("name")
        reordered = dict(reversed(list(candidate["paths"].items())))
        candidate["paths"] = reordered
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        self.assertEqual(
            _summary(first),
            [
                ("property_removed", "get", "/pets", True),
                ("response_added", "post", "/pets", False),
                ("endpoint_removed", "delete", "/pets/{petId}", True),
            ],
        )
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)
        payload = first.to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "property_removed")
        self.assertIsInstance(first.changes[0], ApiChange)


class InputValidationTest(unittest.TestCase):
    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi([], BASE)

    def test_rejects_swagger_2(self):
        with self.assertRaises(ValueError):
            diff_openapi({"swagger": "2.0", "openapi": "2.0"}, BASE)


if __name__ == "__main__":
    unittest.main()
