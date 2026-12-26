import copy
import unittest

from repo_ready.openapi_diff_d26o8a_189 import ApiChange, OpenApiDiff, diff_openapi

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
                    "status": {"type": "string", "enum": ["available", "sold"]},
                    "owner": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                    },
                },
            },
            "NewPet": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "status": {"type": "string", "enum": ["available", "sold"]},
                    "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _summary(result):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in result.changes]


class IdenticalSpecTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        result = diff_openapi(BASE, _candidate())
        self.assertIsInstance(result, OpenApiDiff)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_rejects_non_mapping_documents(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "spec"])


class BreakingRemovalTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets/{id}", "", "", "path_removed", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets", "post", "", "operation_removed", True)])

    def test_removed_response_status_is_breaking(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets", "post", "responses.400", "response_removed", True)])

    def test_removed_response_property_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("/pets", "get", "responses.200.application/json.[].status", "property_removed", True)],
        )

    def test_removed_request_body_media_type_is_breaking(self):
        candidate = _candidate()
        content = candidate["paths"]["/pets"]["post"]["requestBody"]["content"]
        content["application/xml"] = content.pop("application/json")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/pets", "post", "requestBody.application/json", "media_type_removed", True),
                ("/pets", "post", "requestBody.application/xml", "media_type_added", False),
            ],
        )


class RequiredParameterTests(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets", "get", "parameters.header.tenant", "parameter_added", True)])
        self.assertTrue(result.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("/pets", "get", "parameters.query.limit", "parameter_required_added", True)]
        )

    def test_new_optional_parameter_is_not_breaking(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets", "get", "parameters.query.offset", "parameter_added", False)])
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameters_are_compared(self):
        candidate = _candidate()
        candidate["paths"]["/pets/{id}"]["parameters"][0]["schema"] = {"type": "integer"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(_summary(result), [("/pets/{id}", "delete", "parameters.path.id", "type_changed", True)])

    def test_newly_required_request_field_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"].append("status")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("/pets", "post", "requestBody.application/json.status", "required_added", True)]
        )

    def test_new_required_request_field_is_breaking(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"].append("species")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("/pets", "post", "requestBody.application/json.species", "property_added", True)]
        )


class AdditiveChangeTests(unittest.TestCase):
    def test_additive_optional_request_field_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("/pets", "post", "requestBody.application/json.nickname", "property_added", False)]
        )
        self.assertFalse(result.has_breaking_changes)

    def test_additive_response_field_endpoint_and_status_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/stores"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/pets", "get", "responses.200.application/json.[].age", "property_added", False),
                ("/pets", "post", "responses.409", "response_added", False),
                ("/pets/{id}", "get", "", "operation_added", False),
                ("/stores", "", "", "path_added", False),
            ],
        )
        self.assertFalse(result.has_breaking_changes)


class EnumTests(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["status"]["enum"] = ["available"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result), [("/pets", "post", "requestBody.application/json.status", "enum_narrowed", True)]
        )
        self.assertIn("'sold'", result.changes[0].message)

    def test_widened_enum_breaks_responses_but_not_requests(self):
        candidate = _candidate()
        for schema in ("Pet", "NewPet"):
            candidate["components"]["schemas"][schema]["properties"]["status"]["enum"].append("pending")
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/pets", "get", "responses.200.application/json.[].status", "enum_widened", True),
                ("/pets", "post", "requestBody.application/json.status", "enum_widened", False),
            ],
        )


class NestedSchemaTests(unittest.TestCase):
    def test_nested_response_property_removal_is_breaking(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("/pets", "get", "responses.200.application/json.[].owner.email", "property_removed", True)],
        )

    def test_nested_request_fields_classify_by_requiredness(self):
        candidate = _candidate()
        owner = candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]
        owner["properties"]["phone"] = {"type": "string"}
        owner["properties"]["email"] = {"type": "string"}
        owner["required"] = ["email"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [
                ("/pets", "post", "requestBody.application/json.owner.email", "property_added", True),
                ("/pets", "post", "requestBody.application/json.owner.phone", "property_added", False),
            ],
        )

    def test_response_field_no_longer_required_is_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["required"] = ["id"]
        result = diff_openapi(BASE, candidate)
        self.assertEqual(
            _summary(result),
            [("/pets", "get", "responses.200.application/json.[].name", "required_removed", True)],
        )

    def test_recursive_references_terminate(self):
        base = {
            "paths": {
                "/nodes": {
                    "get": {
                        "responses": {
                            "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}},
                        },
                    }
                }
            },
        }
        candidate = copy.deepcopy(base)
        del candidate["components"]["schemas"]["Node"]["properties"]["label"]
        result = diff_openapi(base, candidate)
        self.assertEqual(
            _summary(result),
            [("/nodes", "get", "responses.200.application/json.label", "property_removed", True)],
        )


class DeterminismTests(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/stores"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        first = diff_openapi(BASE, candidate)
        second = diff_openapi(copy.deepcopy(BASE), copy.deepcopy(candidate))
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 2)

    def test_to_dict_reports_gate_verdict(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["get"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(
            payload["changes"],
            [ApiChange("/pets", "get", "", "operation_removed", True, "GET /pets was removed").to_dict()],
        )


if __name__ == "__main__":
    unittest.main()
