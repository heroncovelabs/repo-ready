import copy
import unittest

from repo_ready.openapi_diff_d24a6_232 import BREAKING_KINDS, OpenApiChange, diff_openapi

BASE = {
    "openapi": "3.0.3",
    "info": {"title": "Pets", "version": "1.0.0"},
    "paths": {
        "/pets": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                ],
                "responses": {
                    "200": {
                        "description": "ok",
                        "content": {
                            "application/json": {
                                "schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}},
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
            "delete": {"responses": {"204": {"description": "gone"}}},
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
                    "address": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            },
        }
    },
}


def _candidate():
    return copy.deepcopy(BASE)


def _records(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = diff_openapi(BASE, _candidate())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_rejects_non_mapping(self):
        with self.assertRaises(TypeError):
            diff_openapi(BASE, ["not", "a", "dict"])


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets/{petId}", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "POST", "", "operation_removed", True)])

    def test_removed_response_status(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "POST", "responses.400", "response_removed", True)])

    def test_removed_response_property(self):
        candidate = _candidate()
        del candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "responses.200.application/json.items.properties.status", "response_field_removed", True)],
        )

    def test_removed_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        report = diff_openapi(BASE, candidate)
        self.assertEqual(_records(report), [("/pets", "GET", "parameters.query.limit", "parameter_removed", True)])

    def test_narrowed_enum(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["status"]["enum"] = ["available"]
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "responses.200.application/json.items.properties.status", "enum_narrowed", True)],
        )
        self.assertIn('"sold"', report.changes[0].message)

    def test_type_change(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["tag"]["type"] = "integer"
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody.application/json.properties.tag", "type_changed", True)],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/pets", "GET", "parameters.header.X-Tenant", "required_parameter_added", True)]
        )

    def test_parameter_became_required(self):
        candidate = _candidate()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report), [("/pets", "GET", "parameters.query.limit", "parameter_became_required", True)]
        )

    def test_new_required_request_field(self):
        candidate = _candidate()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"].append("species")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody.application/json.properties.species", "required_request_field_added", True)],
        )

    def test_existing_request_field_became_required(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["required"].append("tag")
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "POST", "requestBody.application/json.properties.tag", "request_field_became_required", True)],
        )

    def test_request_body_became_required(self):
        base = _candidate()
        base["paths"]["/pets"]["post"]["requestBody"]["required"] = False
        report = diff_openapi(base, BASE)
        self.assertEqual(_records(report), [("/pets", "POST", "requestBody", "request_body_became_required", True)])


class TestNonBreakingAdditions(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        candidate["components"]["schemas"]["Pet"]["properties"]["born"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "offset", "in": "query", "schema": {"type": "integer"}}
        )
        candidate["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "none"}
        candidate["paths"]["/pets"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        report = diff_openapi(BASE, candidate)
        self.assertEqual(
            _records(report),
            [
                ("/owners", "", "", "path_added", False),
                ("/pets", "GET", "parameters.query.offset", "parameter_added", False),
                ("/pets", "GET", "responses.200.application/json.items.properties.born", "response_field_added", False),
                ("/pets", "GET", "responses.404", "response_added", False),
                ("/pets", "POST", "requestBody.application/json.properties.nickname", "request_field_added", False),
                ("/pets", "PUT", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_widened_enum_is_not_breaking(self):
        candidate = _candidate()
        candidate["components"]["schemas"]["Pet"]["properties"]["status"]["enum"].append("pending")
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
                    "/pets", "GET", "responses.200.application/json.items.properties.owner.properties.phone",
                    "response_field_removed", True,
                )
            ],
        )

    def test_nested_request_fields(self):
        candidate = _candidate()
        address = candidate["components"]["schemas"]["NewPet"]["properties"]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(BASE, candidate)
        prefix = "requestBody.application/json.properties.address.properties."
        self.assertEqual(
            _records(report),
            [
                ("/pets", "POST", prefix + "street", "request_field_added", False),
                ("/pets", "POST", prefix + "zip", "required_request_field_added", True),
            ],
        )

    def test_recursive_refs_terminate(self):
        base = _candidate()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["name"]["type"] = "integer"
        report = diff_openapi(base, candidate)
        self.assertEqual(
            _records(report),
            [("/pets", "GET", "responses.200.application/json.items.properties.name", "type_changed", True)],
        )


class TestReport(unittest.TestCase):
    def _mixed_candidate(self):
        candidate = _candidate()
        del candidate["paths"]["/pets/{petId}"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["components"]["schemas"]["NewPet"]["required"].append("tag")
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        return candidate

    def test_changes_are_sorted_and_deterministic(self):
        first = diff_openapi(BASE, self._mixed_candidate())
        second = diff_openapi(copy.deepcopy(BASE), self._mixed_candidate())
        self.assertEqual(first, second)
        keys = [(c.path, c.method, c.location, c.kind) for c in first.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertTrue(first.has_breaking_changes)
        self.assertEqual(len(first.breaking_changes), 3)

    def test_breaking_flag_matches_kind(self):
        for change in diff_openapi(BASE, self._mixed_candidate()).changes:
            self.assertIsInstance(change, OpenApiChange)
            self.assertEqual(change.breaking, change.kind in BREAKING_KINDS)

    def test_to_dict(self):
        candidate = _candidate()
        del candidate["paths"]["/pets"]["post"]
        payload = diff_openapi(BASE, candidate).to_dict()
        self.assertTrue(payload["has_breaking_changes"])
        self.assertEqual(payload["changes"][0]["kind"], "operation_removed")


if __name__ == "__main__":
    unittest.main()
