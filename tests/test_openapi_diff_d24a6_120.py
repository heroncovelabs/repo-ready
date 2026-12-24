import copy
import unittest

from repo_ready.openapi_diff_d24a6_120 import ChangeRecord, OpenApiDiffReport, diff_openapi


def _spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "parameters": [{"in": "header", "name": "X-Trace", "schema": {"type": "string"}}],
                "get": {
                    "parameters": [{"in": "query", "name": "limit", "schema": {"type": "integer"}}],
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
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}}
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{id}": {
                "delete": {
                    "parameters": [{"in": "path", "name": "id", "required": True, "schema": {"type": "string"}}],
                    "responses": {"204": {"description": "deleted"}},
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
                        "status": {"type": "string", "enum": ["available", "pending", "sold"]},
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
                        "tag": {"type": "string"},
                        "owner": {"type": "object", "properties": {"name": {"type": "string"}}},
                    },
                },
            }
        },
    }


def _kinds(report: OpenApiDiffReport) -> list[tuple[str, str, str, str]]:
    return [(c.path, c.method, c.location, c.kind) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = diff_openapi(_spec(), _spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets/{id}", "", "", "path_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/pets"]["post"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "POST", "", "operation_removed")])
        self.assertTrue(report.changes[0].breaking)

    def test_removed_response_status(self) -> None:
        candidate = _spec()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "POST", "response[400]", "response_removed")])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_property(self) -> None:
        candidate = _spec()
        del candidate["components"]["schemas"]["Pet"]["properties"]["status"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "GET", "response[200][application/json][].status", "response_property_removed")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_request_media_type(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["post"]["requestBody"]["content"] = {
            "application/xml": {"schema": {"type": "object"}}
        }
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            [(c.kind, c.breaking) for c in report.changes],
            [("request_media_type_removed", True), ("request_media_type_added", False)],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"in": "query", "name": "owner", "required": True, "schema": {"type": "string"}}
        )
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameter[query:owner]", "required_parameter_added")])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameter[query:limit]", "parameter_became_required")])
        self.assertTrue(report.has_breaking_changes)

    def test_path_level_parameter_becoming_required(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["parameters"][0]["required"] = True
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", "parameter[header:X-Trace]", "parameter_became_required"),
                ("/pets", "POST", "parameter[header:X-Trace]", "parameter_became_required"),
            ],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"in": "query", "name": "offset", "schema": {"type": "integer"}}
        )
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameter[query:offset]", "parameter_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_parameter_enum_narrowed(self) -> None:
        base = _spec()
        base["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50, 100]
        candidate = copy.deepcopy(base)
        candidate["paths"]["/pets"]["get"]["parameters"][0]["schema"]["enum"] = [10, 50]
        report = diff_openapi(base, candidate)
        self.assertEqual(_kinds(report), [("/pets", "GET", "parameter[query:limit]", "enum_narrowed")])
        self.assertIn("100", report.changes[0].message)


class TestRequestSchema(unittest.TestCase):
    def test_new_required_request_property_is_breaking(self) -> None:
        candidate = _spec()
        new_pet = candidate["components"]["schemas"]["NewPet"]
        new_pet["properties"]["species"] = {"type": "string"}
        new_pet["required"].append("species")
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "request[application/json].species", "required_request_property_added")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_existing_request_property_becoming_required_is_breaking(self) -> None:
        candidate = _spec()
        candidate["components"]["schemas"]["NewPet"]["required"].append("tag")
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "request[application/json].tag", "request_property_became_required")],
        )

    def test_additive_optional_request_property_is_not_breaking(self) -> None:
        candidate = _spec()
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report), [("/pets", "POST", "request[application/json].nickname", "request_property_added")]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(_kinds(report), [("/pets", "POST", "request", "request_body_became_required")])
        self.assertTrue(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def test_nested_response_property_removed(self) -> None:
        candidate = _spec()
        del candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["email"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "GET", "response[200][application/json][].owner.email", "response_property_removed")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_additive_response_property(self) -> None:
        candidate = _spec()
        candidate["components"]["schemas"]["Pet"]["properties"]["owner"]["properties"]["phone"] = {"type": "string"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "GET", "response[200][application/json][].owner.phone", "response_property_added")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_nested_required_request_property(self) -> None:
        candidate = _spec()
        owner = candidate["components"]["schemas"]["NewPet"]["properties"]["owner"]
        owner["properties"]["email"] = {"type": "string"}
        owner["required"] = ["email"]
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [("/pets", "POST", "request[application/json].owner.email", "required_request_property_added")],
        )

    def test_nested_enum_and_type_changes(self) -> None:
        candidate = _spec()
        pet = candidate["components"]["schemas"]["Pet"]["properties"]
        pet["status"]["enum"] = ["available", "sold", "archived"]
        pet["id"]["type"] = "integer"
        report = diff_openapi(_spec(), candidate)
        location = "response[200][application/json][]"
        self.assertEqual(
            _kinds(report),
            [
                ("/pets", "GET", f"{location}.id", "type_changed"),
                ("/pets", "GET", f"{location}.status", "enum_narrowed"),
                ("/pets", "GET", f"{location}.status", "enum_widened"),
            ],
        )
        self.assertEqual([c.breaking for c in report.changes], [True, True, False])

    def test_recursive_ref_terminates(self) -> None:
        base = _spec()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(base, candidate)
        self.assertIn(
            ("/pets", "GET", "response[200][application/json][].age", "response_property_added"), _kinds(report)
        )
        self.assertFalse(report.has_breaking_changes)


class TestAdditions(unittest.TestCase):
    def test_added_path_operation_and_response_are_not_breaking(self) -> None:
        candidate = _spec()
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["paths"]["/pets/{id}"]["get"] = {"responses": {"200": {"description": "ok"}}}
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = diff_openapi(_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/owners", "", "", "path_added"),
                ("/pets", "POST", "response[409]", "response_added"),
                ("/pets/{id}", "GET", "", "operation_added"),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestReportShape(unittest.TestCase):
    def _mixed_candidate(self) -> dict:
        candidate = _spec()
        del candidate["paths"]["/pets/{id}"]
        candidate["paths"]["/owners"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        candidate["components"]["schemas"]["NewPet"]["properties"]["nickname"] = {"type": "string"}
        return candidate

    def test_changes_are_sorted_and_deterministic(self) -> None:
        first = diff_openapi(_spec(), self._mixed_candidate())
        second = diff_openapi(_spec(), self._mixed_candidate())
        self.assertEqual(first, second)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertTrue(all(isinstance(change, ChangeRecord) for change in first.changes))

    def test_to_dict_and_breaking_changes(self) -> None:
        report = diff_openapi(_spec(), self._mixed_candidate())
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(len(data["changes"]), 3)
        self.assertEqual([c.kind for c in report.breaking_changes], ["path_removed"])


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_document(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _spec())

    def test_unresolvable_ref(self) -> None:
        candidate = _spec()
        candidate["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"] = {
            "$ref": "#/components/schemas/Missing"
        }
        with self.assertRaises(ValueError):
            diff_openapi(_spec(), candidate)


if __name__ == "__main__":
    unittest.main()
