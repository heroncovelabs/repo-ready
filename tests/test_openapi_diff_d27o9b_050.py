import copy
import unittest

from repo_ready.openapi_diff_d27o9b_050 import OpenApiChange, diff_openapi


def _base_spec() -> dict:
    return {
        "openapi": "3.0.3",
        "paths": {
            "/pets": {
                "get": {
                    "parameters": [
                        {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    ],
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "array",
                                        "items": {"$ref": "#/components/schemas/Pet"},
                                    }
                                }
                            }
                        }
                    },
                },
                "post": {
                    "requestBody": {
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
                        }
                    },
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/pets/{id}": {
                "delete": {
                    "parameters": [
                        {"name": "id", "in": "path", "required": True, "schema": {"type": "string"}},
                    ],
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
                        "tag": {"type": "string"},
                        "status": {"type": "string", "enum": ["available", "sold"]},
                    },
                }
            }
        },
    }


def _post_body(spec: dict) -> dict:
    return spec["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]


def _kinds(report) -> list[tuple[str, str, str, bool]]:
    return [(c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        report = diff_openapi(_base_spec(), _base_spec())
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_reports_each_operation(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            report.changes,
            (OpenApiChange("/pets/{id}", "delete", "", "endpoint_removed", True, "DELETE /pets/{id} was removed"),),
        )
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets"]["post"]
        self.assertEqual(_kinds(diff_openapi(_base_spec(), candidate)), [("post", "", "endpoint_removed", True)])

    def test_removed_response_status_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)), [("post", "response 400", "response_removed", True)]
        )

    def test_removed_response_property_is_breaking(self) -> None:
        candidate = _base_spec()
        del candidate["components"]["schemas"]["Pet"]["properties"]["tag"]
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [("get", "response 200 application/json #/items/properties/tag", "property_removed", True)],
        )

    def test_removed_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"] = []
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)), [("get", "parameter query:limit", "parameter_removed", True)]
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"].append(
            {"name": "X-Tenant", "in": "header", "required": True, "schema": {"type": "string"}}
        )
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)), [("get", "parameter header:X-Tenant", "parameter_added", True)]
        )

    def test_parameter_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(_kinds(report), [("get", "parameter query:limit", "parameter_became_required", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets/{id}"]["delete"]["parameters"][0]["required"] = False
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)), [("delete", "parameter path:id", "parameter_became_optional", False)]
        )

    def test_newly_required_request_field_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["required"].append("kind")
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [("post", "request application/json #/properties/kind", "required_added", True)],
        )

    def test_new_required_request_field_reports_addition_and_requirement(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["properties"]["age"] = {"type": "integer"}
        _post_body(candidate)["required"].append("age")
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [
                ("post", "request application/json #/properties/age", "property_added", False),
                ("post", "request application/json #/properties/age", "required_added", True),
            ],
        )

    def test_request_body_becoming_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["paths"]["/pets"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)), [("post", "request", "request_body_became_required", True)]
        )


class TestAdditive(unittest.TestCase):
    def test_additive_optional_changes_are_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["properties"]["nickname"] = {"type": "string"}
        candidate["paths"]["/pets"]["get"]["parameters"].append({"name": "offset", "in": "query"})
        candidate["paths"]["/pets"]["post"]["responses"]["409"] = {"description": "conflict"}
        candidate["paths"]["/pets"]["put"] = {"responses": {"200": {"description": "ok"}}}
        candidate["components"]["schemas"]["Pet"]["properties"]["age"] = {"type": "integer"}
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("get", "parameter query:offset", "parameter_added", False),
                ("get", "response 200 application/json #/items/properties/age", "property_added", False),
                ("put", "", "endpoint_added", False),
                ("post", "request application/json #/properties/nickname", "property_added", False),
                ("post", "response 409", "response_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)


class TestEnums(unittest.TestCase):
    def test_narrowed_request_enum_is_breaking(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["properties"]["kind"]["enum"] = ["cat", "dog"]
        report = diff_openapi(_base_spec(), candidate)
        self.assertEqual(
            _kinds(report), [("post", "request application/json #/properties/kind", "enum_narrowed", True)]
        )
        self.assertIn("'bird'", report.changes[0].message)

    def test_widened_request_enum_is_not_breaking(self) -> None:
        candidate = _base_spec()
        _post_body(candidate)["properties"]["kind"]["enum"].append("fish")
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [("post", "request application/json #/properties/kind", "enum_widened", False)],
        )

    def test_widened_response_enum_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["Pet"]["properties"]["status"]["enum"].append("pending")
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [("get", "response 200 application/json #/items/properties/status", "enum_widened", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_changes(self) -> None:
        candidate = _base_spec()
        owner = _post_body(candidate)["properties"]["owner"]
        owner["properties"]["email"]["type"] = "integer"
        owner["properties"]["phone"] = {"type": "string"}
        owner["required"] = ["phone"]
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [
                ("post", "request application/json #/properties/owner/properties/email", "type_changed", True),
                ("post", "request application/json #/properties/owner/properties/phone", "property_added", False),
                ("post", "request application/json #/properties/owner/properties/phone", "required_added", True),
            ],
        )

    def test_response_field_no_longer_required_is_breaking(self) -> None:
        candidate = _base_spec()
        candidate["components"]["schemas"]["Pet"]["required"] = []
        self.assertEqual(
            _kinds(diff_openapi(_base_spec(), candidate)),
            [("get", "response 200 application/json #/items/properties/id", "required_removed", True)],
        )

    def test_recursive_refs_terminate(self) -> None:
        base = _base_spec()
        base["components"]["schemas"]["Pet"]["properties"]["parent"] = {"$ref": "#/components/schemas/Pet"}
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Pet"]["properties"]["tag"]["type"] = "integer"
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("get", "response 200 application/json #/items/properties/tag", "type_changed", True)],
        )


class TestDeterminismAndShape(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        del candidate["paths"]["/pets"]["post"]["responses"]["400"]
        candidate["paths"]["/a"] = {"get": {"responses": {}}}
        _post_body(candidate)["required"].append("kind")
        first = diff_openapi(_base_spec(), candidate)
        reordered = dict(reversed(list(candidate["paths"].items())))
        second = diff_openapi(_base_spec(), {**candidate, "paths": reordered})
        self.assertEqual(first, second)
        self.assertEqual(
            [(c.path, c.method, c.location) for c in first.changes],
            [
                ("/a", "get", ""),
                ("/pets", "post", "request application/json #/properties/kind"),
                ("/pets", "post", "response 400"),
                ("/pets/{id}", "delete", ""),
            ],
        )

    def test_to_dict(self) -> None:
        candidate = _base_spec()
        del candidate["paths"]["/pets/{id}"]
        data = diff_openapi(_base_spec(), candidate).to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "endpoint_removed")

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], _base_spec())


if __name__ == "__main__":
    unittest.main()
