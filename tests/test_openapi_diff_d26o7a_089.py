import copy
import unittest

from repo_ready.openapi_diff_d26o7a_089 import ChangeRecord, DiffReport, diff_openapi


def _json(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _base():
    return _spec(
        {
            "/users": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query"}],
                    "responses": {
                        "200": _json(
                            {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "name": {"type": "string"},
                                    },
                                },
                            }
                        ),
                    },
                },
                "post": {
                    "requestBody": _json(
                        {
                            "type": "object",
                            "required": ["name"],
                            "properties": {
                                "name": {"type": "string"},
                                "role": {"type": "string", "enum": ["admin", "member", "guest"]},
                                "address": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                },
                            },
                        }
                    ),
                    "responses": {"201": {"description": "created"}, "400": {"description": "bad"}},
                },
            },
            "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
        }
    )


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = diff_openapi(_base(), _base())
        self.assertEqual(report, DiffReport(()))
        self.assertFalse(report.has_breaking_changes)

    def test_documents_without_paths(self) -> None:
        self.assertEqual(diff_openapi({}, {"paths": {}}).changes, ())

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            diff_openapi([], {})


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path(self) -> None:
        candidate = _base()
        del candidate["paths"]["/health"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("/health", "", "", "path_removed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "post", "", "operation_removed", True)],
        )

    def test_removed_response_status(self) -> None:
        candidate = _base()
        del candidate["paths"]["/users"]["post"]["responses"]["400"]
        candidate["paths"]["/users"]["post"]["responses"]["409"] = {"description": "conflict"}
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [
                ("/users", "post", "response 400", "response_removed", True),
                ("/users", "post", "response 409", "response_added", False),
            ],
        )

    def test_removed_response_property(self) -> None:
        candidate = _base()
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]
        del item["properties"]["name"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("/users", "get", "response 200 [].name", "response_property_removed", True)]
        )

    def test_narrowed_enum(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "member"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(_kinds(report), [("/users", "post", "request body role", "enum_narrowed", True)])
        self.assertIn("'guest'", report.changes[0].message)

    def test_type_change(self) -> None:
        candidate = _base()
        schema = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        schema["properties"]["name"]["type"] = "integer"
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "post", "request body name", "type_changed", True)],
        )


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_parameter(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "get", "parameter header:tenant", "required_parameter_added", True)],
        )

    def test_optional_parameter_became_required(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "get", "parameter query:limit", "parameter_became_required", True)],
        )

    def test_path_level_required_parameter_applies_to_operations(self) -> None:
        candidate = _base()
        candidate["paths"]["/health"]["parameters"] = [{"name": "probe", "in": "query", "required": True}]
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/health", "get", "parameter query:probe", "required_parameter_added", True)],
        )

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        candidate = _base()
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report), [("/users", "get", "parameter query:cursor", "optional_parameter_added", False)]
        )
        self.assertFalse(report.has_breaking_changes)


class TestAdditiveChanges(unittest.TestCase):
    def test_additive_optional_fields_are_not_breaking(self) -> None:
        candidate = _base()
        request = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        request["properties"]["nickname"] = {"type": "string"}
        request["properties"]["role"]["enum"].append("owner")
        item = candidate["paths"]["/users"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]
        item["properties"]["email"] = {"type": "string"}
        candidate["paths"]["/users"]["delete"] = {}
        candidate["paths"]["/status"] = {"get": {}}
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/status", "", "", "path_added", False),
                ("/users", "get", "response 200 [].email", "response_property_added", False),
                ("/users", "post", "request body nickname", "optional_request_property_added", False),
                ("/users", "post", "request body role", "enum_widened", False),
                ("/users", "delete", "", "operation_added", False),
            ],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        candidate = _base()
        request = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        request["properties"]["email"] = {"type": "string"}
        request["required"].append("email")
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "post", "request body email", "required_request_property_added", True)],
        )

    def test_existing_request_field_became_required(self) -> None:
        candidate = _base()
        request = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        request["required"].append("role")
        self.assertEqual(
            _kinds(diff_openapi(_base(), candidate)),
            [("/users", "post", "request body role", "request_property_became_required", True)],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_request_and_response_diffs(self) -> None:
        candidate = _base()
        address = candidate["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"]["schema"][
            "properties"
        ]["address"]
        address["properties"]["zip"] = {"type": "string"}
        address["properties"]["street"] = {"type": "string"}
        address["required"] = ["zip"]
        report = diff_openapi(_base(), candidate)
        self.assertEqual(
            _kinds(report),
            [
                ("/users", "post", "request body address.street", "optional_request_property_added", False),
                ("/users", "post", "request body address.zip", "required_request_property_added", True),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_refs_are_resolved(self) -> None:
        def spec(user):
            return _spec(
                {"/me": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/User"})}}}},
                components={"schemas": {"User": user}},
            )

        base = spec({"type": "object", "properties": {"id": {"type": "string"}, "tag": {"type": "string"}}})
        candidate = spec({"type": "object", "properties": {"id": {"type": "string"}}})
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("/me", "get", "response 200 tag", "response_property_removed", True)],
        )

    def test_recursive_schema_terminates(self) -> None:
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/components/schemas/Node"}}},
        }
        base = _spec(
            {"/tree": {"get": {"responses": {"200": _json({"$ref": "#/components/schemas/Node"})}}}},
            components={"schemas": {"Node": node}},
        )
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["label"] = {"type": "string"}
        self.assertEqual(
            _kinds(diff_openapi(base, candidate)),
            [("/tree", "get", "response 200 label", "response_property_added", False)],
        )


class TestDeterminism(unittest.TestCase):
    def test_order_is_independent_of_key_order(self) -> None:
        candidate = _base()
        del candidate["paths"]["/health"]
        del candidate["paths"]["/users"]["post"]
        candidate["paths"]["/users"]["get"]["parameters"].append({"name": "x", "in": "query", "required": True})
        reordered = {"paths": dict(reversed(list(candidate["paths"].items())))}
        first = diff_openapi(_base(), candidate)
        self.assertEqual(first, diff_openapi(_base(), reordered))
        self.assertEqual(
            _kinds(first),
            [
                ("/health", "", "", "path_removed", True),
                ("/users", "get", "parameter query:x", "required_parameter_added", True),
                ("/users", "post", "", "operation_removed", True),
            ],
        )
        self.assertIsInstance(first.changes[0], ChangeRecord)
        self.assertEqual(len(first.breaking_changes), 3)


if __name__ == "__main__":
    unittest.main()
