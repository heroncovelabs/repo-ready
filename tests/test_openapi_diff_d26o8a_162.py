import copy
import unittest

from repo_ready.openapi_diff_d26o8a_162 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    DiffResult,
    SpecError,
    compare_specs,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(properties, required=None):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def _response(properties):
    schema = {"type": "object", "properties": properties}
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": {"description": "ok"}, "404": {"description": "nope"}},
            },
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


def _summary(result):
    return [(c.severity, c.kind, c.path, c.method, c.location, c.subject) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = compare_specs(BASE, copy.deepcopy(BASE))
        self.assertIsInstance(result, DiffResult)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents_have_no_changes(self) -> None:
        result = compare_specs({}, {"openapi": "3.0.3"})
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        result = compare_specs(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "path_removed", "/users/{id}", None, None, "/users/{id}")],
        )
        self.assertEqual(result.changes[0].message, "path /users/{id} was removed")

    def test_removed_operation_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "operation_removed", "/users", "post", None, "post")],
        )
        self.assertEqual(result.changes[0].message, "operation POST /users was removed")

    def test_removed_response_status_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["404"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "response_status_removed", "/users", "get", None, "404")],
        )


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_added_path_and_operation_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        after["paths"]["/users/{id}"]["patch"] = {}
        result = compare_specs(BASE, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "path_added", "/orders", None, None, "/orders"),
                (NON_BREAKING, "operation_added", "/users/{id}", "patch", None, "patch"),
            ],
        )

    def test_added_optional_parameter_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = compare_specs(BASE, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.changes, ())

    def test_added_optional_request_field_is_non_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}})}})
        after = _spec({"/a": {"post": _body({"name": {"type": "string"}, "nick": {"type": "string"}})}})
        result = compare_specs(before, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "request_field_added", "/a", "post", "body", "nick")],
        )

    def test_added_response_status_and_property_are_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"responses": _response({"id": {"type": "string"}})}}})
        after = _spec(
            {
                "/a": {
                    "get": {
                        "responses": {
                            **_response({"id": {"type": "string"}, "extra": {"type": "string"}}),
                            "500": {"description": "boom"},
                        }
                    }
                }
            }
        )
        result = compare_specs(before, after)
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "response_property_added", "/a", "get", None, "200.extra"),
                (NON_BREAKING, "response_status_added", "/a", "get", None, "500"),
            ],
        )


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        result = compare_specs(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "parameter_required", "/users", "get", "query", "q")],
        )
        self.assertEqual(
            result.changes[0].message, "GET /users now requires query parameter 'q'"
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "parameter_required", "/users", "get", "query", "limit")],
        )

    def test_parameter_ref_is_resolved(self) -> None:
        before = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Page"}]}}},
            components={"parameters": {"Page": {"name": "page", "in": "query"}}},
        )
        after = copy.deepcopy(before)
        after["components"]["parameters"]["Page"]["required"] = True
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "parameter_required", "/a", "get", "query", "page")],
        )


class TestRequestSchemaFields(unittest.TestCase):
    def test_new_required_field_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}})}})
        after = _spec(
            {
                "/a": {
                    "post": _body(
                        {"name": {"type": "string"}, "email": {"type": "string"}},
                        required=["email"],
                    )
                }
            }
        )
        result = compare_specs(before, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "request_field_required", "/a", "post", "body", "email")],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}})}})
        after = _spec({"/a": {"post": _body({"name": {"type": "string"}}, required=["name"])}})
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "request_field_required", "/a", "post", "body", "name")],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"status": {"enum": ["open", "closed", "archived"]}})}})
        after = _spec({"/a": {"post": _body({"status": {"enum": ["open", "closed"]}})}})
        result = compare_specs(before, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "enum_narrowed", "/a", "post", "body", "status")],
        )
        self.assertEqual(
            result.changes[0].message, "POST /a field 'status' enum lost value 'archived'"
        )

    def test_widened_enum_is_not_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"status": {"enum": ["open"]}})}})
        after = _spec({"/a": {"post": _body({"status": {"enum": ["open", "closed"]}})}})
        self.assertEqual(compare_specs(before, after).changes, ())

    def test_nested_object_field_required_is_breaking(self) -> None:
        def doc(zip_required):
            address = {
                "type": "object",
                "properties": {"zip": {"type": "string"}},
            }
            if zip_required:
                address["required"] = ["zip"]
            return _spec(
                {
                    "/a": {
                        "put": _body(
                            {"user": {"type": "object", "properties": {"address": address}}}
                        )
                    }
                }
            )

        result = compare_specs(doc(False), doc(True))
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "request_field_required", "/a", "put", "body", "user.address.zip")],
        )

    def test_nested_array_item_enum_narrowed_is_breaking(self) -> None:
        def doc(values):
            items = {"type": "object", "properties": {"kind": {"enum": values}}}
            return _spec(
                {
                    "/a": {
                        "post": _body(
                            {"tags": {"type": "array", "items": items}}
                        )
                    }
                }
            )

        result = compare_specs(doc(["a", "b"]), doc(["a"]))
        self.assertEqual(
            _summary(result),
            [(BREAKING, "enum_narrowed", "/a", "post", "body", "tags[].kind")],
        )


class TestResponseProperties(unittest.TestCase):
    def test_removed_response_property_is_breaking(self) -> None:
        before = _spec({"/a": {"get": {"responses": _response({"id": {}, "name": {}})}}})
        after = _spec({"/a": {"get": {"responses": _response({"id": {}})}}})
        result = compare_specs(before, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "response_property_removed", "/a", "get", None, "200.name")],
        )

    def test_nested_response_property_removed_is_breaking(self) -> None:
        def doc(with_zip):
            address = {"type": "object", "properties": {"city": {}}}
            if with_zip:
                address["properties"]["zip"] = {}
            return _spec(
                {"/a": {"get": {"responses": _response({"address": address})}}}
            )

        result = compare_specs(doc(True), doc(False))
        self.assertEqual(
            _summary(result),
            [(BREAKING, "response_property_removed", "/a", "get", None, "200.address.zip")],
        )


class TestDeterminismAndErrors(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        del after["paths"]["/users"]["post"]
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "q", "in": "query", "required": True}
        )
        forward = compare_specs(BASE, after)
        again = compare_specs(BASE, copy.deepcopy(after))
        self.assertEqual(forward, again)
        self.assertEqual(
            [c.kind for c in forward.changes],
            ["parameter_required", "operation_removed", "path_removed"],
        )
        self.assertEqual(
            [c.path for c in forward.changes], ["/users", "/users", "/users/{id}"]
        )

    def test_breaking_and_non_breaking_views(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        del after["paths"]["/users"]["post"]
        result = compare_specs(BASE, after)
        self.assertEqual([c.kind for c in result.breaking], ["operation_removed"])
        self.assertEqual([c.kind for c in result.non_breaking], ["path_added"])

    def test_to_dict_round_trip(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        record = compare_specs(BASE, after).changes[0]
        self.assertIsInstance(record, ChangeRecord)
        self.assertEqual(
            record.to_dict(),
            {
                "severity": BREAKING,
                "kind": "path_removed",
                "path": "/users/{id}",
                "method": None,
                "location": None,
                "subject": "/users/{id}",
                "message": "path /users/{id} was removed",
            },
        )

    def test_non_mapping_document_raises(self) -> None:
        with self.assertRaises(SpecError):
            compare_specs([], BASE)
        with self.assertRaises(SpecError):
            compare_specs(BASE, "not a mapping")

    def test_non_mapping_paths_raise(self) -> None:
        with self.assertRaises(SpecError):
            compare_specs({"paths": []}, BASE)

    def test_non_object_operation_raises(self) -> None:
        with self.assertRaises(SpecError):
            compare_specs(_spec({"/a": {"get": "nope"}}), _spec({"/a": {"get": {}}}))

    def test_parameter_without_name_raises(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(SpecError):
            compare_specs(bad, _spec({"/a": {"get": {}}}))

    def test_external_ref_raises(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/x"}]}}})
        with self.assertRaises(SpecError):
            compare_specs(bad, _spec({"/a": {"get": {}}}))

    def test_unresolved_ref_raises(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(SpecError):
            compare_specs(bad, _spec({"/a": {"get": {}}}))

    def test_circular_ref_raises(self) -> None:
        bad = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/A"}]}}},
            components={"parameters": {"A": {"$ref": "#/components/parameters/A"}}},
        )
        with self.assertRaises(SpecError):
            compare_specs(bad, _spec({"/a": {"get": {}}}))


if __name__ == "__main__":
    unittest.main()
