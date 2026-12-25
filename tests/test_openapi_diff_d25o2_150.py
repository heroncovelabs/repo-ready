import copy
import unittest

from repo_ready.openapi_diff_d25o2_150 import compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "paths": paths, **extra}


def _content(schema):
    return {"content": {"application/json": {"schema": schema}}}


def _post(request=None, response=None, **operation):
    if request is not None:
        operation["requestBody"] = _content(request)
    if response is not None:
        operation["responses"] = {"200": _content(response)}
    return _spec({"/u": {"post": operation}})


def _summary(diff):
    return [(c.kind, c.breaking, c.field) for c in diff.changes]


def _obj(properties, **extra):
    return {"type": "object", "properties": properties, **extra}


STR = {"type": "string"}


class TestEndpoints(unittest.TestCase):
    def test_identical_documents(self) -> None:
        spec = _post(_obj({"a": STR}), _obj({"b": STR}))
        diff = compare_openapi(spec, copy.deepcopy(spec))
        self.assertEqual(diff.changes, ())
        self.assertFalse(diff.has_breaking_changes)

    def test_removals_and_additions_are_sorted(self) -> None:
        base = _spec({"/b": {"get": {}}, "/a": {"get": {}, "delete": {}}})
        candidate = _spec({"/a": {"get": {}, "put": {}}, "/c": {"get": {}}})
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.kind, c.path, c.method, c.breaking) for c in diff.changes],
            [
                ("operation_added", "/a", "put", False),
                ("operation_removed", "/a", "delete", True),
                ("path_removed", "/b", None, True),
                ("path_added", "/c", None, False),
            ],
        )
        self.assertTrue(diff.has_breaking_changes)

    def test_response_status_codes(self) -> None:
        base = _spec({"/a": {"get": {"responses": {"200": {}, "404": {}}}}})
        candidate = _spec({"/a": {"get": {"responses": {200: {}, "202": {}}}}})
        diff = compare_openapi(base, candidate)
        self.assertEqual(
            [(c.kind, c.status, c.breaking) for c in diff.changes],
            [("response_status_added", "202", False), ("response_status_removed", "404", True)],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_and_optional(self) -> None:
        base = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        candidate = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query", "required": True},
            {"name": "y", "in": "query", "required": True},
            {"name": "z", "in": "query"},
        ]}}})
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [
                ("required_parameter_added", True, "x"),
                ("required_parameter_added", True, "y"),
                ("optional_parameter_added", False, "z"),
            ],
        )

    def test_narrowed_and_widened_enum(self) -> None:
        def spec(values):
            parameter = {"name": "s", "in": "query", "schema": {"enum": values}}
            return _spec({"/a": {"get": {"parameters": [parameter]}}})

        narrowed = compare_openapi(spec(["a", "b"]), spec(["a"]))
        self.assertEqual(_summary(narrowed), [("enum_narrowed", True, "s")])
        self.assertEqual(compare_openapi(spec(["a"]), spec(["a", "b"])).changes, ())


class TestSchemas(unittest.TestCase):
    def test_additive_optional_fields(self) -> None:
        diff = compare_openapi(
            _post(_obj({}), _obj({})), _post(_obj({"a": STR}), _obj({"b": STR}))
        )
        self.assertEqual(
            _summary(diff),
            [
                ("optional_request_field_added", False, "a"),
                ("response_property_added", False, "b"),
            ],
        )
        self.assertFalse(diff.has_breaking_changes)

    def test_newly_required_request_fields(self) -> None:
        base = _post(_obj({"a": STR}))
        candidate = _post(_obj({"a": STR, "b": STR}, required=["a", "b"]))
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [
                ("required_request_field_added", True, "a"),
                ("required_request_field_added", True, "b"),
            ],
        )

    def test_read_only_required_field_is_ignored_in_requests(self) -> None:
        candidate = _post(_obj({"id": {"readOnly": True}}, required=["id"]))
        self.assertEqual(compare_openapi(_post(_obj({})), candidate).changes, ())

    def test_response_property_becoming_write_only_is_removed(self) -> None:
        visible = _post(response=_obj({"a": STR}))
        hidden = _post(response=_obj({"a": {"type": "string", "writeOnly": True}}))
        diff = compare_openapi(visible, hidden)
        self.assertEqual(_summary(diff), [("response_property_removed", True, "a")])
        self.assertTrue(diff.has_breaking_changes)
        self.assertEqual(
            _summary(compare_openapi(hidden, visible)),
            [("response_property_added", False, "a")],
        )

    def test_required_field_no_longer_read_only(self) -> None:
        base = _post(_obj({"id": {"readOnly": True}}, required=["id"]))
        candidate = _post(_obj({"id": {}}, required=["id"]))
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [("required_request_field_added", True, "id")],
        )
        self.assertEqual(compare_openapi(candidate, base).changes, ())

    def test_request_body_becoming_required(self) -> None:
        base = _post(_obj({}))
        candidate = copy.deepcopy(base)
        candidate["paths"]["/u"]["post"]["requestBody"]["required"] = True
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [("required_request_body_added", True, None)],
        )

    def test_nested_diffs_through_refs_arrays_and_all_of(self) -> None:
        def spec(user):
            return _post(
                response={"type": "array", "items": {"$ref": "#/components/schemas/U"}}
            ) | {"components": {"schemas": {"U": user}}}

        base = spec(_obj({"address": _obj({"city": STR, "zip": STR}), "r": {"enum": [1, 2]}}))
        candidate = spec(
            {"allOf": [_obj({"address": _obj({"city": STR})}), _obj({"r": {"enum": [1]}})]}
        )
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [
                ("response_property_removed", True, "[].address.zip"),
                ("enum_narrowed", True, "[].r"),
            ],
        )

    def test_removed_response_schema_removes_properties(self) -> None:
        base = _post(response=_obj({"a": STR}))
        candidate = _post(responses={"200": {}})
        self.assertEqual(
            _summary(compare_openapi(base, candidate)),
            [("response_property_removed", True, "a")],
        )

    def test_recursive_schema_terminates(self) -> None:
        def spec(properties):
            node = {"$ref": "#/components/schemas/N"}
            schema = _obj({"next": node, **properties})
            return _post(response=node) | {"components": {"schemas": {"N": schema}}}

        self.assertEqual(
            _summary(compare_openapi(spec({"v": STR}), spec({}))),
            [("response_property_removed", True, "v")],
        )


class TestErrors(unittest.TestCase):
    def test_non_dict_document(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})

    def test_malformed_parts(self) -> None:
        bad = (
            {"paths": []},
            _post(_obj([])),
            _post({"required": [1]}),
            _post({"$ref": "other.json#/A"}),
            _post({"$ref": "#/components/missing"}),
            _post(parameters=[{"name": "x"}]),
        )
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                compare_openapi(spec, spec)


if __name__ == "__main__":
    unittest.main()
