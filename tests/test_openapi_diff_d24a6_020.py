import copy
import json
import unittest

from repo_ready.openapi_diff_d24a6_020 import ApiChange, OpenApiDiffReport, diff_openapi_specs

JSON = "application/json"
BODY = f"requestBody.{JSON}"
OK = f"responses.200.{JSON}"


def _spec(paths, **schemas):
    return {"openapi": "3.0.3", "paths": paths, "components": {"schemas": schemas}}


def _obj(required=(), **properties):
    return {"type": "object", "required": list(required), "properties": properties}


def _request(schema, **schemas):
    return _spec({"/a": {"post": {"requestBody": {"content": {JSON: {"schema": schema}}}}}}, **schemas)


def _response(schema, **schemas):
    return _spec(
        {"/a": {"get": {"responses": {"200": {"content": {JSON: {"schema": schema}}}}}}}, **schemas
    )


def _params(*parameters):
    return _spec({"/a": {"get": {"parameters": list(parameters)}}})


def _records(report):
    return [(c.location, c.field, c.kind, c.breaking) for c in report.changes]


STR = {"type": "string"}
INT = {"type": "integer"}


class _DiffTestCase(unittest.TestCase):
    def assertDiff(self, base, candidate, expected):
        report = diff_openapi_specs(base, candidate)
        self.assertEqual(_records(report), expected)
        self.assertIs(report.has_breaking_changes, any(record[3] for record in expected))


class TestEndpoints(_DiffTestCase):
    def test_removed_path_reports_each_endpoint(self) -> None:
        report = diff_openapi_specs(
            _spec({"/a": {"post": {}, "get": {}}, "/b": {"get": {}}}), _spec({"/b": {"get": {}}})
        )
        self.assertEqual(report.changes, (
            ApiChange("/a", "get", "", "", "endpoint_removed", True, "GET /a: endpoint was removed"),
            ApiChange("/a", "post", "", "", "endpoint_removed", True, "POST /a: endpoint was removed"),
        ))
        self.assertIs(report.has_breaking_changes, True)

    def test_removed_method(self) -> None:
        self.assertDiff(
            _spec({"/a": {"get": {}, "delete": {}}}), _spec({"/a": {"get": {}}}),
            [("", "", "endpoint_removed", True)],
        )

    def test_added_endpoint_is_not_breaking(self) -> None:
        self.assertDiff(
            _spec({"/a": {"get": {}}}), _spec({"/a": {"get": {}, "put": {}}, "/b": {"get": {}}}),
            [("", "", "endpoint_added", False)] * 2,
        )

    def test_non_operation_keys_are_ignored(self) -> None:
        self.assertDiff(
            _spec({"/a": {"get": {}, "summary": "s"}, "x-internal": {"get": {}}}),
            _spec({"/a": {"get": {}}}), [],
        )


class TestParameters(_DiffTestCase):
    def test_new_required_parameter(self) -> None:
        self.assertDiff(
            _params(), _params({"name": "q", "in": "query", "required": True}),
            [("parameters.query.q", "", "required_parameter_added", True)],
        )

    def test_new_optional_parameter(self) -> None:
        self.assertDiff(
            _params(), _params({"name": "q", "in": "query"}),
            [("parameters.query.q", "", "optional_parameter_added", False)],
        )

    def test_requiredness_change(self) -> None:
        optional = _params({"name": "q", "in": "query"})
        required = _params({"name": "q", "in": "query", "required": True})
        self.assertDiff(
            optional, required, [("parameters.query.q", "", "parameter_became_required", True)]
        )
        self.assertDiff(
            required, optional, [("parameters.query.q", "", "parameter_became_optional", False)]
        )

    def test_removed_parameter(self) -> None:
        self.assertDiff(
            _params({"name": "q", "in": "query"}), _params(),
            [("parameters.query.q", "", "parameter_removed", True)],
        )

    def test_parameter_enum_narrowed(self) -> None:
        def spec(*values):
            return _params({"name": "s", "in": "query", "schema": {"type": "string", "enum": [*values]}})

        self.assertDiff(
            spec("a", "b"), spec("a"), [("parameters.query.s", "", "enum_narrowed", True)]
        )

    def test_parameter_content_schema(self) -> None:
        def spec(schema):
            return _params({"name": "f", "in": "query", "content": {JSON: {"schema": schema}}})

        self.assertDiff(spec(STR), spec(INT), [("parameters.query.f", "", "type_changed", True)])

    def test_path_level_parameters_are_inherited_and_overridden(self) -> None:
        shared = {"name": "t", "in": "query", "required": True}
        self.assertDiff(
            _params(), _spec({"/a": {"parameters": [shared], "get": {}}}),
            [("parameters.query.t", "", "required_parameter_added", True)],
        )
        override = {"parameters": [{"name": "t", "in": "query"}]}
        self.assertDiff(
            _params(), _spec({"/a": {"parameters": [shared], "get": override}}),
            [("parameters.query.t", "", "optional_parameter_added", False)],
        )

    def test_header_names_are_case_insensitive(self) -> None:
        self.assertDiff(
            _params({"name": "X-Id", "in": "header"}), _params({"name": "x-id", "in": "header"}), []
        )


class TestRequestBody(_DiffTestCase):
    def test_new_required_field(self) -> None:
        self.assertDiff(
            _request(_obj(name=STR)), _request(_obj(["age"], name=STR, age=INT)),
            [(BODY, "age", "required_field_added", True)],
        )

    def test_field_becoming_required_or_optional(self) -> None:
        optional, required = _request(_obj(name=STR)), _request(_obj(["name"], name=STR))
        self.assertDiff(optional, required, [(BODY, "name", "field_became_required", True)])
        self.assertDiff(required, optional, [(BODY, "name", "field_became_optional", False)])

    def test_additive_optional_field(self) -> None:
        # The new field's own required children do not make the field required.
        self.assertDiff(
            _request(_obj(name=STR)), _request(_obj(name=STR, address=_obj(["city"], city=STR))),
            [(BODY, "address", "optional_field_added", False)],
        )

    def test_removed_field(self) -> None:
        self.assertDiff(
            _request(_obj(name=STR, age=INT)), _request(_obj(name=STR)),
            [(BODY, "age", "field_removed", True)],
        )

    def test_enum_changes(self) -> None:
        narrow = _request(_obj(s={"type": "string", "enum": ["a"]}))
        wide = _request(_obj(s={"type": "string", "enum": ["b", "a"]}))
        self.assertDiff(wide, narrow, [(BODY, "s", "enum_narrowed", True)])
        self.assertDiff(narrow, wide, [(BODY, "s", "enum_widened", False)])
        self.assertDiff(_request(_obj(s=STR)), narrow, [(BODY, "s", "enum_narrowed", True)])

    def test_enum_order_does_not_matter(self) -> None:
        self.assertDiff(_request({"enum": ["a", "b"]}), _request({"enum": ["b", "a"]}), [])

    def test_type_changes(self) -> None:
        integer, number = _request(INT), _request({"type": "number"})
        self.assertDiff(integer, number, [(BODY, "", "type_changed", False)])
        self.assertDiff(number, integer, [(BODY, "", "type_changed", True)])

    def test_nullable_matches_type_array(self) -> None:
        self.assertDiff(
            _request({"type": "string", "nullable": True}), _request({"type": ["string", "null"]}), []
        )

    def test_implied_object_type(self) -> None:
        self.assertDiff(_request({"properties": {"a": STR}}), _request(_obj(a=STR)), [])

    def test_body_added_removed_and_required(self) -> None:
        def spec(body):
            return _spec({"/a": {"post": {} if body is None else {"requestBody": body}}})

        optional, required = {"content": {}}, {"content": {}, "required": True}
        for base, candidate, kind, breaking in (
            (None, optional, "optional_request_body_added", False),
            (None, required, "required_request_body_added", True),
            (optional, required, "request_body_became_required", True),
            (required, optional, "request_body_became_optional", False),
            (optional, None, "request_body_removed", True),
        ):
            with self.subTest(kind=kind):
                self.assertDiff(spec(base), spec(candidate), [("requestBody", "", kind, breaking)])

    def test_read_only_fields_only_affect_responses(self) -> None:
        old, new = _obj(), _obj(["id"], id={"type": "string", "readOnly": True})
        self.assertDiff(_request(old), _request(new), [])
        self.assertDiff(
            _response(old), _response(new), [(OK, "id", "required_field_added", False)]
        )


class TestResponses(_DiffTestCase):
    def test_status_codes(self) -> None:
        self.assertDiff(
            _spec({"/a": {"get": {"responses": {"200": {}, "404": {}}}}}),
            _spec({"/a": {"get": {"responses": {200: {}, "default": {}}}}}),
            [
                ("responses.404", "", "response_removed", True),
                ("responses.default", "", "response_added", False),
            ],
        )

    def test_media_types(self) -> None:
        def spec(media):
            return _spec({"/a": {"get": {"responses": {"200": {"content": {media: {}}}}}}})

        self.assertDiff(spec("text/csv"), spec("text/html"), [
            ("responses.200.text/csv", "", "media_type_removed", True),
            ("responses.200.text/html", "", "media_type_added", False),
        ])

    def test_removed_property(self) -> None:
        self.assertDiff(
            _response(_obj(id=STR, name=STR)), _response(_obj(id=STR)),
            [(OK, "name", "field_removed", True)],
        )

    def test_added_property(self) -> None:
        self.assertDiff(
            _response(_obj(id=STR)), _response(_obj(["name"], id=STR, name=STR, nick=STR)),
            [
                (OK, "name", "required_field_added", False),
                (OK, "nick", "optional_field_added", False),
            ],
        )

    def test_output_contract_directions(self) -> None:
        enum_a, enum_ab = {"enum": ["a"]}, {"enum": ["a", "b"]}
        for old, new, field, kind, breaking in (
            (_obj(["x"], x=STR), _obj(x=STR), "x", "field_became_optional", True),
            (_obj(x=STR), _obj(["x"], x=STR), "x", "field_became_required", False),
            (enum_ab, enum_a, "", "enum_narrowed", True),
            (enum_a, enum_ab, "", "enum_widened", True),
            (INT, {"type": "number"}, "", "type_changed", True),
            ({"type": "number"}, INT, "", "type_changed", False),
        ):
            with self.subTest(kind=kind, breaking=breaking):
                self.assertDiff(_response(old), _response(new), [(OK, field, kind, breaking)])


class TestNestedSchemas(_DiffTestCase):
    def test_nested_objects_arrays_and_maps(self) -> None:
        def nest(leaf):
            return _obj(
                address=_obj(geo=leaf),
                rows={"type": "array", "items": leaf},
                tags={"type": "object", "additionalProperties": leaf},
            )

        old, new = nest(_obj(a=STR)), nest(_obj(["b"], b=STR))
        fields = ("address.geo", "rows[]", "tags.*")
        self.assertDiff(_request(old), _request(new), [
            record for field in fields for record in (
                (BODY, f"{field}.a", "field_removed", True),
                (BODY, f"{field}.b", "required_field_added", True),
            )
        ])

    def test_nested_additive_optional_field(self) -> None:
        self.assertDiff(
            _response(_obj(user=_obj(id=STR))), _response(_obj(user=_obj(id=STR, nick=STR))),
            [(OK, "user.nick", "optional_field_added", False)],
        )

    def test_ref_and_inline_schemas_are_equivalent(self) -> None:
        ref = {"$ref": "#/components/schemas/User"}
        self.assertDiff(_response(_obj(id=STR)), _response(ref, User=_obj(id=STR)), [])
        self.assertDiff(
            _response(_obj(id=STR)), _response(ref, User=_obj()), [(OK, "id", "field_removed", True)]
        )

    def test_all_of_branches_are_merged(self) -> None:
        split = {"allOf": [{"$ref": "#/components/schemas/Id"}, _obj(["name"], name=STR)]}
        flat = _obj(["name"], id=STR, name=STR)
        self.assertDiff(_request(flat), _request(split, Id=_obj(id=STR)), [])
        self.assertDiff(
            _request(flat), _request(split, Id=_obj(["id"], id=STR)),
            [(BODY, "id", "field_became_required", True)],
        )

    def test_recursive_schema(self) -> None:
        ref = {"$ref": "#/components/schemas/Node"}
        self.assertDiff(
            _response(ref, Node=_obj(value=STR, next=ref)), _response(ref, Node=_obj(next=ref)),
            [(OK, "value", "field_removed", True)],
        )

    def test_densely_cross_referenced_schemas(self) -> None:
        # Walking every route through these schemas would never finish.
        names = [f"S{index}" for index in range(20)]
        links = {name: {"$ref": f"#/components/schemas/{name}"} for name in names}
        spec = _response(links["S0"], **{name: _obj(**links) for name in names})
        self.assertDiff(spec, copy.deepcopy(spec), [])

    def test_incompatible_type_stops_the_descent(self) -> None:
        self.assertDiff(
            _response(_obj(user=_obj(id=STR))), _response(_obj(user=STR)),
            [(OK, "user", "type_changed", True)],
        )


class TestReport(_DiffTestCase):
    def test_identical_and_empty_documents(self) -> None:
        self.assertDiff({}, {}, [])
        spec = _request(_obj(["a"], a=STR))
        self.assertDiff(spec, copy.deepcopy(spec), [])

    def test_order_does_not_depend_on_document_order(self) -> None:
        parameters = [{"name": name, "in": "query", "required": True} for name in "zab"]
        candidate = {"/b": {"get": {"parameters": parameters}}, "/a": {"put": {}, "get": {}}}
        reordered = {
            "/a": {"get": {}, "put": {}}, "/b": {"get": {"parameters": parameters[::-1]}}
        }
        base = {"/b": {"get": {}}, "/c": {"get": {}}}
        report = diff_openapi_specs(_spec(base), _spec(candidate))
        self.assertEqual([(c.path, c.method, c.location) for c in report.changes], [
            ("/a", "get", ""),
            ("/a", "put", ""),
            ("/b", "get", "parameters.query.a"),
            ("/b", "get", "parameters.query.b"),
            ("/b", "get", "parameters.query.z"),
            ("/c", "get", ""),
        ])
        self.assertEqual(diff_openapi_specs(_spec(base), _spec(reordered)), report)

    def test_to_dict_is_json_serialisable(self) -> None:
        report = diff_openapi_specs(_spec({"/a": {"get": {}}}), _spec({}))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(json.loads(json.dumps(report.to_dict())), {
            "has_breaking_changes": True,
            "changes": [{
                "path": "/a", "method": "get", "location": "", "field": "",
                "kind": "endpoint_removed", "breaking": True,
                "message": "GET /a: endpoint was removed",
            }],
        })

    def test_inputs_are_not_mutated(self) -> None:
        base, candidate = _request(_obj(a=STR)), _request(_obj(["b"], b=STR))
        copies = copy.deepcopy((base, candidate))
        diff_openapi_specs(base, candidate)
        self.assertEqual((base, candidate), copies)

    def test_invalid_documents(self) -> None:
        for base, candidate in (([], {}), ({}, None)):
            with self.assertRaises(TypeError):
                diff_openapi_specs(base, candidate)
        loop = {"$ref": "#/components/schemas/Loop"}
        for bad in (
            {"paths": []},
            {"paths": {"/a": "nope"}},
            _params({"name": "x"}),
            _response({"$ref": "#/components/schemas/Missing"}),
            _response({"$ref": "other.json#/User"}),
            _response(loop, Loop=loop),
            _response({"type": "object", "required": True}),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                diff_openapi_specs(_response({}), bad)


if __name__ == "__main__":
    unittest.main()
