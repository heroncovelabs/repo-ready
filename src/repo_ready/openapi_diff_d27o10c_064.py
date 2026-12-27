"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes a base and a candidate
document (mappings, or their JSON text) and returns an
:class:`OpenApiDiffReport`.  The report holds one :class:`ChangeRecord` per
difference in this OpenAPI subset:

* paths and HTTP methods (operations);
* parameters, merged from path-level and operation-level ``parameters``
  and identified by ``(in, name)``;
* the operation ``requestBody`` and the schema fields of its media types;
* response status codes and the schema properties of their media types;
* ``type`` and ``enum`` of parameter and property schemas, recursively
  through ``properties`` and ``items``.

Classification (``breaking`` is True for the first group of each pair):

==========================================  ==================================
Breaking                                    Non-breaking
==========================================  ==================================
``path_removed``, ``operation_removed``     ``path_added``, ``operation_added``
``response_removed``                        ``response_added``
``required_parameter_added`` (new required  ``parameter_added`` (new optional),
or optional made required)                  ``parameter_removed``,
                                            ``parameter_optional``
``request_body_required`` (new required     ``request_body_added`` (optional),
body or optional body made required)        ``request_body_removed``,
                                            ``request_body_optional``
``required_field_added`` (new required      ``field_added``, ``field_removed``,
request field or optional made required)    ``field_optional``
``response_property_removed``,              ``response_property_added``,
``response_property_optional``              ``response_property_required``
``type_changed``                            ``enum_widened``
``enum_narrowed`` (values removed, or an
enum added where there was none)
==========================================  ==================================

``type_changed`` and ``enum_narrowed`` are breaking in request and response
schemas alike.  ``enum_widened`` covers a new enum value and the removal of
an enum altogether.  A parameter or request field whose ``enum`` is added
where there was none is therefore breaking.

Local ``$ref`` pointers (``#/...``) are resolved in each document.  Recursive
a pair of nodes already on the comparison stack is not entered again, so
cycles terminate.  Records are
sorted by path, method (in :data:`HTTP_METHODS` order), subject, kind and
message, so the output depends only on the documents' contents.

Not compared: media types that exist on only one side of a request body or
response, ``allOf``/``oneOf``/``anyOf``, ``additionalProperties`` and
``components`` other than as ``$ref`` targets.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Kinds whose records are breaking.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "response_removed",
        "required_parameter_added",
        "request_body_required",
        "required_field_added",
        "response_property_removed",
        "response_property_optional",
        "type_changed",
        "enum_narrowed",
    }
)

#: Kinds whose records are non-breaking.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "operation_added",
        "response_added",
        "parameter_added",
        "parameter_removed",
        "parameter_optional",
        "request_body_added",
        "request_body_removed",
        "request_body_optional",
        "field_added",
        "field_removed",
        "field_optional",
        "response_property_added",
        "response_property_required",
        "enum_widened",
    }
)

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_RANK = {method: index for index, method in enumerate(HTTP_METHODS)}
_REF_HOP_LIMIT = 32


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and the candidate document.

    ``method`` is ``None`` for path-level changes.  ``subject`` names what
    changed, for example ``"parameter query limit"``, ``"request body"``,
    ``"response 200 field address.zip"`` or ``""`` for a path or operation.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    subject: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted change records and the gate verdict derived from them."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and return the classified changes.

    Each argument is an OpenAPI document as a mapping, or as JSON text.
    Raises ``ValueError`` if a document is not a JSON object or its ``paths``
    is not a mapping.
    """
    base_doc = _load(base, "base")
    candidate_doc = _load(candidate, "candidate")
    differ = _Differ(base_doc, candidate_doc)
    differ.compare_paths()
    changes = tuple(sorted(differ.changes, key=_sort_key))
    return OpenApiDiffReport(changes=changes)


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} document is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise ValueError(f"{label} document must be a JSON object")
    paths = document.get("paths", {})
    if not isinstance(paths, Mapping):
        raise ValueError(f"{label} document 'paths' must be an object")
    return document


def _sort_key(change: ChangeRecord) -> tuple:
    method_rank = -1 if change.method is None else _METHOD_RANK.get(change.method, len(HTTP_METHODS))
    return (change.path, method_rank, change.method or "", change.subject, change.kind, change.message)


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers in ``document`` until a non-reference."""
    for _ in range(_REF_HOP_LIMIT):
        if not isinstance(node, Mapping) or not isinstance(node.get("$ref"), str):
            return node
        ref = node["$ref"]
        if not ref.startswith("#/"):
            return node
        target: object = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
    return node


def _as_mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _required_names(schema: Mapping) -> set[str]:
    required = schema.get("required")
    if not isinstance(required, list):
        return set()
    return {name for name in required if isinstance(name, str)}


def _enum_values(schema: Mapping) -> list | None:
    values = schema.get("enum")
    return list(values) if isinstance(values, list) else None


def _contains(values: list, value: object) -> bool:
    return any(value == item for item in values)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        # Pairs of schema nodes currently being compared, to stop on cycles.
        self._active_schemas: set[tuple[int, int]] = set()

    def _add(
        self,
        kind: str,
        path: str,
        method: str | None,
        subject: str,
        message: str,
    ) -> None:
        if kind in BREAKING_KINDS:
            breaking = True
        elif kind in NON_BREAKING_KINDS:
            breaking = False
        else:  # pragma: no cover - guards against a missing classification
            raise ValueError(f"unclassified change kind: {kind}")
        self.changes.append(ChangeRecord(kind, breaking, path, method, subject, message))

    # Paths and operations -------------------------------------------------

    def compare_paths(self) -> None:
        base_paths = _as_mapping(self.base.get("paths"))
        candidate_paths = _as_mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(candidate_paths)):
            if path not in candidate_paths:
                self._add("path_removed", path, None, "", f"path {path} was removed")
                continue
            if path not in base_paths:
                self._add("path_added", path, None, "", f"path {path} was added")
                continue
            self._compare_path_item(
                path,
                _as_mapping(_resolve(self.base, base_paths[path])),
                _as_mapping(_resolve(self.candidate, candidate_paths[path])),
            )

    def _compare_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        for method in HTTP_METHODS:
            in_base = method in base_item
            in_candidate = method in cand_item
            if in_base and not in_candidate:
                self._add(
                    "operation_removed", path, method, "",
                    f"{method.upper()} {path} was removed",
                )
            elif in_candidate and not in_base:
                self._add(
                    "operation_added", path, method, "",
                    f"{method.upper()} {path} was added",
                )
            elif in_base and in_candidate:
                self._compare_operation(
                    path,
                    method,
                    _as_mapping(_resolve(self.base, base_item[method])),
                    _as_mapping(_resolve(self.candidate, cand_item[method])),
                    _as_mapping(_resolve(self.base, base_item)),
                    _as_mapping(_resolve(self.candidate, cand_item)),
                )

    def _compare_operation(
        self,
        path: str,
        method: str,
        base_op: Mapping,
        cand_op: Mapping,
        base_item: Mapping,
        cand_item: Mapping,
    ) -> None:
        self._compare_parameters(
            path, method,
            self._effective_parameters(self.base, base_item, base_op),
            self._effective_parameters(self.candidate, cand_item, cand_op),
        )
        self._compare_request_body(path, method, base_op, cand_op)
        self._compare_responses(path, method, base_op, cand_op)

    # Parameters -----------------------------------------------------------

    @staticmethod
    def _effective_parameters(document: Mapping, item: Mapping, operation: Mapping) -> dict:
        """Return ``{(in, name): parameter}`` with operation overrides applied."""
        merged: dict[tuple[str, str], Mapping] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if not isinstance(source, list):
                continue
            for entry in source:
                parameter = _as_mapping(_resolve(document, entry))
                name = parameter.get("name")
                location = parameter.get("in")
                if isinstance(name, str) and isinstance(location, str):
                    merged[(location, name)] = parameter
        return merged

    def _compare_parameters(self, path: str, method: str, base: dict, candidate: dict) -> None:
        for key in sorted(set(base) | set(candidate)):
            location, name = key
            subject = f"parameter {location} {name}"
            if key not in candidate:
                self._add("parameter_removed", path, method, subject, f"{subject} was removed")
                continue
            if key not in base:
                if _is_required(candidate[key]):
                    self._add(
                        "required_parameter_added", path, method, subject,
                        f"{subject} was added as required",
                    )
                else:
                    self._add("parameter_added", path, method, subject, f"{subject} was added")
                continue
            base_required = _is_required(base[key])
            cand_required = _is_required(candidate[key])
            if cand_required and not base_required:
                self._add(
                    "required_parameter_added", path, method, subject,
                    f"{subject} became required",
                )
            elif base_required and not cand_required:
                self._add(
                    "parameter_optional", path, method, subject,
                    f"{subject} became optional",
                )
            self._compare_schema(
                path, method, subject,
                _as_mapping(_resolve(self.base, base[key].get("schema"))),
                _as_mapping(_resolve(self.candidate, candidate[key].get("schema"))),
                "request",
                "",
            )

    # Request body ---------------------------------------------------------

    def _compare_request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        subject = "request body"
        base_body = _resolve(self.base, base_op.get("requestBody"))
        cand_body = _resolve(self.candidate, cand_op.get("requestBody"))
        has_base = isinstance(base_body, Mapping)
        has_cand = isinstance(cand_body, Mapping)
        if has_base and not has_cand:
            self._add("request_body_removed", path, method, subject, "request body was removed")
            return
        if has_cand and not has_base:
            if _is_required(cand_body):
                self._add("request_body_required", path, method, subject, "request body was added as required")
            else:
                self._add("request_body_added", path, method, subject, "request body was added")
            return
        if not has_base:
            return
        base_required = _is_required(base_body)
        cand_required = _is_required(cand_body)
        if cand_required and not base_required:
            self._add("request_body_required", path, method, subject, "request body became required")
        elif base_required and not cand_required:
            self._add("request_body_optional", path, method, subject, "request body became optional")
        self._compare_media_types(path, method, subject, base_body, cand_body, "request")

    # Responses ------------------------------------------------------------

    def _compare_responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = _as_mapping(base_op.get("responses"))
        cand_responses = _as_mapping(cand_op.get("responses"))
        for status in sorted(set(base_responses) | set(cand_responses), key=str):
            subject = f"response {status}"
            if status not in cand_responses:
                self._add("response_removed", path, method, subject, f"response {status} was removed")
                continue
            if status not in base_responses:
                self._add("response_added", path, method, subject, f"response {status} was added")
                continue
            self._compare_media_types(
                path, method, subject,
                _resolve(self.base, base_responses[status]),
                _resolve(self.candidate, cand_responses[status]),
                "response",
            )

    # Schemas --------------------------------------------------------------

    def _compare_media_types(
        self,
        path: str,
        method: str,
        subject: str,
        base_owner: object,
        cand_owner: object,
        direction: str,
    ) -> None:
        base_content = _as_mapping(_as_mapping(base_owner).get("content"))
        cand_content = _as_mapping(_as_mapping(cand_owner).get("content"))
        for media_type in sorted(set(base_content) & set(cand_content)):
            self._compare_schema(
                path, method, subject,
                _as_mapping(_resolve(self.base, _as_mapping(base_content[media_type]).get("schema"))),
                _as_mapping(_resolve(self.candidate, _as_mapping(cand_content[media_type]).get("schema"))),
                direction,
                "",
            )

    def _compare_schema(
        self,
        path: str,
        method: str | None,
        subject: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
        field: str,
    ) -> None:
        """Compare two schema nodes; ``field`` is the dotted location inside the body."""
        if not base or not cand:
            return
        key = (id(base), id(cand))
        if key in self._active_schemas:
            return
        self._active_schemas.add(key)
        try:
            self._compare_schema_node(path, method, subject, base, cand, direction, field)
        finally:
            self._active_schemas.discard(key)

    def _compare_schema_node(
        self,
        path: str,
        method: str | None,
        subject: str,
        base: Mapping,
        cand: Mapping,
        direction: str,
        field: str,
    ) -> None:
        where = subject + (f" field {field}" if field else "")
        base_type = base.get("type")
        cand_type = cand.get("type")
        if base_type is not None and cand_type is not None and base_type != cand_type:
            self._add(
                "type_changed", path, method, where,
                f"{where} changed type from {base_type} to {cand_type}",
            )
        self._compare_enum(path, method, where, base, cand)

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_required = _required_names(base)
        cand_required = _required_names(cand)
        for name in sorted(set(base_props) | set(cand_props)):
            child_field = f"{field}.{name}" if field else name
            child_where = f"{subject} field {child_field}"
            if name not in cand_props:
                if direction == "request":
                    self._add("field_removed", path, method, child_where, f"{child_where} was removed")
                else:
                    self._add(
                        "response_property_removed", path, method, child_where,
                        f"{child_where} was removed from the response",
                    )
                continue
            if name not in base_props:
                if direction == "request":
                    if name in cand_required:
                        self._add(
                            "required_field_added", path, method, child_where,
                            f"{child_where} was added as required",
                        )
                    else:
                        self._add("field_added", path, method, child_where, f"{child_where} was added")
                else:
                    self._add(
                        "response_property_added", path, method, child_where,
                        f"{child_where} was added to the response",
                    )
                continue
            self._compare_required_transition(
                path, method, child_where, name, base_required, cand_required, direction,
            )
            self._compare_schema(
                path, method, subject,
                _as_mapping(_resolve(self.base, base_props[name])),
                _as_mapping(_resolve(self.candidate, cand_props[name])),
                direction,
                child_field,
            )

        base_items = _as_mapping(_resolve(self.base, base.get("items")))
        cand_items = _as_mapping(_resolve(self.candidate, cand.get("items")))
        if base_items and cand_items:
            self._compare_schema(
                path, method, subject, base_items, cand_items, direction,
                f"{field}[]" if field else "[]",
            )

    def _compare_required_transition(
        self,
        path: str,
        method: str | None,
        where: str,
        name: str,
        base_required: set[str],
        cand_required: set[str],
        direction: str,
    ) -> None:
        was_required = name in base_required
        is_required = name in cand_required
        if is_required and not was_required:
            if direction == "request":
                self._add("required_field_added", path, method, where, f"{where} became required")
            else:
                self._add("response_property_required", path, method, where, f"{where} became required in the response")
        elif was_required and not is_required:
            if direction == "request":
                self._add("field_optional", path, method, where, f"{where} became optional")
            else:
                self._add(
                    "response_property_optional", path, method, where,
                    f"{where} became optional in the response",
                )

    def _compare_enum(self, path: str, method: str | None, where: str, base: Mapping, cand: Mapping) -> None:
        base_enum = _enum_values(base)
        cand_enum = _enum_values(cand)
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self._add("enum_narrowed", path, method, where, f"{where} gained an enum")
            return
        if cand_enum is None:
            self._add("enum_widened", path, method, where, f"{where} lost its enum")
            return
        removed = [value for value in base_enum if not _contains(cand_enum, value)]
        added = [value for value in cand_enum if not _contains(base_enum, value)]
        if removed:
            self._add(
                "enum_narrowed", path, method, where,
                f"{where} enum lost values {json.dumps(removed, sort_keys=True)}",
            )
        if added:
            self._add(
                "enum_widened", path, method, where,
                f"{where} enum gained values {json.dumps(added, sort_keys=True)}",
            )


def _is_required(node: Mapping) -> bool:
    if not isinstance(node, Mapping):
        return False
    if node.get("in") == "path":
        return True
    return node.get("required") is True
