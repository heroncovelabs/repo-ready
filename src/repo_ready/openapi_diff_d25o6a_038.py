"""Compare two OpenAPI 3.x documents and classify the API changes.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base
and a candidate document and returns an :class:`OpenApiDiffReport` holding
one :class:`ApiChange` per difference.  Each change is either breaking or
non-breaking; :attr:`OpenApiDiffReport.has_breaking_changes` is the gate
verdict.

Compared, per path and HTTP method:

- paths and methods added or removed;
- operation parameters (``in`` + ``name``, path-level parameters overridden
  by operation-level ones), their ``required`` flag, their ``schema``;
- the request body: its presence, its ``required`` flag and the schema of
  each media type declared on both sides;
- response status codes, and the schema of each media type declared on
  both sides.

Schemas are compared recursively through ``properties`` (the request-side
field or response-side property) and ``items``, so nested objects and arrays
are diffed too.  Local ``$ref`` pointers (``#/...``) are resolved; other
references raise :class:`ValueError`.  Media types present on only one side
are not compared.

Classification (``breaking`` is true for the first group):

- Endpoints: ``path_removed``, ``method_removed``, ``status_removed``,
  ``required_parameter_added``, ``parameter_became_required``,
  ``request_body_required_added``, ``request_body_became_required``.
- Request fields: ``request_field_required_added``,
  ``request_field_became_required``.
- Response properties: ``response_property_removed``,
  ``response_property_became_optional``.
- Schema values, on either side: ``type_changed``, ``enum_added`` (a schema
  with no ``enum`` gains one), ``enum_narrowed`` (a value is dropped from an
  ``enum``).

Non-breaking: ``path_added``, ``method_added``, ``status_added``,
``parameter_added``, ``parameter_removed``, ``parameter_became_optional``,
``request_body_added``, ``request_body_removed``,
``request_body_became_optional``, ``request_field_added``,
``request_field_removed``, ``request_field_became_optional``,
``response_property_added``, ``response_property_became_required``,
``enum_extended`` (a value is added to an ``enum``) and ``enum_removed``
(the ``enum`` constraint is dropped).

Changes are sorted by path, method (in :data:`HTTP_METHODS` order), location,
name, kind and message, so the report depends only on the documents'
contents, not on key order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "ApiChange",
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "NON_BREAKING_KINDS",
    "OpenApiDiffReport",
    "diff_openapi",
    "has_breaking_changes",
]

#: Keys of an OpenAPI path item that declare operations, in report order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "method_removed",
        "status_removed",
        "required_parameter_added",
        "parameter_became_required",
        "request_body_required_added",
        "request_body_became_required",
        "request_field_required_added",
        "request_field_became_required",
        "response_property_removed",
        "response_property_became_optional",
        "type_changed",
        "enum_added",
        "enum_narrowed",
    }
)

#: Change kinds that keep existing clients working.
NON_BREAKING_KINDS = frozenset(
    {
        "path_added",
        "method_added",
        "status_added",
        "parameter_added",
        "parameter_removed",
        "parameter_became_optional",
        "request_body_added",
        "request_body_removed",
        "request_body_became_optional",
        "request_field_added",
        "request_field_removed",
        "request_field_became_optional",
        "response_property_added",
        "response_property_became_required",
        "enum_extended",
        "enum_removed",
    }
)

_MAX_REF_HOPS = 32


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and the candidate document.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` is ``"path"``, ``"requestBody"``, ``"response:<status>"`` or
    the parameter's ``in`` value; ``None`` for path and method changes.
    ``name`` is the parameter name, the dotted field path inside a schema
    (``[]`` marks array items, an empty string is the schema root), or the
    status code for ``status_*`` changes.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    name: str | None
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def sort_key(self) -> tuple:
        return (
            self.path,
            _METHOD_ORDER.get(self.method or "", -1),
            self.location or "",
            self.name or "",
            self.kind,
            self.message,
        )


@dataclass(frozen=True)
class OpenApiDiffReport:
    """Sorted change records plus the gate verdict."""

    changes: tuple[ApiChange, ...]

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def non_breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if not change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare two OpenAPI documents given as mappings (e.g. ``json.load``)."""
    if not isinstance(base, Mapping) or not isinstance(candidate, Mapping):
        raise TypeError("OpenAPI documents must be mappings")
    differ = _Differ(base, candidate)
    differ.run()
    changes = tuple(sorted(differ.changes, key=ApiChange.sort_key))
    return OpenApiDiffReport(changes=changes)


def has_breaking_changes(base: Mapping, candidate: Mapping) -> bool:
    """Return the gate verdict: true when the candidate breaks the base."""
    return diff_openapi(base, candidate).has_breaking_changes


def _schema_key(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _join(prefix: str, segment: str) -> str:
    if segment == "[]":
        return prefix + "[]"
    return f"{prefix}.{segment}" if prefix else segment


def _resolve(document: Mapping, node: object) -> object:
    hops = 0
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref {ref!r}; only local '#/' refs are resolved")
        target: object = document
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, Mapping) or part not in target:
                raise ValueError(f"unresolvable $ref {ref!r}")
            target = target[part]
        node = target
        hops += 1
        if hops > _MAX_REF_HOPS:
            raise ValueError(f"$ref chain too long at {ref!r}")
    return node


def _as_mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _as_names(value: object) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {item for item in value if isinstance(item, str)}


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def _add(
        self,
        kind: str,
        path: str,
        method: str | None,
        location: str | None,
        name: str | None,
        message: str,
    ) -> None:
        if kind in BREAKING_KINDS:
            breaking = True
        elif kind in NON_BREAKING_KINDS:
            breaking = False
        else:  # pragma: no cover - guards against typos in this module
            raise AssertionError(f"unclassified change kind {kind!r}")
        self.changes.append(
            ApiChange(kind, breaking, path, method, location, name, message)
        )

    # -- documents -------------------------------------------------------

    def run(self) -> None:
        base_paths = _as_mapping(self.base.get("paths"))
        cand_paths = _as_mapping(self.candidate.get("paths"))
        for path in sorted(set(base_paths) | set(cand_paths)):
            if path not in cand_paths:
                self._add("path_removed", path, None, "path", None,
                          f"path {path} was removed")
                continue
            if path not in base_paths:
                self._add("path_added", path, None, "path", None,
                          f"path {path} was added")
                continue
            base_item = _resolve(self.base, base_paths[path])
            cand_item = _resolve(self.candidate, cand_paths[path])
            base_item = _as_mapping(base_item)
            cand_item = _as_mapping(cand_item)
            for method in HTTP_METHODS:
                in_base = method in base_item
                in_cand = method in cand_item
                if in_base and not in_cand:
                    self._add("method_removed", path, method, "path", None,
                              f"{method.upper()} {path} was removed")
                elif in_cand and not in_base:
                    self._add("method_added", path, method, "path", None,
                              f"{method.upper()} {path} was added")
                elif in_base and in_cand:
                    self._operation(
                        path,
                        method,
                        _as_mapping(_resolve(self.base, base_item[method])),
                        _as_mapping(_resolve(self.candidate, cand_item[method])),
                        base_item.get("parameters"),
                        cand_item.get("parameters"),
                    )

    # -- operations ------------------------------------------------------

    def _parameters(self, document: Mapping, path_level: object,
                    operation: Mapping) -> dict[tuple[str, str], Mapping]:
        found: dict[tuple[str, str], Mapping] = {}
        for source in (path_level, operation.get("parameters")):
            if not isinstance(source, list):
                continue
            for entry in source:
                parameter = _as_mapping(_resolve(document, entry))
                location, name = parameter.get("in"), parameter.get("name")
                if isinstance(location, str) and isinstance(name, str):
                    found[(location, name)] = parameter
        return found

    def _operation(self, path: str, method: str, base_op: Mapping, cand_op: Mapping,
                   base_path_params: object, cand_path_params: object) -> None:
        base_params = self._parameters(self.base, base_path_params, base_op)
        cand_params = self._parameters(self.candidate, cand_path_params, cand_op)
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            if key not in cand_params:
                self._add("parameter_removed", path, method, location, name,
                          f"{method.upper()} {path} parameter {name!r} ({location}) was removed")
                continue
            cand_param = cand_params[key]
            if key not in base_params:
                if _is_required(cand_param):
                    self._add("required_parameter_added", path, method, location, name,
                              f"{method.upper()} {path} requires new parameter {name!r} ({location})")
                else:
                    self._add("parameter_added", path, method, location, name,
                              f"{method.upper()} {path} adds optional parameter {name!r} ({location})")
                continue
            base_param = base_params[key]
            was, now = _is_required(base_param), _is_required(cand_param)
            if not was and now:
                self._add("parameter_became_required", path, method, location, name,
                          f"{method.upper()} {path} parameter {name!r} ({location}) became required")
            elif was and not now:
                self._add("parameter_became_optional", path, method, location, name,
                          f"{method.upper()} {path} parameter {name!r} ({location}) became optional")
            self._schema(
                base_param.get("schema"), cand_param.get("schema"),
                path=path, method=method, location=location, name=name,
                side="request", stack=frozenset(),
            )
        self._request_body(path, method, base_op, cand_op)
        self._responses(path, method, base_op, cand_op)

    def _request_body(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_body = _as_mapping(_resolve(self.base, base_op.get("requestBody")))
        cand_body = _as_mapping(_resolve(self.candidate, cand_op.get("requestBody")))
        has_base = "requestBody" in base_op
        has_cand = "requestBody" in cand_op
        prefix = f"{method.upper()} {path} request body"
        if has_base and not has_cand:
            self._add("request_body_removed", path, method, "requestBody", "",
                      f"{prefix} was removed")
            return
        if has_cand and not has_base:
            if cand_body.get("required") is True:
                self._add("request_body_required_added", path, method, "requestBody", "",
                          f"{prefix} was added as required")
            else:
                self._add("request_body_added", path, method, "requestBody", "",
                          f"{prefix} was added")
            return
        if not has_base:
            return
        was, now = base_body.get("required") is True, cand_body.get("required") is True
        if not was and now:
            self._add("request_body_became_required", path, method, "requestBody", "",
                      f"{prefix} became required")
        elif was and not now:
            self._add("request_body_became_optional", path, method, "requestBody", "",
                      f"{prefix} became optional")
        self._media_schemas(base_body, cand_body, path, method, "requestBody", "request")

    def _responses(self, path: str, method: str, base_op: Mapping, cand_op: Mapping) -> None:
        base_responses = _as_mapping(base_op.get("responses"))
        cand_responses = _as_mapping(cand_op.get("responses"))
        for status in sorted(set(base_responses) | set(cand_responses), key=str):
            status_text = str(status)
            location = f"response:{status_text}"
            if status not in cand_responses:
                self._add("status_removed", path, method, "response", status_text,
                          f"{method.upper()} {path} no longer returns {status_text}")
                continue
            if status not in base_responses:
                self._add("status_added", path, method, "response", status_text,
                          f"{method.upper()} {path} adds response {status_text}")
                continue
            self._media_schemas(
                _as_mapping(_resolve(self.base, base_responses[status])),
                _as_mapping(_resolve(self.candidate, cand_responses[status])),
                path, method, location, "response",
            )

    def _media_schemas(self, base_owner: Mapping, cand_owner: Mapping, path: str,
                       method: str, location: str, side: str) -> None:
        base_content = _as_mapping(_resolve(self.base, base_owner.get("content")))
        cand_content = _as_mapping(_resolve(self.candidate, cand_owner.get("content")))
        for media in sorted(set(base_content) & set(cand_content)):
            base_media = _as_mapping(_resolve(self.base, base_content[media]))
            cand_media = _as_mapping(_resolve(self.candidate, cand_content[media]))
            self._schema(
                base_media.get("schema"), cand_media.get("schema"),
                path=path, method=method, location=location, name="",
                side=side, stack=frozenset(),
            )

    # -- schemas ---------------------------------------------------------

    def _schema(self, base_node: object, cand_node: object, *, path: str,
                method: str | None, location: str, name: str, side: str,
                stack: frozenset) -> None:
        base = _resolve(self.base, base_node)
        cand = _resolve(self.candidate, cand_node)
        if not isinstance(base, Mapping) or not isinstance(cand, Mapping):
            return
        pair = (id(base), id(cand))
        if pair in stack:  # recursive schema already being compared
            return
        stack = stack | {pair}
        where = f"{method.upper() if method else ''} {path} {location}".strip()
        label = f"{where} {name!r}" if name else where

        base_type, cand_type = base.get("type"), cand.get("type")
        if base_type is not None and cand_type is not None and \
                _schema_key(base_type) != _schema_key(cand_type):
            self._add("type_changed", path, method, location, name,
                      f"{label} type changed from {base_type!r} to {cand_type!r}")

        self._enum(base, cand, path, method, location, name, label)

        base_props = _as_mapping(base.get("properties"))
        cand_props = _as_mapping(cand.get("properties"))
        base_req = _as_names(base.get("required"))
        cand_req = _as_names(cand.get("required"))
        for field in sorted(set(base_props) | set(cand_props)):
            field_name = _join(name, field)
            field_label = f"{where} {field_name!r}"
            if field not in cand_props:
                if side == "request":
                    self._add("request_field_removed", path, method, location, field_name,
                              f"{field_label} was removed")
                else:
                    self._add("response_property_removed", path, method, location, field_name,
                              f"{field_label} was removed from the response")
                continue
            if field not in base_props:
                if side == "request":
                    if field in cand_req:
                        self._add("request_field_required_added", path, method, location,
                                  field_name, f"{field_label} was added as required")
                    else:
                        self._add("request_field_added", path, method, location, field_name,
                                  f"{field_label} was added as optional")
                else:
                    self._add("response_property_added", path, method, location, field_name,
                              f"{field_label} was added to the response")
                continue
            was, now = field in base_req, field in cand_req
            if side == "request":
                if not was and now:
                    self._add("request_field_became_required", path, method, location,
                              field_name, f"{field_label} became required")
                elif was and not now:
                    self._add("request_field_became_optional", path, method, location,
                              field_name, f"{field_label} became optional")
            else:
                if was and not now:
                    self._add("response_property_became_optional", path, method, location,
                              field_name, f"{field_label} is no longer always returned")
                elif not was and now:
                    self._add("response_property_became_required", path, method, location,
                              field_name, f"{field_label} is always returned now")
            self._schema(base_props[field], cand_props[field], path=path, method=method,
                         location=location, name=field_name, side=side, stack=stack)

        base_items, cand_items = base.get("items"), cand.get("items")
        if isinstance(base_items, Mapping) and isinstance(cand_items, Mapping):
            self._schema(base_items, cand_items, path=path, method=method,
                         location=location, name=_join(name, "[]"), side=side, stack=stack)

    def _enum(self, base: Mapping, cand: Mapping, path: str, method: str | None,
              location: str, name: str, label: str) -> None:
        base_enum, cand_enum = base.get("enum"), cand.get("enum")
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self._add("enum_added", path, method, location, name,
                      f"{label} now accepts only an enum of values")
            return
        if cand_enum is None:
            self._add("enum_removed", path, method, location, name,
                      f"{label} no longer has an enum")
            return
        base_keys = {_schema_key(value) for value in base_enum}
        cand_keys = {_schema_key(value) for value in cand_enum}
        removed = sorted(base_keys - cand_keys)
        added = sorted(cand_keys - base_keys)
        if removed:
            self._add("enum_narrowed", path, method, location, name,
                      f"{label} enum lost values {', '.join(removed)}")
        if added:
            self._add("enum_extended", path, method, location, name,
                      f"{label} enum gained values {', '.join(added)}")
