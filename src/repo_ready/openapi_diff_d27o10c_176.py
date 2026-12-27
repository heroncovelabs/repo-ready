"""Compare two OpenAPI 3.x documents and classify every change as breaking or not.

Pure standard library.  :func:`compare_openapi` takes the base and candidate
documents (mappings, or the JSON text itself) and returns an
:class:`OpenApiDiffReport`.  The report holds one :class:`ChangeRecord` per
difference, sorted deterministically, and :attr:`OpenApiDiffReport.has_breaking_changes`
is the gate verdict.

Covered subset of OpenAPI 3: ``paths``, HTTP operations, parameters, request
bodies, responses (by status code), and the schema keywords ``type``,
``enum``, ``properties``, ``required`` and ``items``.  Local ``$ref`` pointers
are resolved on each side.  Other schema keywords (``allOf``, ``oneOf``,
``additionalProperties`` ...) are not compared.

Classification.  "Request" means data the client sends (parameters and
request bodies); "response" means data the server returns.

- ``path_removed`` breaking; ``path_added`` non-breaking.
- ``operation_removed`` breaking; ``operation_added`` non-breaking.
- ``parameter_removed``, ``parameter_added`` (optional), ``parameter_optional``
  (required -> optional): non-breaking.
- ``parameter_required_added`` (new required parameter) and
  ``parameter_required`` (optional -> required): breaking.
- ``request_body_removed``, ``request_body_added`` (optional),
  ``request_body_became_optional``: non-breaking.
- ``request_body_added`` (required) and ``request_body_became_required``: breaking.
- ``request_media_type_removed`` / ``response_media_type_removed``: breaking;
  the matching ``*_added`` kinds: non-breaking.
- ``response_status_removed``: breaking; ``response_status_added``: non-breaking.
- ``request_field_removed``, ``request_field_added`` (optional),
  ``request_field_optional`` (required -> optional): non-breaking.
- ``request_field_required`` (new required field, or optional -> required): breaking.
- ``response_field_removed``, ``response_field_optional`` (required -> optional):
  breaking.
- ``response_field_added``, ``response_field_required`` (optional -> required):
  non-breaking.
- ``enum_value_removed`` (narrowed): breaking, for requests and responses.
- ``enum_value_added`` (widened) and ``enum_removed`` (constraint dropped):
  non-breaking, for requests and responses.
- ``enum_added`` (constraint added where there was none): breaking, for
  requests and responses.
- ``type_changed`` (any change of ``type``, including added or removed): breaking.

Response media types removed are breaking; added ones are not.  Parameters
are matched by ``(in, name)``; path-level parameters are merged with the
operation's own, which override them.  A parameter is required when its
``required`` is ``true`` or it is a path parameter.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "compare_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is ``None`` for path-level changes.  ``location`` is ``None``
    for path-level and operation-level changes, otherwise one of
    ``parameter:<in>:<name>``, ``request_body`` or ``response:<status>``.
    ``target`` locates a change inside a schema, for example
    ``content[application/json].properties.name``; it is empty otherwise.
    """

    kind: str
    breaking: bool
    path: str
    method: str | None
    location: str | None
    target: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """All changes between two documents, sorted deterministically."""

    changes: tuple[ChangeRecord, ...]

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when at least one change is breaking."""
        return any(change.breaking for change in self.changes)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Side:
    """One document, with its label for error messages and ``$ref`` resolution."""

    def __init__(self, document: Mapping, label: str) -> None:
        self.document = document
        self.label = label

    def resolve(self, node: object) -> tuple[object, str | None]:
        """Follow local ``$ref`` pointers.

        Returns the target node and the outermost ``$ref`` string, or
        ``(None, None)`` for an absent node.
        """
        if node is None:
            return None, None
        first_ref: str | None = None
        seen: set[str] = set()
        while isinstance(node, Mapping) and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#/"):
                raise ValueError(f"{self.label}: only local $ref pointers are supported, got {ref!r}")
            if ref in seen:
                raise ValueError(f"{self.label}: circular $ref {ref!r}")
            seen.add(ref)
            if first_ref is None:
                first_ref = ref
            target: object = self.document
            for token in ref[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if not isinstance(target, Mapping) or token not in target:
                    raise ValueError(f"{self.label}: unresolved $ref {ref!r}")
                target = target[token]
            node = target
        return node, first_ref

    def mapping(self, value: object, what: str) -> Mapping:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"{self.label}: {what} must be an object")
        return value

    def string_list(self, value: object, what: str) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{self.label}: {what} must be an array of strings")
        return value


def _load(document: object, label: str) -> Mapping:
    if isinstance(document, (str, bytes, bytearray)):
        try:
            document = json.loads(document)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(document, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(document).__name__}")
    return document


def _join(target: str, *segments: str) -> str:
    return ".".join(part for part in (target, *segments) if part)


def _show(value: object) -> str:
    return "absent" if value is None else json.dumps(value, sort_keys=True)


def _value_key(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str, str, str]:
    return (
        change.path,
        change.method or "",
        change.location or "",
        change.target,
        change.kind,
        change.message,
    )


class _Differ:
    def __init__(self, base: _Side, candidate: _Side) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def emit(
        self,
        site: tuple[str, str | None, str | None],
        kind: str,
        breaking: bool,
        target: str,
        message: str,
    ) -> None:
        path, method, location = site
        self.changes.append(
            ChangeRecord(
                kind=kind,
                breaking=breaking,
                path=path,
                method=method,
                location=location,
                target=target,
                message=message,
            )
        )

    # -- paths and operations -------------------------------------------

    def compare_paths(self) -> None:
        base_paths = self.base.mapping(self.base.document.get("paths"), "'paths'")
        cand_paths = self.candidate.mapping(self.candidate.document.get("paths"), "'paths'")
        for path in sorted(set(base_paths) | set(cand_paths)):
            site = (path, None, None)
            if path not in cand_paths:
                self.emit(site, "path_removed", True, "", f"path {path} was removed")
                continue
            if path not in base_paths:
                self.emit(site, "path_added", False, "", f"path {path} was added")
                continue
            base_item, _ = self.base.resolve(base_paths[path])
            cand_item, _ = self.candidate.resolve(cand_paths[path])
            base_item = self.base.mapping(base_item, f"path item {path!r}")
            cand_item = self.candidate.mapping(cand_item, f"path item {path!r}")
            self.compare_path_item(path, base_item, cand_item)

    def compare_path_item(self, path: str, base_item: Mapping, cand_item: Mapping) -> None:
        base_ops = [m for m in HTTP_METHODS if m in base_item]
        cand_ops = [m for m in HTTP_METHODS if m in cand_item]
        for method in sorted(set(base_ops) | set(cand_ops)):
            site = (path, method, None)
            if method not in cand_item:
                self.emit(site, "operation_removed", True, "", f"{method.upper()} {path} was removed")
            elif method not in base_item:
                self.emit(site, "operation_added", False, "", f"{method.upper()} {path} was added")
            else:
                self.compare_operation(
                    path,
                    method,
                    self.base.mapping(base_item[method], f"operation {method}"),
                    self.candidate.mapping(cand_item[method], f"operation {method}"),
                    self.base.mapping(base_item, "path item"),
                    self.candidate.mapping(cand_item, "path item"),
                )

    def compare_operation(
        self,
        path: str,
        method: str,
        base_op: Mapping,
        cand_op: Mapping,
        base_item: Mapping,
        cand_item: Mapping,
    ) -> None:
        self.compare_parameters(path, method, base_item, base_op, cand_item, cand_op)
        self.compare_request_body(path, method, base_op, cand_op)
        self.compare_responses(path, method, base_op, cand_op)

    # -- parameters -----------------------------------------------------

    def _parameters(
        self, side: _Side, item: Mapping, operation: Mapping, method: str
    ) -> dict[tuple[str, str], tuple[bool, object]]:
        """Map ``(in, name)`` to ``(required, schema)``; operation overrides path level."""
        result: dict[tuple[str, str], tuple[bool, object]] = {}
        for source in (item.get("parameters"), operation.get("parameters")):
            if source is None:
                continue
            if not isinstance(source, list):
                raise ValueError(f"{side.label}: 'parameters' of {method} must be an array")
            for entry in source:
                parameter, _ = side.resolve(entry)
                parameter = side.mapping(parameter, "parameter")
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{side.label}: parameter needs string 'name' and 'in'")
                required = location == "path" or parameter.get("required") is True
                result[(location, name)] = (required, parameter.get("schema"))
        return result

    def compare_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_op: Mapping,
        cand_item: Mapping,
        cand_op: Mapping,
    ) -> None:
        base_params = self._parameters(self.base, base_item, base_op, method)
        cand_params = self._parameters(self.candidate, cand_item, cand_op, method)
        for key in sorted(set(base_params) | set(cand_params)):
            location, name = key
            site = (path, method, f"parameter:{location}:{name}")
            label = f"parameter {name!r} ({location})"
            if key not in cand_params:
                self.emit(site, "parameter_removed", False, "", f"{label} was removed")
                continue
            cand_required, cand_schema = cand_params[key]
            if key not in base_params:
                if cand_required:
                    self.emit(site, "parameter_required_added", True, "", f"new required {label}")
                else:
                    self.emit(site, "parameter_added", False, "", f"new optional {label}")
                continue
            base_required, base_schema = base_params[key]
            if base_required != cand_required:
                if cand_required:
                    self.emit(site, "parameter_required", True, "", f"{label} became required")
                else:
                    self.emit(site, "parameter_optional", False, "", f"{label} became optional")
            self.walk_schema(site, _REQUEST, "", base_schema, cand_schema)

    # -- request bodies -------------------------------------------------

    def _body(self, side: _Side, operation: Mapping) -> tuple[bool, dict[str, object]] | None:
        body, _ = side.resolve(operation.get("requestBody"))
        if body is None:
            return None
        body = side.mapping(body, "requestBody")
        content = side.mapping(body.get("content"), "requestBody.content")
        media_types = {}
        for media, media_object in content.items():
            media_object = side.mapping(media_object, f"media type {media!r}")
            media_types[media] = media_object.get("schema")
        return body.get("required") is True, media_types

    def compare_request_body(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        site = (path, method, "request_body")
        base_body = self._body(self.base, base_op)
        cand_body = self._body(self.candidate, cand_op)
        if base_body is None and cand_body is None:
            return
        if base_body is None:
            required, _ = cand_body
            if required:
                self.emit(site, "request_body_added", True, "", "new required request body")
            else:
                self.emit(site, "request_body_added", False, "", "new optional request body")
            return
        if cand_body is None:
            self.emit(site, "request_body_removed", False, "", "request body was removed")
            return
        base_required, base_media = base_body
        cand_required, cand_media = cand_body
        if base_required != cand_required:
            if cand_required:
                self.emit(site, "request_body_became_required", True, "", "request body became required")
            else:
                self.emit(site, "request_body_became_optional", False, "", "request body became optional")
        self.compare_media_types(site, _REQUEST, base_media, cand_media)

    def compare_media_types(
        self,
        site: tuple[str, str | None, str | None],
        direction: str,
        base_media: Mapping,
        cand_media: Mapping,
    ) -> None:
        for media in sorted(set(base_media) | set(cand_media)):
            target = f"content[{media}]"
            if media not in cand_media:
                self.emit(
                    site, f"{direction}_media_type_removed", True, target,
                    f"{direction} media type {media} was removed",
                )
            elif media not in base_media:
                self.emit(
                    site, f"{direction}_media_type_added", False, target,
                    f"{direction} media type {media} was added",
                )
            else:
                self.walk_schema(site, direction, target, base_media[media], cand_media[media])

    # -- responses ------------------------------------------------------

    def _responses(self, side: _Side, operation: Mapping) -> dict[str, Mapping]:
        responses = side.mapping(operation.get("responses"), "responses")
        result: dict[str, Mapping] = {}
        for status, response in responses.items():
            response, _ = side.resolve(response)
            response = side.mapping(response, f"response {status!r}")
            content = side.mapping(response.get("content"), f"response {status!r} content")
            media_types = {}
            for media, media_object in content.items():
                media_object = side.mapping(media_object, f"media type {media!r}")
                media_types[media] = media_object.get("schema")
            result[str(status)] = media_types
        return result

    def compare_responses(
        self, path: str, method: str, base_op: Mapping, cand_op: Mapping
    ) -> None:
        base_responses = self._responses(self.base, base_op)
        cand_responses = self._responses(self.candidate, cand_op)
        for status in sorted(set(base_responses) | set(cand_responses)):
            site = (path, method, f"response:{status}")
            if status not in cand_responses:
                self.emit(site, "response_status_removed", True, "", f"response {status} was removed")
            elif status not in base_responses:
                self.emit(site, "response_status_added", False, "", f"response {status} was added")
            else:
                self.compare_media_types(
                    site, _RESPONSE, base_responses[status], cand_responses[status]
                )

    # -- schemas --------------------------------------------------------

    def walk_schema(
        self,
        site: tuple[str, str | None, str | None],
        direction: str,
        target: str,
        base: object,
        cand: object,
        ancestry: frozenset = frozenset(),
    ) -> None:
        """Compare two schema nodes; ``None`` means the schema is absent."""
        base_node, base_ref = self.base.resolve(base)
        cand_node, cand_ref = self.candidate.resolve(cand)
        if base_node is None and cand_node is None:
            return
        if base_ref is not None or cand_ref is not None:
            pair = (base_ref, cand_ref)
            if pair in ancestry:
                return  # recursive schema already being compared
            ancestry = ancestry | {pair}
        base_node = self.base.mapping(base_node, "schema")
        cand_node = self.candidate.mapping(cand_node, "schema")
        where = target or "the schema"

        base_type, cand_type = base_node.get("type"), cand_node.get("type")
        if base_type != cand_type:
            self.emit(
                site, "type_changed", True, target,
                f"type of {where} changed from {_show(base_type)} to {_show(cand_type)}",
            )

        self._compare_enum(site, target, where, base_node.get("enum"), cand_node.get("enum"))

        base_props = self.base.mapping(base_node.get("properties"), "'properties'")
        cand_props = self.candidate.mapping(cand_node.get("properties"), "'properties'")
        base_required = set(self.base.string_list(base_node.get("required"), "'required'"))
        cand_required = set(self.candidate.string_list(cand_node.get("required"), "'required'"))
        for name in sorted(set(base_props) | set(cand_props) | base_required | cand_required):
            field = _join(target, "properties", name)
            in_base, in_cand = name in base_props, name in cand_props
            was, now = name in base_required, name in cand_required
            if in_base and not in_cand:
                if direction == _REQUEST:
                    self.emit(site, "request_field_removed", False, field, f"request field {name!r} was removed")
                else:
                    self.emit(site, "response_field_removed", True, field, f"response field {name!r} was removed")
                continue
            if in_cand and not in_base:
                if direction == _REQUEST and now:
                    self.emit(site, "request_field_required", True, field, f"new required request field {name!r}")
                elif direction == _REQUEST:
                    self.emit(site, "request_field_added", False, field, f"new optional request field {name!r}")
                else:
                    self.emit(site, "response_field_added", False, field, f"new response field {name!r}")
                continue
            if was != now:
                if direction == _REQUEST and now:
                    self.emit(site, "request_field_required", True, field, f"request field {name!r} became required")
                elif direction == _REQUEST:
                    self.emit(site, "request_field_optional", False, field, f"request field {name!r} became optional")
                elif now:
                    self.emit(site, "response_field_required", False, field, f"response field {name!r} became required")
                else:
                    self.emit(site, "response_field_optional", True, field, f"response field {name!r} became optional")
            if in_base and in_cand:
                self.walk_schema(
                    site, direction, field, base_props[name], cand_props[name], ancestry
                )

        if "items" in base_node or "items" in cand_node:
            self.walk_schema(
                site, direction, _join(target, "items"),
                base_node.get("items"), cand_node.get("items"), ancestry,
            )

    def _compare_enum(
        self,
        site: tuple[str, str | None, str | None],
        target: str,
        where: str,
        base_enum: object,
        cand_enum: object,
    ) -> None:
        if base_enum is None and cand_enum is None:
            return
        if base_enum is None:
            self.emit(site, "enum_added", True, target, f"enum added to {where}")
            return
        if cand_enum is None:
            self.emit(site, "enum_removed", False, target, f"enum removed from {where}")
            return
        if not isinstance(base_enum, list) or not isinstance(cand_enum, list):
            raise ValueError("'enum' must be an array")
        base_values = {_value_key(value): value for value in base_enum}
        cand_values = {_value_key(value): value for value in cand_enum}
        for key in sorted(set(base_values) - set(cand_values)):
            self.emit(
                site, "enum_value_removed", True, target,
                f"enum value {key} removed from {where}",
            )
        for key in sorted(set(cand_values) - set(base_values)):
            self.emit(
                site, "enum_value_added", False, target,
                f"enum value {key} added to {where}",
            )


def compare_openapi(base: object, candidate: object) -> OpenApiDiffReport:
    """Compare ``base`` with ``candidate`` and classify every change.

    Both arguments are OpenAPI 3 documents as mappings or JSON text.  The
    returned report lists changes sorted by path, method, location, target,
    kind and message, so the same inputs always give the same output.
    """
    base_side = _Side(_load(base, "base"), "base")
    cand_side = _Side(_load(candidate, "candidate"), "candidate")
    differ = _Differ(base_side, cand_side)
    differ.compare_paths()
    return OpenApiDiffReport(changes=tuple(sorted(differ.changes, key=_sort_key)))
