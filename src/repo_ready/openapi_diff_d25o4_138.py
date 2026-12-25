"""Compare two OpenAPI 3.x documents and classify their differences.

Pure standard library.  :func:`compare_openapi` walks a supported subset of
two OpenAPI documents, ``base`` and ``candidate``, and reports one
:class:`ChangeRecord` per difference, tagged ``breaking`` or ``non-breaking``
from the point of view of an existing client of ``base``:

* paths and HTTP methods: removing one is breaking, adding one is not;
* parameters (path-level merged with operation-level, keyed by ``in`` and
  ``name``): a new required parameter, or an optional one becoming required,
  is breaking; a new optional parameter is not;
* request bodies: a body becoming required, a removed media type, a new
  required field, an existing field becoming required, a narrowed ``enum``
  or a changed ``type`` is breaking; a new optional field is not;
* responses: a removed status code or media type, a removed property, a
  widened ``enum`` or a changed ``type`` is breaking; a new status code or
  property is not.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/schemas/...``) are resolved, with
recursive schemas visited once per pair of references.

Records are sorted by path, method, location and kind, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ChangeRecord",
    "OpenApiDiff",
    "compare_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non-breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

_REQUEST = "request"
_RESPONSE = "response"


@dataclass(frozen=True, order=True)
class ChangeRecord:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for path-level
    changes.  ``location`` names the changed element inside the operation,
    for example ``"parameter query:limit"`` or
    ``"request application/json: address.zip"``, and is ``""`` for path and
    method changes.
    """

    path: str
    method: str
    location: str
    kind: str
    severity: str
    message: str

    @property
    def is_breaking(self) -> bool:
        return self.severity == BREAKING


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted change records and the resulting gate verdict."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.is_breaking for change in self.changes)

    @property
    def breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.is_breaking)

    @property
    def non_breaking(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if not change.is_breaking)


def _mapping(node: object) -> Mapping:
    return node if isinstance(node, Mapping) else {}


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _missing(values: list, others: list) -> list:
    """Return the ``values`` absent from ``others``, sorted by their repr."""
    return sorted((value for value in values if value not in others), key=repr)


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, severity: str, kind: str, location: str, message: str) -> None:
        self.changes.append(
            ChangeRecord(self.path, self.method, location, kind, severity, message)
        )

    def diff(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, ""
            if path not in new_paths:
                self.add(BREAKING, "path_removed", "", f"path {path} was removed")
            elif path not in old_paths:
                self.add(NON_BREAKING, "path_added", "", f"path {path} was added")
            else:
                self._diff_path_item(
                    _mapping(_resolve(self.base, old_paths[path])),
                    _mapping(_resolve(self.candidate, new_paths[path])),
                )

    def _diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            self.method = method
            route = f"{method.upper()} {self.path}"
            if method in old_item and method not in new_item:
                self.add(BREAKING, "method_removed", "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add(NON_BREAKING, "method_added", "", f"operation {route} was added")
            elif method in old_item:
                old_operation = _mapping(old_item[method])
                new_operation = _mapping(new_item[method])
                self._diff_parameters(
                    self._parameters(self.base, old_item, old_operation),
                    self._parameters(self.candidate, new_item, new_operation),
                )
                self._diff_request_body(
                    _mapping(_resolve(self.base, old_operation.get("requestBody"))),
                    _mapping(_resolve(self.candidate, new_operation.get("requestBody"))),
                )
                self._diff_responses(
                    _mapping(old_operation.get("responses")),
                    _mapping(new_operation.get("responses")),
                )

    @staticmethod
    def _parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[str, bool]:
        """Map each effective parameter, as ``"in:name"``, to whether it is required."""
        result: dict[str, bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                location, name = parameter.get("in"), parameter.get("name")
                required = location == "path" or parameter.get("required") is True
                result[f"{location}:{name}"] = required
        return result

    def _diff_parameters(self, old: dict[str, bool], new: dict[str, bool]) -> None:
        for key in sorted(old.keys() | new.keys()):
            location = f"parameter {key}"
            if key not in new:
                self.add(NON_BREAKING, "parameter_removed", location, f"parameter {key} was removed")
            elif key not in old:
                if new[key]:
                    self.add(
                        BREAKING, "required_parameter_added", location,
                        f"required parameter {key} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, "optional_parameter_added", location,
                        f"optional parameter {key} was added",
                    )
            elif new[key] and not old[key]:
                self.add(
                    BREAKING, "parameter_became_required", location,
                    f"parameter {key} became required",
                )
            elif old[key] and not new[key]:
                self.add(
                    NON_BREAKING, "parameter_became_optional", location,
                    f"parameter {key} became optional",
                )

    def _diff_request_body(self, old_body: Mapping, new_body: Mapping) -> None:
        if new_body.get("required") is True and old_body.get("required") is not True:
            self.add(BREAKING, "request_body_became_required", "request", "request body became required")
        self._diff_content(
            _mapping(old_body.get("content")),
            _mapping(new_body.get("content")),
            _REQUEST,
            "request",
        )

    def _diff_responses(self, old: Mapping, new: Mapping) -> None:
        # YAML loaders may yield integer status codes; compare them as strings.
        old = {str(status): response for status, response in old.items()}
        new = {str(status): response for status, response in new.items()}
        for status in sorted(old.keys() | new.keys()):
            location = f"response {status}"
            old_response, new_response = old.get(status), new.get(status)
            if new_response is None:
                self.add(BREAKING, "response_status_removed", location, f"response {status} was removed")
            elif old_response is None:
                self.add(NON_BREAKING, "response_status_added", location, f"response {status} was added")
            else:
                self._diff_content(
                    _mapping(_mapping(_resolve(self.base, old_response)).get("content")),
                    _mapping(_mapping(_resolve(self.candidate, new_response)).get("content")),
                    _RESPONSE,
                    location,
                )

    def _diff_content(self, old: Mapping, new: Mapping, direction: str, prefix: str) -> None:
        for media_type in sorted(old.keys() | new.keys()):
            location = f"{prefix} {media_type}"
            if media_type not in new:
                self.add(
                    BREAKING, f"{direction}_media_type_removed", location,
                    f"{location} media type was removed",
                )
            elif media_type not in old:
                self.add(
                    NON_BREAKING, f"{direction}_media_type_added", location,
                    f"{location} media type was added",
                )
            else:
                self._diff_schema(
                    _mapping(old[media_type]).get("schema"),
                    _mapping(new[media_type]).get("schema"),
                    direction,
                    location,
                    "",
                    frozenset(),
                )

    def _diff_schema(
        self,
        old_node: object,
        new_node: object,
        direction: str,
        prefix: str,
        field: str,
        seen: frozenset,
    ) -> None:
        refs = (_mapping(old_node).get("$ref"), _mapping(new_node).get("$ref"))
        if refs != (None, None):
            if refs in seen:
                return
            seen = seen | {refs}
        old = _mapping(_resolve(self.base, old_node))
        new = _mapping(_resolve(self.candidate, new_node))
        location = f"{prefix}: {field}" if field else prefix
        subject = f"{direction} field {field!r}" if field else f"{direction} schema"

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and old_type != new_type:
            self.add(
                BREAKING, f"{direction}_type_changed", location,
                f"{subject} type changed from {old_type!r} to {new_type!r}",
            )
            return

        self._diff_enum(old.get("enum"), new.get("enum"), direction, location, subject)

        old_properties = _mapping(old.get("properties"))
        new_properties = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_properties.keys() | new_properties.keys()):
            child = f"{field}.{name}" if field else name
            child_location = f"{prefix}: {child}"
            if name not in new_properties:
                severity = BREAKING if direction == _RESPONSE else NON_BREAKING
                self.add(
                    severity, f"{direction}_property_removed", child_location,
                    f"{direction} field {child!r} was removed",
                )
            elif name not in old_properties:
                if direction == _REQUEST and name in new_required:
                    self.add(
                        BREAKING, "required_request_field_added", child_location,
                        f"required request field {child!r} was added",
                    )
                else:
                    self.add(
                        NON_BREAKING, f"optional_{direction}_field_added", child_location,
                        f"optional {direction} field {child!r} was added",
                    )
            else:
                if direction == _REQUEST and name in new_required - old_required:
                    self.add(
                        BREAKING, "request_field_became_required", child_location,
                        f"request field {child!r} became required",
                    )
                self._diff_schema(
                    old_properties[name], new_properties[name], direction, prefix, child, seen
                )

        if "items" in old and "items" in new:
            self._diff_schema(
                old["items"], new["items"], direction, prefix, f"{field}[]", seen
            )

    def _diff_enum(
        self, old_enum: object, new_enum: object, direction: str, location: str, subject: str
    ) -> None:
        if not isinstance(new_enum, list):
            if isinstance(old_enum, list):
                self.add(
                    BREAKING if direction == _RESPONSE else NON_BREAKING,
                    f"{direction}_enum_widened", location, f"{subject} enum was removed",
                )
            return
        if not isinstance(old_enum, list):
            self.add(
                BREAKING if direction == _REQUEST else NON_BREAKING,
                f"{direction}_enum_narrowed", location, f"{subject} is now an enum",
            )
            return
        removed = _missing(old_enum, new_enum)
        added = _missing(new_enum, old_enum)
        if removed:
            # Clients may still send the dropped values; responses just send fewer.
            self.add(
                BREAKING if direction == _REQUEST else NON_BREAKING,
                f"{direction}_enum_narrowed", location,
                f"{subject} enum dropped {removed!r}",
            )
        if added:
            # Clients may receive values they do not know; requests just accept more.
            self.add(
                BREAKING if direction == _RESPONSE else NON_BREAKING,
                f"{direction}_enum_widened", location,
                f"{subject} enum added {added!r}",
            )


def compare_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare OpenAPI documents ``base`` and ``candidate``.

    Args:
        base: The published document, as returned by :func:`json.loads`.
        candidate: The proposed document.

    Returns:
        The sorted change records; ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiff(tuple(sorted(differ.changes)))
