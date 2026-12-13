"""Run the backend-neutral query contract without model weights.

The fixed values below are supplied by a deterministic fixture engine. This
example exercises request validation, evidence offsets, and computation; it is
not a learned extraction example.
"""

from __future__ import annotations

import json
from typing import Any

from clairlet.runtime.query import QueryRequest, run_query
from clairlet.schemas.canonical import CanonicalRecord


class ExampleEngine:
    """Small deterministic engine used to demonstrate the public protocol."""

    supported_field_types = frozenset({"date", "number"})

    def extract(self, record: CanonicalRecord, **options: Any) -> dict[str, Any]:
        if options:
            raise ValueError("This fixture does not accept runtime options")
        if record.document_text != "Issued 2026-07-02; due in 45 calendar days.":
            raise ValueError("The example engine only recognizes its fixed demonstration text")
        return {
            "fields": {
                "issued": {
                    "value": "2026-07-02",
                    "state": "present",
                    "valid": True,
                    "spans": [[7, 17]],
                },
                "net_days": {
                    "value": 45,
                    "state": "present",
                    "valid": True,
                    "spans": [[26, 28]],
                },
            }
        }


def build_response() -> dict[str, Any]:
    """Build a typed example response using only CPU and deterministic code."""
    request = QueryRequest(
        state="Issued 2026-07-02; due in 45 calendar days.",
        fields={
            "issued": {"type": "date", "instructions": "Extract the issue date."},
            "net_days": {"type": "number", "instructions": "Extract the day count."},
            "due_date": {
                "type": "compute",
                "result_type": "date",
                "instructions": "Add the number of calendar days to the issue date.",
                "program": {
                    "version": "1.0.0",
                    "expr": {
                        "op": "date_add_days",
                        "args": [{"ref": "issued"}, {"ref": "net_days"}],
                    },
                },
            },
        },
    )
    return run_query(ExampleEngine(), request)


def main() -> None:
    print(json.dumps(build_response(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
