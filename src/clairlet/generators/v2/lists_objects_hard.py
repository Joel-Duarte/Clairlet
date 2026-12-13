"""Forge v2 family 5: Nested objects, conditional filtering, duplicate-safe ordering, and similarly named entities."""

from __future__ import annotations

import random
from typing import Any

from clairlet.generators.base import BaseGenerator, GeneratorConfig, find_all_spans
from clairlet.schemas.canonical import (
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
    VerificationTier,
)

_SKU_CATALOG = ["Sensor Module X1", "Sensor Module X2", "Valve Assembly A", "Valve Assembly B", "Thermal Relay K9", "Controller Board Z4"]


class ListsObjectsHardGenerator(BaseGenerator):
    family_name = "lists_objects_hard"
    schema_family = "v2_lists_objects"

    def build_world_state(self, rng: random.Random, cfg: GeneratorConfig) -> dict[str, Any]:
        del cfg
        n_rows = rng.randint(3, 6)
        chosen = rng.sample(_SKU_CATALOG, n_rows)
        rows = []
        for sku in chosen:
            status = rng.choice(["APPROVED", "APPROVED", "CANCELLED", "RETURNED"])
            rows.append({
                "sku": sku,
                "qty": rng.randint(1, 15),
                "unit_price": round(rng.uniform(20.0, 220.0), 2),
                "status": status,
            })

        # Similar-name entities & duplicate occurrences in prose
        tags_pool = [f"PO-{rng.randint(100, 999)}-A", f"PO-{rng.randint(100, 999)}-B", f"PO-{rng.randint(100, 999)}-C"]
        # Exclude cancelled tags if mentioned
        active_tags = [t for idx, t in enumerate(tags_pool) if idx != len(tags_pool) - 1 or rng.random() < 0.7]
        cancelled_tag = f"PO-{rng.randint(100, 999)}-VOID"

        return {
            "template_variant": f"nested_filter_{n_rows}",
            "rows": rows,
            "active_tags": active_tags,
            "cancelled_tag": cancelled_tag,
            "duplicate_approved": rows[0]["sku"] if rows[0]["status"] == "APPROVED" else None,
        }

    def render_document(
        self, world: dict[str, Any], rng: random.Random, cfg: GeneratorConfig
    ) -> tuple[str, dict[str, FieldSpec], list[str]]:
        del rng
        lines = []
        for i, row in enumerate(world["rows"], start=1):
            lines.append(
                f"{i}. Item={row['sku']} | Qty={row['qty']} | Price={row['unit_price']:.2f} | Status={row['status']}"
            )
        dup_note = (
            f"\nRepeated reminder: confirm delivery of {world['duplicate_approved']} (already listed above; do not double-count)."
            if world["duplicate_approved"]
            else ""
        )
        tags_str = ", ".join(world["active_tags"])
        if cfg.language == "pt":
            doc = (
                "REGISTRO DE ITENS E ORDENS\n"
                + "\n".join(lines)
                + f"{dup_note}\nOrdens válidas em andamento: {tags_str} (desconsiderar ordem anulada {world['cancelled_tag']})."
            )
            fields = {
                "approved_items": FieldSpec(
                    name="approved_items",
                    type=FieldType.LIST,
                    items="object",
                    ordered=True,
                    instructions="Extract ONLY rows with Status=APPROVED as objects with keys item, qty, unit_price in document order (no duplicates).",
                ),
                "active_po_codes": FieldSpec(
                    name="active_po_codes",
                    type=FieldType.LIST,
                    items="text",
                    ordered=True,
                    instructions="Active PO codes in order; exclude voided/cancelled codes.",
                ),
            }
        else:
            doc = (
                "MANIFEST & LINE-ITEM AUDIT\n"
                + "\n".join(lines)
                + f"{dup_note}\nActive PO tags in sequence: {tags_str}. Ignore voided tag {world['cancelled_tag']}."
            )
            fields = {
                "approved_items": FieldSpec(
                    name="approved_items",
                    type=FieldType.LIST,
                    items="object",
                    ordered=True,
                    instructions="Extract ONLY line items with Status=APPROVED as objects {\"item\": str, \"qty\": int, \"unit_price\": float} in exact order; omit CANCELLED/RETURNED and do not duplicate.",
                ),
                "active_po_codes": FieldSpec(
                    name="active_po_codes",
                    type=FieldType.LIST,
                    items="text",
                    ordered=True,
                    instructions="List active PO codes in document order (exclude voided codes).",
                ),
            }
        return doc, fields, list(world["active_tags"])

    def solve(
        self, world: dict[str, Any], doc_text: str, fields: dict[str, FieldSpec], cfg: GeneratorConfig
    ) -> dict[str, FieldLabel]:
        del fields, cfg
        approved = [
            {"item": r["sku"], "qty": int(r["qty"]), "unit_price": float(r["unit_price"])}
            for r in world["rows"]
            if r["status"] == "APPROVED"
        ]
        spans = []
        for t in world["active_tags"]:
            spans.extend(find_all_spans(doc_text, t)[:1])
        return {
            "approved_items": FieldLabel(
                value=approved,
                normalized_value=approved,
                status=ValueStatus.PRESENT if approved else ValueStatus.EMPTY,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ListsObjectsHardSolver",
            ),
            "active_po_codes": FieldLabel(
                value=list(world["active_tags"]),
                normalized_value=list(world["active_tags"]),
                status=ValueStatus.PRESENT if world["active_tags"] else ValueStatus.EMPTY,
                evidence_spans=spans,
                verification_tier=VerificationTier.GOLD,
                verification_method="forge_v2_independent_solver",
                solver_name="ListsObjectsHardSolver",
            ),
        }
